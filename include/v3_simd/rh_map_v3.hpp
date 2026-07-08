#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <immintrin.h>
#include <utility>
#include <vector>

// ============================================================================
// Phase 3: SIMD-accelerated Swiss Table (RHMapV3SIMD)
//
// KEY DESIGN CHANGES FROM V2 (Robin Hood):
//
// 1. TWO PARALLEL ARRAYS instead of one interleaved array:
//
//    metadata_[i] : 1 control byte per slot (cache-friendly, 64 slots per line)
//    slots_[i]    : {K, V} pair per slot (only touched after SIMD confirms candidate)
//
//    Control byte encoding:
//      0x80        = EMPTY   (slot never used, MSB=1)
//      0xFE        = DELETED (tombstone, MSB=1)
//      0x00-0x7F   = OCCUPIED (lower 7 bits of hash = H2, MSB=0)
//
// 2. HASH SPLITTING:
//    uint64_t h = hash(key)
//    H1 = h >> 7        → selects home GROUP (which block of 16 slots to start at)
//    H2 = h & 0x7F      → fingerprint stored in control byte (0x00-0x7F)
//
// 3. SIMD GROUP PROBING — the core technique:
//    Process 16 slots at once using SSE2 intrinsics:
//    a) Load 16 control bytes → one 64-byte cache line covers 64 slots of metadata
//    b) Broadcast H2 into all 16 lanes of an SSE register
//    c) _mm_cmpeq_epi8: compare all 16 lanes simultaneously
//    d) _mm_movemask_epi8: extract 16-bit bitmask of matching lanes
//    e) Only load and compare actual keys for set bits (usually 0-1 per group)
//    f) If group has any EMPTY byte → key definitely not present, stop probing
//
//    Result: typically 0-1 key comparisons per lookup, vs 1+ per slot in V1/V2
//
// 4. NO ROBIN HOOD — Swiss tables solve probe-chain variance differently:
//    Instead of equalizing probe distances (Robin Hood), we scan 16 slots per
//    probe step via SIMD so even a few groups of probing is fast. Production
//    implementations (absl, Rust hashbrown) use this design for the same reason.
//
// 5. TOMBSTONE DELETION — back to DELETED markers (unlike V2's backward-shift)
//    Backward-shift requires physically moving entries, which would require
//    keeping metadata and slot arrays in sync across shifts — messy with groups.
//    Tombstones are simpler here; resize cleans them up.
// ============================================================================

template <typename K, typename V, typename Hash = std::hash<K>>
class RHMapV3SIMD {
public:
    static constexpr std::size_t GROUP_SIZE = 16; // SSE2 register = 128 bits = 16 bytes

    // Control byte sentinels
    // EMPTY and DELETED have MSB=1; occupied H2 values (0x00-0x7F) have MSB=0.
    // This lets us detect "available" slots with a single _mm_movemask_epi8 call.
    static constexpr uint8_t CTRL_EMPTY   = 0x80;
    static constexpr uint8_t CTRL_DELETED = 0xFE;

    explicit RHMapV3SIMD(std::size_t initial_capacity = 16);

    void insert(const K& key, const V& value);
    V*   find(const K& key);
    const V* find(const K& key) const;
    bool erase(const K& key);
    V&   operator[](const K& key);

    std::size_t size()     const { return size_; }
    std::size_t capacity() const { return capacity_; }
    bool        empty()    const { return size_ == 0; }

    // Diagnostic methods (for benchmarking and README charts)
    double      average_probe_length()            const;
    std::size_t max_probe_length()                const;
    std::vector<std::size_t> probe_length_distribution() const;

private:
    // Slot holds only {K, V} — no state or probe-distance field needed.
    // State lives in metadata_, probe distance is implicit in the group structure.
    struct Slot {
        K key{};
        V value{};
    };

    std::vector<uint8_t> metadata_; // one control byte per slot
    std::vector<Slot>    slots_;    // one {K,V} per slot, parallel to metadata_
    std::size_t          capacity_; // always a multiple of GROUP_SIZE
    std::size_t          num_groups_;
    std::size_t          size_;        // live entries
    std::size_t          num_deleted_; // tombstone entries (cleaned up on resize)
    Hash                 hasher_;

    // -----------------------------------------------------------------------
    // Hash splitting
    // -----------------------------------------------------------------------
    struct HashParts {
        std::size_t h1; // high bits → selects home group
        uint8_t     h2; // low 7 bits → stored in control byte for SIMD filtering
    };

    HashParts split_hash(const K& key) const {
        uint64_t h = static_cast<uint64_t>(hasher_(key));
        return {
            static_cast<std::size_t>(h >> 7),  // H1: everything except bottom 7 bits
            static_cast<uint8_t>(h & 0x7F)     // H2: bottom 7 bits (always 0x00-0x7F)
        };
    }

    // -----------------------------------------------------------------------
    // Group navigation helpers
    // -----------------------------------------------------------------------
    std::size_t home_group(std::size_t h1) const {
        return h1 % num_groups_;
    }

    std::size_t group_start(std::size_t group_idx) const {
        return group_idx * GROUP_SIZE;
    }

    std::size_t next_group(std::size_t group_idx) const {
        return (group_idx + 1) % num_groups_;
    }

    // -----------------------------------------------------------------------
    // SIMD group operations
    // All operate on a pointer to the first of 16 consecutive control bytes.
    // -----------------------------------------------------------------------

    // Returns 16-bit mask: bit i = 1 if metadata[i] == ctrl
    static int match_byte_in_group(const uint8_t* meta, uint8_t ctrl) {
        __m128i target = _mm_set1_epi8(static_cast<char>(ctrl));
        __m128i data   = _mm_loadu_si128(reinterpret_cast<const __m128i*>(meta));
        return _mm_movemask_epi8(_mm_cmpeq_epi8(target, data));
    }

    // Returns 16-bit mask: bit i = 1 if slot i has matching H2 fingerprint.
    // Safe: H2 is always 0x00-0x7F, so it can never equal EMPTY(0x80) or DELETED(0xFE).
    static int match_h2_in_group(const uint8_t* meta, uint8_t h2) {
        return match_byte_in_group(meta, h2);
    }

    // Returns 16-bit mask: bit i = 1 if slot i is EMPTY (never used)
    static int match_empty_in_group(const uint8_t* meta) {
        return match_byte_in_group(meta, CTRL_EMPTY);
    }

    // Returns 16-bit mask: bit i = 1 if slot i is available (EMPTY or DELETED).
    // Key insight: occupied bytes (H2, 0x00-0x7F) have MSB=0;
    //              EMPTY(0x80) and DELETED(0xFE) both have MSB=1.
    // _mm_movemask_epi8 extracts bit 7 (MSB) of each byte → one instruction!
    static int match_available_in_group(const uint8_t* meta) {
        __m128i data = _mm_loadu_si128(reinterpret_cast<const __m128i*>(meta));
        return _mm_movemask_epi8(data); // bit i = MSB of byte i
    }

    // -----------------------------------------------------------------------
    // Capacity helpers
    // -----------------------------------------------------------------------

    // Round up to nearest power-of-2 multiple of GROUP_SIZE.
    // Power-of-2 group count makes modulo in home_group() a bitmask op.
    static std::size_t round_to_groups(std::size_t n) {
        std::size_t min_groups = (n + GROUP_SIZE - 1) / GROUP_SIZE;
        if (min_groups == 0) min_groups = 1;
        std::size_t g = 1;
        while (g < min_groups) g <<= 1;
        return g * GROUP_SIZE;
    }

    // Resize when (live + tombstone) slots exceed 75% of capacity.
    // Tombstones count because they take up space in probe chains.
    bool needs_resize() const {
        return (size_ + num_deleted_) * 4 >= capacity_ * 3;
    }

    void resize();

    // Core insert logic — assumes no resize is needed and key is not present.
    // Used both by insert() (after resize check) and by resize() (rehash).
    void insert_noresize(const K& key, const V& value, uint8_t h2, std::size_t h1);

    // Compute slot-level probe distance for diagnostic methods
    std::size_t probe_dist_at(std::size_t i) const;
};

// ============================================================================
// Constructor
// ============================================================================
template <typename K, typename V, typename Hash>
RHMapV3SIMD<K, V, Hash>::RHMapV3SIMD(std::size_t initial_capacity)
    : size_(0)
    , num_deleted_(0)
{
    capacity_   = round_to_groups(initial_capacity);
    num_groups_ = capacity_ / GROUP_SIZE;
    metadata_.assign(capacity_, CTRL_EMPTY);
    slots_.resize(capacity_);
}

// ============================================================================
// find
// ============================================================================
template <typename K, typename V, typename Hash>
V* RHMapV3SIMD<K, V, Hash>::find(const K& key) {
    auto [h1, h2] = split_hash(key);
    std::size_t g = home_group(h1);

    for (std::size_t probe = 0; probe < num_groups_; ++probe) {
        std::size_t    gs   = group_start(g);
        const uint8_t* meta = metadata_.data() + gs;

        // STEP 1: SIMD scan — find slots in this group whose H2 matches
        int match = match_h2_in_group(meta, h2);
        while (match) {
            int         offset = __builtin_ctz(match); // index of lowest set bit
            std::size_t idx    = gs + offset;
            if (slots_[idx].key == key) {
                return &slots_[idx].value; // found!
            }
            match &= match - 1; // clear lowest set bit, move to next candidate
        }

        // STEP 2: early termination — if any slot in this group is EMPTY,
        // the key cannot exist further along (it would have been placed here
        // or earlier during insertion).
        if (match_empty_in_group(meta)) return nullptr;

        g = next_group(g);
    }
    return nullptr; // probed all groups, not found
}

template <typename K, typename V, typename Hash>
const V* RHMapV3SIMD<K, V, Hash>::find(const K& key) const {
    auto [h1, h2] = split_hash(key);
    std::size_t g = home_group(h1);

    for (std::size_t probe = 0; probe < num_groups_; ++probe) {
        std::size_t    gs   = group_start(g);
        const uint8_t* meta = metadata_.data() + gs;

        int match = match_h2_in_group(meta, h2);
        while (match) {
            int         offset = __builtin_ctz(match);
            std::size_t idx    = gs + offset;
            if (slots_[idx].key == key) return &slots_[idx].value;
            match &= match - 1;
        }

        if (match_empty_in_group(meta)) return nullptr;
        g = next_group(g);
    }
    return nullptr;
}

// ============================================================================
// insert
// ============================================================================
template <typename K, typename V, typename Hash>
void RHMapV3SIMD<K, V, Hash>::insert(const K& key, const V& value) {
    if (needs_resize()) resize();
    auto [h1, h2] = split_hash(key);
    insert_noresize(key, value, h2, h1);
}

template <typename K, typename V, typename Hash>
void RHMapV3SIMD<K, V, Hash>::insert_noresize(
    const K& key, const V& value, uint8_t h2, std::size_t h1)
{
    std::size_t g = home_group(h1);

    // Track the first available slot (EMPTY or DELETED) we encounter —
    // this is where we'll place the new entry if the key isn't already present.
    std::size_t first_avail = SIZE_MAX; // sentinel: not found yet

    for (std::size_t probe = 0; probe < num_groups_; ++probe) {
        std::size_t gs  = group_start(g);
        uint8_t*   meta = metadata_.data() + gs;

        // STEP 1: check for existing key with matching H2 (to update, not insert)
        int h2_match = match_h2_in_group(meta, h2);
        while (h2_match) {
            int         offset = __builtin_ctz(h2_match);
            std::size_t idx    = gs + offset;
            if (slots_[idx].key == key) {
                slots_[idx].value = value; // update in-place
                return;
            }
            h2_match &= h2_match - 1;
        }

        // STEP 2: track first available slot for insertion
        if (first_avail == SIZE_MAX) {
            int avail = match_available_in_group(meta);
            if (avail) {
                first_avail = gs + __builtin_ctz(avail);
            }
        }

        // STEP 3: if any slot in this group is EMPTY, key is definitely absent —
        // no point scanning further groups.
        if (match_empty_in_group(meta)) break;

        g = next_group(g);
    }

    // Place the new entry at the first available slot found
    if (first_avail != SIZE_MAX) {
        bool was_deleted = (metadata_[first_avail] == CTRL_DELETED);
        metadata_[first_avail]      = h2;      // mark occupied with H2 fingerprint
        slots_[first_avail].key     = key;
        slots_[first_avail].value   = value;
        ++size_;
        if (was_deleted) --num_deleted_;        // tombstone reused, not a new hole
    }
    // If first_avail is still SIZE_MAX here, the table is completely full —
    // this should never happen with correct load-factor management (needs_resize
    // triggers at 75%), but in production you'd assert/throw here.
}

// ============================================================================
// erase
// ============================================================================
template <typename K, typename V, typename Hash>
bool RHMapV3SIMD<K, V, Hash>::erase(const K& key) {
    auto [h1, h2] = split_hash(key);
    std::size_t g = home_group(h1);

    for (std::size_t probe = 0; probe < num_groups_; ++probe) {
        std::size_t    gs   = group_start(g);
        const uint8_t* meta = metadata_.data() + gs;

        int match = match_h2_in_group(meta, h2);
        while (match) {
            int         offset = __builtin_ctz(match);
            std::size_t idx    = gs + offset;
            if (slots_[idx].key == key) {
                metadata_[idx] = CTRL_DELETED; // leave tombstone, don't shift
                --size_;
                ++num_deleted_;
                return true;
            }
            match &= match - 1;
        }

        if (match_empty_in_group(meta)) return false;
        g = next_group(g);
    }
    return false;
}

// ============================================================================
// operator[]
// ============================================================================
template <typename K, typename V, typename Hash>
V& RHMapV3SIMD<K, V, Hash>::operator[](const K& key) {
    if (V* found = find(key)) return *found;
    insert(key, V{});
    return *find(key);
}

// ============================================================================
// resize — double capacity, rehash all live entries
// ============================================================================
template <typename K, typename V, typename Hash>
void RHMapV3SIMD<K, V, Hash>::resize() {
    // Save old state
    std::vector<uint8_t> old_meta  = std::move(metadata_);
    std::vector<Slot>    old_slots = std::move(slots_);
    std::size_t          old_cap   = capacity_;

    // Initialize new larger table
    capacity_    = old_cap * 2;
    num_groups_  = capacity_ / GROUP_SIZE;
    num_deleted_ = 0;
    size_        = 0; // will be incremented by insert_noresize calls below
    metadata_.assign(capacity_, CTRL_EMPTY);
    slots_.resize(capacity_);

    // Rehash all live entries into the new table.
    // Tombstones (CTRL_DELETED) are dropped — resize is the cleanup mechanism.
    for (std::size_t i = 0; i < old_cap; ++i) {
        if (old_meta[i] != CTRL_EMPTY && old_meta[i] != CTRL_DELETED) {
            auto [h1, h2] = split_hash(old_slots[i].key);
            insert_noresize(old_slots[i].key, old_slots[i].value, h2, h1);
        }
    }
    // size_ is now correct (incremented once per live entry by insert_noresize)
}

// ============================================================================
// Diagnostic methods
// ============================================================================

// Compute slot-level probe distance for slot i.
// "Probe distance" here means: how many slots past the home slot does this entry sit?
// We count in slots (not groups) to keep it comparable with V1/V2 metrics.
template <typename K, typename V, typename Hash>
std::size_t RHMapV3SIMD<K, V, Hash>::probe_dist_at(std::size_t i) const {
    auto [h1, h2]      = split_hash(slots_[i].key);
    std::size_t home_g = home_group(h1);
    std::size_t actual_g  = i / GROUP_SIZE;
    std::size_t groups_probed = (actual_g - home_g + num_groups_) % num_groups_;
    std::size_t slot_offset   = i % GROUP_SIZE;
    // +1: probe distance of 1 means "found on first probe" (same convention as V1/V2)
    return groups_probed * GROUP_SIZE + slot_offset + 1;
}

template <typename K, typename V, typename Hash>
double RHMapV3SIMD<K, V, Hash>::average_probe_length() const {
    if (size_ == 0) return 0.0;
    std::size_t total = 0;
    for (std::size_t i = 0; i < capacity_; ++i) {
        if (metadata_[i] != CTRL_EMPTY && metadata_[i] != CTRL_DELETED) {
            total += probe_dist_at(i);
        }
    }
    return static_cast<double>(total) / size_;
}

template <typename K, typename V, typename Hash>
std::size_t RHMapV3SIMD<K, V, Hash>::max_probe_length() const {
    std::size_t max_p = 0;
    for (std::size_t i = 0; i < capacity_; ++i) {
        if (metadata_[i] != CTRL_EMPTY && metadata_[i] != CTRL_DELETED) {
            max_p = std::max(max_p, probe_dist_at(i));
        }
    }
    return max_p;
}

template <typename K, typename V, typename Hash>
std::vector<std::size_t> RHMapV3SIMD<K, V, Hash>::probe_length_distribution() const {
    std::vector<std::size_t> dist;
    dist.reserve(size_);
    for (std::size_t i = 0; i < capacity_; ++i) {
        if (metadata_[i] != CTRL_EMPTY && metadata_[i] != CTRL_DELETED) {
            dist.push_back(probe_dist_at(i));
        }
    }
    return dist;
}