#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <immintrin.h>
#include <utility>
#include <vector>

// ============================================================================
// Phase 4: Robin Hood Hashing + SIMD Group Probing (RHMapV4)
//
// This is the actual "Robin Hood + SIMD" combination the project set out to
// build. V3 used SIMD alone (Swiss table, no Robin Hood). V4 combines both.
//
// THREE PARALLEL ARRAYS:
//   metadata_[i]   : H2 fingerprint (0x00-0x7F) or CTRL_EMPTY (0x80)
//   probe_dist_[i] : Robin Hood probe distance (how far entry sits from home)
//   slots_[i]      : actual {K, V} data
//
// HOW THEY INTERACT:
//
//   LOOKUP (find):
//     - SIMD group scan of metadata_ to find H2 candidates (same as V3)
//     - Per-candidate: Robin Hood early exit using probe_dist_
//       "if probe_dist_[idx] < dist_traveled, key can't be here"
//     - If neither exits, check actual key in slots_[idx]
//     RESULT: SIMD reduces candidates to check; Robin Hood reduces groups to scan
//
//   INSERT:
//     - find() first to handle updates (two-pass approach for clarity)
//     - insert_new(): scalar Robin Hood slot-by-slot placement
//     - CRITICAL: every Robin Hood swap must update ALL THREE arrays in sync
//       When entry A displaces entry B at slot idx:
//         metadata_[idx]   = A.h2        (not B.h2 — the fingerprint must match the key)
//         probe_dist_[idx] = A.dist      (A's distance from its home)
//         slots_[idx]      = A.{key,val}
//       Then carry B forward with its own h2/dist/key/val
//     This is the core engineering challenge of combining Robin Hood + SIMD
//
//   ERASE (backward-shift, no tombstones):
//     - locate slot with find()-style probe
//     - backward-shift: pull subsequent entries back one slot at a time
//     - each shift moves metadata_[nxt]→metadata_[cur], decrements probe_dist,
//       and moves slots_[nxt]→slots_[cur]
//     - stop at EMPTY slot or probe_dist==0 (entry already at its home)
//     RESULT: no tombstones, metadata_ stays clean, SIMD scan accuracy maintained
//
// WHY THIS IS HARDER THAN V2 OR V3 ALONE:
//   In V2 (Robin Hood only), swapping entries just moved {key, value, probe_dist}.
//   In V4, every entry movement also requires updating the H2 fingerprint byte
//   in metadata_. Forgetting this means the SIMD scan returns wrong candidates.
//   This sync requirement is why production Swiss tables (absl, hashbrown) choose
//   NOT to use Robin Hood — they avoid backward-shift entirely.
//   V4 demonstrates that the combination IS implementable, at the cost of
//   additional bookkeeping per swap.
// ============================================================================

template <typename K, typename V, typename Hash = std::hash<K>>
class RHMapV4 {
public:
    static constexpr std::size_t GROUP_SIZE = 16;  // SSE2 register = 128 bits = 16 bytes

    // Control byte values
    // Occupied slots store H2 (0x00-0x7F, MSB=0).
    // EMPTY has MSB=1 so _mm_movemask_epi8 can find available slots in one instruction.
    // No CTRL_DELETED: backward-shift deletion eliminates tombstones entirely.
    static constexpr uint8_t CTRL_EMPTY = 0x80;

    explicit RHMapV4(std::size_t initial_capacity = 16);

    void     insert(const K& key, const V& value);
    V*       find(const K& key);
    const V* find(const K& key) const;
    bool     erase(const K& key);
    V&       operator[](const K& key);

    std::size_t size()     const { return size_; }
    std::size_t capacity() const { return capacity_; }
    bool        empty()    const { return size_ == 0; }

    // Diagnostic methods
    double      average_probe_length()            const;
    std::size_t max_probe_length()                const;
    std::vector<std::size_t> probe_length_distribution() const;

private:
    struct Slot {
        K key{};
        V value{};
    };

    // Three parallel arrays — the defining structure of V4.
    // Kept separate so metadata_ (hot in lookup) stays cache-dense
    // without being padded by K/V data.
    std::vector<uint8_t>     metadata_;   // H2 fingerprints + EMPTY sentinels
    std::vector<uint8_t>     probe_dist_; // Robin Hood probe distances (0=at home)
    std::vector<Slot>        slots_;      // key-value pairs

    std::size_t capacity_;
    std::size_t num_groups_;
    std::size_t size_;
    Hash        hasher_;

    // -----------------------------------------------------------------------
    // Hash splitting: same H1/H2 convention as V3
    // -----------------------------------------------------------------------
    struct HashParts {
        std::size_t h1; // high bits → home group selection
        uint8_t     h2; // low 7 bits → stored in metadata_ for SIMD filtering
    };

    HashParts split_hash(const K& key) const {
        uint64_t h = static_cast<uint64_t>(hasher_(key));
        return {
            static_cast<std::size_t>(h >> 7),
            static_cast<uint8_t>(h & 0x7F)  // always 0x00-0x7F, never == CTRL_EMPTY
        };
    }

    // -----------------------------------------------------------------------
    // Group navigation
    // -----------------------------------------------------------------------
    std::size_t home_group(std::size_t h1) const { return h1 % num_groups_; }
    std::size_t group_start(std::size_t g)  const { return g * GROUP_SIZE; }
    std::size_t next_group(std::size_t g)   const { return (g + 1) % num_groups_; }

    // -----------------------------------------------------------------------
    // SIMD group operations (identical to V3 — this is the shared foundation)
    // -----------------------------------------------------------------------

    // 16-bit mask: bit i=1 if metadata_[gs+i] == h2 (candidate slot for this key)
    static int match_h2_in_group(const uint8_t* meta, uint8_t h2) {
        __m128i target = _mm_set1_epi8(static_cast<char>(h2));
        __m128i data   = _mm_loadu_si128(reinterpret_cast<const __m128i*>(meta));
        return _mm_movemask_epi8(_mm_cmpeq_epi8(target, data));
    }

    // 16-bit mask: bit i=1 if slot i in group is EMPTY (probe chain ends here)
    static int match_empty_in_group(const uint8_t* meta) {
        __m128i target = _mm_set1_epi8(static_cast<char>(CTRL_EMPTY));
        __m128i data   = _mm_loadu_si128(reinterpret_cast<const __m128i*>(meta));
        return _mm_movemask_epi8(_mm_cmpeq_epi8(target, data));
    }

    // -----------------------------------------------------------------------
    // Capacity helpers
    // -----------------------------------------------------------------------
    static std::size_t round_to_groups(std::size_t n) {
        std::size_t min_groups = (n + GROUP_SIZE - 1) / GROUP_SIZE;
        if (min_groups == 0) min_groups = 1;
        std::size_t g = 1;
        while (g < min_groups) g <<= 1;
        return g * GROUP_SIZE;
    }

    // Resize at 75% load factor.
    // No tombstones to account for (backward-shift keeps the table clean).
    bool needs_resize() const {
        return size_ * 4 >= capacity_ * 3;
    }

    void resize();

    // Robin Hood insert: key guaranteed NOT present in table.
    // Updates all three arrays in sync on every swap.
    void insert_new(const K& key, const V& value, uint8_t h2, std::size_t h1);

    // Probe distance for diagnostics (stored explicitly in probe_dist_)
    std::size_t probe_dist_at(std::size_t i) const {
        return static_cast<std::size_t>(probe_dist_[i]) + 1; // +1: 1-based (same as V1/V2)
    }
};

// ============================================================================
// Constructor
// ============================================================================
template <typename K, typename V, typename Hash>
RHMapV4<K, V, Hash>::RHMapV4(std::size_t initial_capacity)
    : size_(0)
{
    capacity_   = round_to_groups(initial_capacity);
    num_groups_ = capacity_ / GROUP_SIZE;
    metadata_.assign(capacity_, CTRL_EMPTY);
    probe_dist_.assign(capacity_, 0);
    slots_.resize(capacity_);
}

// ============================================================================
// find — SIMD group scan + Robin Hood early exit
//
// Combines both techniques in the hot path:
// - SIMD: scan 16 metadata bytes at once → typically 0-1 key comparisons per group
// - Robin Hood: if probe_dist[candidate] < dist_traveled, key cannot exist here
//   (it would have displaced this entry during insertion if it existed)
// ============================================================================
template <typename K, typename V, typename Hash>
V* RHMapV4<K, V, Hash>::find(const K& key) {
    auto [h1, h2] = split_hash(key);
    std::size_t g        = home_group(h1);
    std::size_t cur_dist = 0; // slots traveled from h1's home group start

    for (std::size_t probe = 0; probe < num_groups_; ++probe) {
        std::size_t    gs   = group_start(g);
        const uint8_t* meta = metadata_.data() + gs;

        // SIMD: find all slots in this group whose H2 fingerprint matches
        int match = match_h2_in_group(meta, h2);
        while (match) {
            int         offset    = __builtin_ctz(match); // lowest set bit = first candidate
            std::size_t idx       = gs + offset;
            std::size_t dist_here = cur_dist + static_cast<std::size_t>(offset);

            // Robin Hood early exit:
            // probe_dist_[idx] is how far the resident entry is from ITS home.
            // If this is less than dist_here (how far we are from OUR home),
            // then our key would have displaced this entry during insertion —
            // but our key is not at idx (we'd have found it), so it's not in
            // the table at all.
            if (static_cast<std::size_t>(probe_dist_[idx]) < dist_here) {
                return nullptr;
            }

            if (slots_[idx].key == key) {
                return &slots_[idx].value;
            }

            match &= match - 1; // clear lowest set bit, advance to next candidate
        }

        // If any slot in this group is EMPTY, the probe chain ends here.
        // No entry could have been placed beyond an empty slot during insertion.
        if (match_empty_in_group(meta)) return nullptr;

        g         = next_group(g);
        cur_dist += GROUP_SIZE;
    }
    return nullptr;
}

template <typename K, typename V, typename Hash>
const V* RHMapV4<K, V, Hash>::find(const K& key) const {
    auto [h1, h2] = split_hash(key);
    std::size_t g        = home_group(h1);
    std::size_t cur_dist = 0;

    for (std::size_t probe = 0; probe < num_groups_; ++probe) {
        std::size_t    gs   = group_start(g);
        const uint8_t* meta = metadata_.data() + gs;

        int match = match_h2_in_group(meta, h2);
        while (match) {
            int         offset    = __builtin_ctz(match);
            std::size_t idx       = gs + offset;
            std::size_t dist_here = cur_dist + static_cast<std::size_t>(offset);

            if (static_cast<std::size_t>(probe_dist_[idx]) < dist_here) return nullptr;
            if (slots_[idx].key == key) return &slots_[idx].value;
            match &= match - 1;
        }

        if (match_empty_in_group(meta)) return nullptr;
        g         = next_group(g);
        cur_dist += GROUP_SIZE;
    }
    return nullptr;
}

// ============================================================================
// insert — two-pass: find() for updates, insert_new() for new keys
//
// Two-pass is slightly more expensive for new keys (one extra find()) but
// keeps the update and insert code paths cleanly separated. The alternative
// (merging dedup check into the Robin Hood loop) is tricky because cur_key
// changes after each Robin Hood swap, making it unclear which key we're
// deduplicating against.
// ============================================================================
template <typename K, typename V, typename Hash>
void RHMapV4<K, V, Hash>::insert(const K& key, const V& value) {
    if (needs_resize()) resize();

    // Update path: key already exists
    if (V* found = find(key)) {
        *found = value;
        return;
    }

    // Insert path: key not present
    auto [h1, h2] = split_hash(key);
    insert_new(key, value, h2, h1);
}

// ============================================================================
// insert_new — Robin Hood insertion keeping all three arrays in sync
//
// This is the engineering heart of V4. Every Robin Hood swap requires updating
// metadata_, probe_dist_, AND slots_ in sync. Specifically:
//   - metadata_[idx] must hold the H2 of WHATEVER KEY IS CURRENTLY AT idx
//   - probe_dist_[idx] must reflect that key's distance from ITS own home
//   - slots_[idx] holds the actual {key, value}
//
// When we displace the resident at idx to place our entry:
//   1. Save resident's {h2, probe_dist, key, value}
//   2. Write our entry's {h2, probe_dist, key, value} into slot idx
//   3. Continue inserting the displaced entry (carrying its h2/dist/key/val)
// ============================================================================
template <typename K, typename V, typename Hash>
void RHMapV4<K, V, Hash>::insert_new(
    const K& key, const V& value, uint8_t h2, std::size_t h1)
{
    std::size_t g        = home_group(h1);
    K           cur_key  = key;
    V           cur_val  = value;
    uint8_t     cur_h2   = h2;
    uint8_t     cur_dist = 0; // capped at 255; with 75% load factor, stays well below

    for (std::size_t probe = 0; probe < num_groups_; ++probe) {
        std::size_t gs = group_start(g);

        // Process slots one by one within this group.
        // Robin Hood is inherently sequential — we can't vectorize the swap logic.
        // SIMD is used in find() for the lookup hot path; insert uses scalar here.
        for (std::size_t offset = 0; offset < GROUP_SIZE; ++offset) {
            std::size_t idx = gs + offset;

            // Case 1: empty slot — place the current entry here and we're done
            if (metadata_[idx] == CTRL_EMPTY) {
                metadata_[idx]   = cur_h2;
                probe_dist_[idx] = cur_dist;
                slots_[idx].key  = std::move(cur_key);
                slots_[idx].value = std::move(cur_val);
                ++size_;
                return;
            }

            // Case 2: Robin Hood — resident is "richer" (closer to its home),
            // so displace it and take its slot for our poorer (further-traveled) entry.
            //
            // KEY DIFFERENCE FROM V2: we must also swap the H2 fingerprint byte
            // in metadata_, because the SIMD scan relies on metadata_[idx] matching
            // the KEY currently stored at slots_[idx]. After we place our entry at idx,
            // metadata_[idx] must hold OUR h2, not the displaced entry's h2.
            if (probe_dist_[idx] < cur_dist) {
                // Save displaced entry's fingerprint BEFORE overwriting metadata_
                uint8_t displaced_h2   = metadata_[idx];
                uint8_t displaced_dist = probe_dist_[idx];

                // Place our current entry at this slot
                metadata_[idx]    = cur_h2;
                probe_dist_[idx]  = cur_dist;
                std::swap(cur_key, slots_[idx].key);
                std::swap(cur_val, slots_[idx].value);

                // Now carry the displaced entry forward
                cur_h2   = displaced_h2;
                cur_dist = displaced_dist;
                // cur_key and cur_val are now the displaced entry's data (after swap above)
            }

            // Move to next slot; the entry we're carrying is now one step further
            // from its home than it was at the previous slot.
            ++cur_dist;
        }

        g = next_group(g);
    }
    // If we reach here, the table is completely full — shouldn't happen with
    // correct load-factor management (needs_resize triggers at 75%).
}

// ============================================================================
// erase — backward-shift deletion, all three arrays kept in sync
//
// No tombstones are used. When a slot is erased, subsequent entries in the
// probe chain are shifted back by one position (probe_dist decremented),
// filling the gap. This keeps the table compact and the SIMD scan accurate.
//
// Each shift moves:
//   metadata_[cur]   ← metadata_[nxt]         (H2 fingerprint of the moved entry)
//   probe_dist_[cur] ← probe_dist_[nxt] - 1   (one closer to home now)
//   slots_[cur]      ← slots_[nxt]             (actual key-value data)
// ============================================================================
template <typename K, typename V, typename Hash>
bool RHMapV4<K, V, Hash>::erase(const K& key) {
    auto [h1, h2] = split_hash(key);
    std::size_t g        = home_group(h1);
    std::size_t cur_dist = 0;

    // ---- Step 1: find the slot using SIMD + Robin Hood early exit ----
    std::size_t found_idx = SIZE_MAX;
    for (std::size_t probe = 0; probe < num_groups_; ++probe) {
        std::size_t    gs   = group_start(g);
        const uint8_t* meta = metadata_.data() + gs;

        int match = match_h2_in_group(meta, h2);
        while (match) {
            int         offset    = __builtin_ctz(match);
            std::size_t idx       = gs + offset;
            std::size_t dist_here = cur_dist + static_cast<std::size_t>(offset);

            if (static_cast<std::size_t>(probe_dist_[idx]) < dist_here) {
                return false; // Robin Hood: key not in table
            }
            if (slots_[idx].key == key) {
                found_idx = idx;
                goto found; // break out of both loops cleanly
            }
            match &= match - 1;
        }

        if (match_empty_in_group(meta)) return false; // chain ended, not found
        g         = next_group(g);
        cur_dist += GROUP_SIZE;
    }
    return false; // probed all groups, not found

found:
    // ---- Step 2: backward-shift to fill the gap ----
    // Process in linear slot order (wraps around the full array, crosses group
    // boundaries naturally since we just use raw slot indices).
    std::size_t cur = found_idx;
    while (true) {
        std::size_t nxt = (cur + 1) % capacity_;

        // Stop conditions:
        // (a) Next slot is EMPTY → no further entries to pull back
        // (b) Next slot has probe_dist==0 → it's already at its home slot,
        //     pulling it back would put it one slot BEFORE its home (wrong)
        if (metadata_[nxt] == CTRL_EMPTY || probe_dist_[nxt] == 0) {
            metadata_[cur]   = CTRL_EMPTY; // mark vacated slot as empty
            probe_dist_[cur] = 0;
            break;
        }

        // Pull nxt → cur, keeping all three arrays in sync:
        metadata_[cur]    = metadata_[nxt];          // H2 fingerprint of moved entry
        probe_dist_[cur]  = probe_dist_[nxt] - 1;    // one closer to home now
        slots_[cur].key   = std::move(slots_[nxt].key);
        slots_[cur].value = std::move(slots_[nxt].value);
        cur = nxt;
    }

    --size_;
    return true;
}

// ============================================================================
// operator[]
// ============================================================================
template <typename K, typename V, typename Hash>
V& RHMapV4<K, V, Hash>::operator[](const K& key) {
    if (V* found = find(key)) return *found;
    insert(key, V{});
    return *find(key);
}

// ============================================================================
// resize — double capacity, rehash all live entries with Robin Hood logic
// ============================================================================
template <typename K, typename V, typename Hash>
void RHMapV4<K, V, Hash>::resize() {
    // Save old state
    std::vector<uint8_t> old_meta  = std::move(metadata_);
    std::vector<uint8_t> old_dist  = std::move(probe_dist_);
    std::vector<Slot>    old_slots = std::move(slots_);
    std::size_t          old_cap   = capacity_;

    // Initialize fresh table at double capacity
    capacity_   = old_cap * 2;
    num_groups_ = capacity_ / GROUP_SIZE;
    size_       = 0; // incremented by each insert_new() call below
    metadata_.assign(capacity_, CTRL_EMPTY);
    probe_dist_.assign(capacity_, 0);
    slots_.resize(capacity_);

    // Rehash all live entries using the full Robin Hood insert path.
    // Tombstone entries don't exist in V4 (backward-shift eliminates them).
    for (std::size_t i = 0; i < old_cap; ++i) {
        if (old_meta[i] != CTRL_EMPTY) {
            auto [h1, h2] = split_hash(old_slots[i].key);
            insert_new(old_slots[i].key, old_slots[i].value, h2, h1);
        }
    }
}

// ============================================================================
// Diagnostic methods
// probe_dist_[i] is stored explicitly (0-based), so diagnostics are O(N)
// without hash recomputation (unlike V1/V3 which compute distance on the fly).
// ============================================================================
template <typename K, typename V, typename Hash>
double RHMapV4<K, V, Hash>::average_probe_length() const {
    if (size_ == 0) return 0.0;
    std::size_t total = 0;
    for (std::size_t i = 0; i < capacity_; ++i) {
        if (metadata_[i] != CTRL_EMPTY) {
            total += probe_dist_at(i);
        }
    }
    return static_cast<double>(total) / size_;
}

template <typename K, typename V, typename Hash>
std::size_t RHMapV4<K, V, Hash>::max_probe_length() const {
    std::size_t max_p = 0;
    for (std::size_t i = 0; i < capacity_; ++i) {
        if (metadata_[i] != CTRL_EMPTY) {
            max_p = std::max(max_p, probe_dist_at(i));
        }
    }
    return max_p;
}

template <typename K, typename V, typename Hash>
std::vector<std::size_t> RHMapV4<K, V, Hash>::probe_length_distribution() const {
    std::vector<std::size_t> dist;
    dist.reserve(size_);
    for (std::size_t i = 0; i < capacity_; ++i) {
        if (metadata_[i] != CTRL_EMPTY) {
            dist.push_back(probe_dist_at(i));
        }
    }
    return dist;
}