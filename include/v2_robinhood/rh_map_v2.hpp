#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <stdexcept>
#include <utility>
#include <vector>

// ============================================================================
// Phase 2: Robin Hood hashing with backward-shift deletion
//
// Key changes from Phase 1 (linear probing with tombstones):
//
// 1. INSERTION — "Steal from the rich":
//    Each slot now stores its probe_distance (how far the entry sits from its
//    home slot). On insert, if the slot we're trying to place into is occupied
//    by an entry with a SMALLER probe distance (a "richer" entry — it got
//    lucky and landed close to home), we swap: displace the rich entry and
//    continue inserting the displaced entry. This keeps probe distances
//    roughly equal across all entries, bounding the tail.
//
// 2. DELETION — Backward-shift (no tombstones):
//    Instead of marking a deleted slot as DELETED and leaving a tombstone
//    that pollutes future probes, we shift subsequent entries backward by
//    one slot, decrementing their probe distances, until we reach an EMPTY
//    slot or an entry already at distance 0. This completely eliminates
//    the DELETED state and the tombstone_count bookkeeping.
//
// 3. LOOKUP — Early exit:
//    Because probe distances are monotonically bounded along any probe chain,
//    we can exit a find() early as soon as the current slot's probe_distance
//    is less than the distance we've traveled — our key cannot exist further
//    along the chain.
// ============================================================================

template <typename K, typename V, typename Hash = std::hash<K>>
class RHMapV2RobinHood {
public:
    // -------------------------------------------------------------------------
    // Public interface
    // -------------------------------------------------------------------------
    explicit RHMapV2RobinHood(std::size_t initial_capacity = 16);

    // Insert or update key-value pair
    void insert(const K& key, const V& value);

    // Find value by key — returns pointer to value or nullptr if not found
    V* find(const K& key);
    const V* find(const K& key) const;

    // Erase key — returns true if key was found and erased
    bool erase(const K& key);

    // Subscript operator (inserts default-constructed value if key not present)
    V& operator[](const K& key);

    std::size_t size()     const { return size_; }
    std::size_t capacity() const { return capacity_; }
    bool        empty()    const { return size_ == 0; }

    // ---- Diagnostic methods (used for benchmarking and README charts) -------
    double      average_probe_length()     const;
    std::size_t max_probe_length()         const;
    std::vector<std::size_t> probe_length_distribution() const;

private:
    // -------------------------------------------------------------------------
    // Slot state — DELETED is no longer used (backward-shift removes the need)
    // but kept in the enum so the intent is explicit in the code.
    // -------------------------------------------------------------------------
    enum class State : uint8_t {
        EMPTY    = 0,
        OCCUPIED = 1,
    };

    // -------------------------------------------------------------------------
    // A single slot in the table
    // probe_distance: how many hops from home this entry currently sits.
    //   0 = entry is in its ideal home slot
    //   1 = one slot past home, etc.
    // -------------------------------------------------------------------------
    struct Slot {
        State       state          = State::EMPTY;
        std::size_t probe_distance = 0;
        K           key{};
        V           value{};
    };

    // -------------------------------------------------------------------------
    // Private members
    // -------------------------------------------------------------------------
    std::vector<Slot> slots_;
    std::size_t       capacity_;
    std::size_t       size_;
    Hash              hasher_;

    // -------------------------------------------------------------------------
    // Private helpers
    // -------------------------------------------------------------------------

    // Fast modulo for power-of-2 capacity
    std::size_t slot_index(std::size_t hash_val) const {
        return hash_val & (capacity_ - 1);
    }

    // Next slot index (wraps around)
    std::size_t next_slot(std::size_t idx) const {
        return (idx + 1) & (capacity_ - 1);
    }

    // Resize when occupied slots exceed 75% of capacity.
    // No tombstones to account for — backward-shift keeps the table clean.
    bool needs_resize() const {
        return size_ * 4 >= capacity_ * 3;
    }

    // Probe distance for the occupied slot at index i
    std::size_t probe_length_at(std::size_t i) const {
        std::size_t home = slot_index(hasher_(slots_[i].key));
        return ((i - home + capacity_) & (capacity_ - 1)) + 1;
    }

    void resize();

    // Internal insert used during resize — skips the resize check, uses
    // Robin Hood logic so the invariant is maintained after every rehash.
    void insert_internal(std::vector<Slot>& slots, std::size_t cap,
                         K key, V value, std::size_t distance);
};

// ============================================================================
// Implementation
// ============================================================================

template <typename K, typename V, typename Hash>
RHMapV2RobinHood<K, V, Hash>::RHMapV2RobinHood(std::size_t initial_capacity)
    : size_(0)
{
    // Round up to the nearest power of 2
    capacity_ = 1;
    while (capacity_ < initial_capacity) capacity_ <<= 1;
    slots_.resize(capacity_);
}

// ----------------------------------------------------------------------------
// insert — Robin Hood "steal from the rich" insertion
// ----------------------------------------------------------------------------
template <typename K, typename V, typename Hash>
void RHMapV2RobinHood<K, V, Hash>::insert(const K& key, const V& value) {
    if (needs_resize()) resize();

    std::size_t idx          = slot_index(hasher_(key));
    K           cur_key      = key;
    V           cur_value    = value;
    std::size_t cur_distance = 0;

    while (true) {
        Slot& slot = slots_[idx];

        // Case 1: empty slot — place whatever we're currently carrying
        if (slot.state == State::EMPTY) {
            slot.state          = State::OCCUPIED;
            slot.key            = std::move(cur_key);
            slot.value          = std::move(cur_value);
            slot.probe_distance = cur_distance;
            ++size_;
            return;
        }

        // Case 2: same key — update value in place
        if (slot.key == cur_key) {
            slot.value = std::move(cur_value);
            return;
        }

        // Case 3: occupied by a different key.
        // Robin Hood rule: if the RESIDENT entry is closer to home
        // ("richer") than the one we're carrying, swap them.
        // The displaced entry continues searching from here.
        if (slot.probe_distance < cur_distance) {
            std::swap(cur_key,      slot.key);
            std::swap(cur_value,    slot.value);
            std::swap(cur_distance, slot.probe_distance);
        }

        idx = next_slot(idx);
        ++cur_distance;
    }
}

// ----------------------------------------------------------------------------
// find — with Robin Hood early-exit optimization
// ----------------------------------------------------------------------------
template <typename K, typename V, typename Hash>
V* RHMapV2RobinHood<K, V, Hash>::find(const K& key) {
    std::size_t idx          = slot_index(hasher_(key));
    std::size_t cur_distance = 0;

    while (true) {
        Slot& slot = slots_[idx];

        // Empty slot: key definitely not in the table
        if (slot.state == State::EMPTY) {
            return nullptr;
        }

        // Found the key
        if (slot.key == key) {
            return &slot.value;
        }

        // Robin Hood early exit: if the entry here is closer to home
        // than we've already traveled, our key would have displaced it
        // during insertion — so it can't be further along.
        if (slot.probe_distance < cur_distance) {
            return nullptr;
        }

        idx = next_slot(idx);
        ++cur_distance;
    }
}

template <typename K, typename V, typename Hash>
const V* RHMapV2RobinHood<K, V, Hash>::find(const K& key) const {
    std::size_t idx          = slot_index(hasher_(key));
    std::size_t cur_distance = 0;

    while (true) {
        const Slot& slot = slots_[idx];

        if (slot.state == State::EMPTY)  return nullptr;
        if (slot.key == key)             return &slot.value;
        if (slot.probe_distance < cur_distance) return nullptr;

        idx = next_slot(idx);
        ++cur_distance;
    }
}

// ----------------------------------------------------------------------------
// erase — backward-shift deletion, no tombstones
// ----------------------------------------------------------------------------
template <typename K, typename V, typename Hash>
bool RHMapV2RobinHood<K, V, Hash>::erase(const K& key) {
    std::size_t idx          = slot_index(hasher_(key));
    std::size_t cur_distance = 0;

    // Step 1: find the slot containing the key
    while (true) {
        Slot& slot = slots_[idx];

        if (slot.state == State::EMPTY) {
            return false; // key not in table
        }
        if (slot.key == key) {
            break; // found — idx points at the slot to remove
        }
        // Early exit: same Robin Hood invariant applies to lookups
        if (slot.probe_distance < cur_distance) {
            return false;
        }

        idx = next_slot(idx);
        ++cur_distance;
    }

    // Step 2: backward-shift — pull subsequent entries back one slot,
    // decrementing their probe_distance, until we reach an EMPTY slot
    // or an entry that's already at its home (probe_distance == 0,
    // meaning shifting it back would put it one-before-home, which is wrong).
    std::size_t cur = idx;
    while (true) {
        std::size_t nxt      = next_slot(cur);
        Slot&       nxt_slot = slots_[nxt];

        if (nxt_slot.state != State::OCCUPIED || nxt_slot.probe_distance == 0) {
            // Stop shifting — clear the current slot
            slots_[cur].state          = State::EMPTY;
            slots_[cur].probe_distance = 0;
            break;
        }

        // Pull the next entry back by one position
        slots_[cur].state          = State::OCCUPIED;
        slots_[cur].key            = std::move(nxt_slot.key);
        slots_[cur].value          = std::move(nxt_slot.value);
        slots_[cur].probe_distance = nxt_slot.probe_distance - 1;

        cur = nxt;
    }

    --size_;
    return true;
}

// ----------------------------------------------------------------------------
// operator[] — Robin Hood insert on miss, direct return on hit
// ----------------------------------------------------------------------------
template <typename K, typename V, typename Hash>
V& RHMapV2RobinHood<K, V, Hash>::operator[](const K& key) {
    // First try to find the key — if it exists, return a reference
    if (V* found = find(key)) {
        return *found;
    }

    // Not found — insert a default-constructed value
    insert(key, V{});

    // find() again to get a pointer to the newly inserted slot's value
    return *find(key);
}

// ----------------------------------------------------------------------------
// resize — double capacity, rehash everything with Robin Hood logic
// ----------------------------------------------------------------------------
template <typename K, typename V, typename Hash>
void RHMapV2RobinHood<K, V, Hash>::resize() {
    std::size_t new_capacity = capacity_ * 2;
    std::vector<Slot> new_slots(new_capacity);

    for (Slot& slot : slots_) {
        if (slot.state == State::OCCUPIED) {
            std::size_t home = hasher_(slot.key) & (new_capacity - 1);
            insert_internal(new_slots, new_capacity,
                            std::move(slot.key), std::move(slot.value),
                            0);
        }
    }

    slots_    = std::move(new_slots);
    capacity_ = new_capacity;
    // size_ stays the same
}

// ----------------------------------------------------------------------------
// insert_internal — Robin Hood insert into an arbitrary slot array
// (used during resize so the invariant is maintained after rehash)
// ----------------------------------------------------------------------------
template <typename K, typename V, typename Hash>
void RHMapV2RobinHood<K, V, Hash>::insert_internal(
    std::vector<Slot>& slots, std::size_t cap,
    K key, V value, std::size_t distance)
{
    std::size_t idx = hasher_(key) & (cap - 1);
    idx = (idx + distance) & (cap - 1);

    while (true) {
        Slot& slot = slots[idx];

        if (slot.state == State::EMPTY) {
            slot.state          = State::OCCUPIED;
            slot.key            = std::move(key);
            slot.value          = std::move(value);
            slot.probe_distance = distance;
            return;
        }

        if (slot.probe_distance < distance) {
            std::swap(key,      slot.key);
            std::swap(value,    slot.value);
            std::swap(distance, slot.probe_distance);
        }

        idx = (idx + 1) & (cap - 1);
        ++distance;
    }
}

// ----------------------------------------------------------------------------
// Diagnostic methods
// ----------------------------------------------------------------------------
template <typename K, typename V, typename Hash>
double RHMapV2RobinHood<K, V, Hash>::average_probe_length() const {
    if (size_ == 0) return 0.0;
    std::size_t total = 0;
    for (std::size_t i = 0; i < capacity_; ++i) {
        if (slots_[i].state == State::OCCUPIED) {
            total += probe_length_at(i);
        }
    }
    return static_cast<double>(total) / size_;
}

template <typename K, typename V, typename Hash>
std::size_t RHMapV2RobinHood<K, V, Hash>::max_probe_length() const {
    std::size_t max_p = 0;
    for (std::size_t i = 0; i < capacity_; ++i) {
        if (slots_[i].state == State::OCCUPIED) {
            max_p = std::max(max_p, probe_length_at(i));
        }
    }
    return max_p;
}

template <typename K, typename V, typename Hash>
std::vector<std::size_t> RHMapV2RobinHood<K, V, Hash>::probe_length_distribution() const {
    std::vector<std::size_t> dist;
    dist.reserve(size_);
    for (std::size_t i = 0; i < capacity_; ++i) {
        if (slots_[i].state == State::OCCUPIED) {
            dist.push_back(probe_length_at(i));
        }
    }
    return dist;
}