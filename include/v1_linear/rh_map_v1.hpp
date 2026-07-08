#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <stdexcept>
#include <utility>
#include <vector>
#include <algorithm>

// ============================================================================
// Phase 1: Basic open-addressing hash table with linear probing
// Phase 2: Will add Robin Hood insertion + backward-shift deletion
// Phase 3: Will add SIMD group probing + control byte metadata array
// ============================================================================

template <typename K, typename V, typename Hash = std::hash<K>>
class RHMapV1Linear {
public:
    // -------------------------------------------------------------------------
    // Public interface
    // -------------------------------------------------------------------------
    explicit RHMapV1Linear(std::size_t initial_capacity = 16);

    // Insert or update key-value pair
    void insert(const K& key, const V& value);

    // Find value by key, returns pointer to value or nullptr if not found
    V* find(const K& key);
    const V* find(const K& key) const;

    // Erase key, returns true if key was found and erased
    bool erase(const K& key);

    // Subscript operator (insert default if not found)
    V& operator[](const K& key);

    std::size_t size()     const { return size_; }
    std::size_t capacity() const { return capacity_; }
    bool        empty()    const { return size_ == 0; }

    // For benchmarking/debugging: average probe length
    double average_probe_length() const;


    // For benchmarking/debugging: longest probe chain in the table
    std::size_t max_probe_length() const;

    // For benchmarking/debugging: probe length for every occupied slot,
    // used to build histograms showing distribution shape (not just average)
    std::vector<std::size_t> probe_length_distribution() const;

private:
    // -------------------------------------------------------------------------
    // Slot state
    // -------------------------------------------------------------------------
    enum class State : uint8_t {
        EMPTY    = 0,  // never been used
        OCCUPIED = 1,  // holds a live key-value pair
        DELETED  = 2   // tombstone (key erased, probe chain must not stop here)
    };

    // -------------------------------------------------------------------------
    // A single slot in the table
    // -------------------------------------------------------------------------
    struct Slot {
        State state = State::EMPTY;
        K     key{};
        V     value{};
    };

    // -------------------------------------------------------------------------
    // Private members
    // -------------------------------------------------------------------------
    std::vector<Slot> slots_;
    std::size_t       capacity_;  // always a power of 2
    std::size_t       size_;      // number of OCCUPIED slots
    std::size_t       tombstones_; // number of DELETED slots
    Hash              hasher_;

    // -------------------------------------------------------------------------
    // Private helpers
    // -------------------------------------------------------------------------

    // Fast modulo for power-of-2 capacity
    std::size_t slot_index(std::size_t hash_val) const {
        return hash_val & (capacity_ - 1);
    }

    // Next slot (wraps around)
    std::size_t next_slot(std::size_t idx) const {
        return (idx + 1) & (capacity_ - 1);
    }

    // Probe distance for an occupied slot at index i (1 = found on first try)
    std::size_t probe_length_at(std::size_t i) const {
        std::size_t home = slot_index(hasher_(slots_[i].key));
        std::size_t probes = (i - home + capacity_) & (capacity_ - 1);
        return probes + 1;
    }

    // Check if resize is needed
    // Resize when (occupied + tombstones) > 75% of capacity
    // Tombstones count because they take up probe chain space
    bool needs_resize() const {
        return (size_ + tombstones_) * 4 >= capacity_ * 3;
    }

    void resize();
    void insert_internal(std::vector<Slot>& slots, std::size_t cap,
                         const K& key, const V& value);
};

// ============================================================================
// Implementation (in header since it's a template)
// ============================================================================

template <typename K, typename V, typename Hash>
RHMapV1Linear<K, V, Hash>::RHMapV1Linear(std::size_t initial_capacity)
    : capacity_(initial_capacity)
    , size_(0)
    , tombstones_(0)
{
    // Capacity must be a power of 2 for fast modulo
    // Round up to nearest power of 2
    capacity_ = 1;
    while (capacity_ < initial_capacity) capacity_ <<= 1;
    slots_.resize(capacity_);
}

// ----------------------------------------------------------------------------
// insert
// ----------------------------------------------------------------------------
template <typename K, typename V, typename Hash>
void RHMapV1Linear<K, V, Hash>::insert(const K& key, const V& value) {
    if (needs_resize()) resize();

    std::size_t idx = slot_index(hasher_(key));

    while (true) {
        Slot& slot = slots_[idx];

        if (slot.state == State::EMPTY || slot.state == State::DELETED) {
            // Found a free slot — insert here
            bool was_tombstone = (slot.state == State::DELETED);
            slot.state = State::OCCUPIED;
            slot.key   = key;
            slot.value = value;
            ++size_;
            if (was_tombstone) --tombstones_;
            return;
        }

        if (slot.state == State::OCCUPIED && slot.key == key) {
            // Key already exists — update value
            slot.value = value;
            return;
        }

        // Slot is occupied by a different key — probe forward
        idx = next_slot(idx);
    }
}

// ----------------------------------------------------------------------------
// find
// ----------------------------------------------------------------------------
template <typename K, typename V, typename Hash>
V* RHMapV1Linear<K, V, Hash>::find(const K& key) {
    std::size_t idx = slot_index(hasher_(key));

    while (true) {
        Slot& slot = slots_[idx];

        if (slot.state == State::EMPTY) {
            // Empty slot breaks the probe chain — key definitely not here
            return nullptr;
        }

        if (slot.state == State::OCCUPIED && slot.key == key) {
            return &slot.value;
        }

        // DELETED or wrong key — keep probing
        idx = next_slot(idx);
    }
}

template <typename K, typename V, typename Hash>
const V* RHMapV1Linear<K, V, Hash>::find(const K& key) const {
    std::size_t idx = slot_index(hasher_(key));

    while (true) {
        const Slot& slot = slots_[idx];

        if (slot.state == State::EMPTY)  return nullptr;
        if (slot.state == State::OCCUPIED && slot.key == key)
            return &slot.value;

        idx = next_slot(idx);
    }
}

// ----------------------------------------------------------------------------
// erase
// ----------------------------------------------------------------------------
template <typename K, typename V, typename Hash>
bool RHMapV1Linear<K, V, Hash>::erase(const K& key) {
    std::size_t idx = slot_index(hasher_(key));

    while (true) {
        Slot& slot = slots_[idx];

        if (slot.state == State::EMPTY) {
            return false; // not found
        }

        if (slot.state == State::OCCUPIED && slot.key == key) {
            // Mark as DELETED (tombstone) — don't mark EMPTY because
            // that would break probe chains for other keys
            slot.state = State::DELETED;
            --size_;
            ++tombstones_;
            return true;
        }

        idx = next_slot(idx);
    }
}

// ----------------------------------------------------------------------------
// operator[]
// ----------------------------------------------------------------------------
template <typename K, typename V, typename Hash>
V& RHMapV1Linear<K, V, Hash>::operator[](const K& key) {
    if (needs_resize()) resize();

    std::size_t idx = slot_index(hasher_(key));

    while (true) {
        Slot& slot = slots_[idx];

        if (slot.state == State::EMPTY || slot.state == State::DELETED) {
            bool was_tombstone = (slot.state == State::DELETED);
            slot.state = State::OCCUPIED;
            slot.key   = key;
            slot.value = V{};
            ++size_;
            if (was_tombstone) --tombstones_;
            return slot.value;
        }

        if (slot.state == State::OCCUPIED && slot.key == key) {
            return slot.value;
        }

        idx = next_slot(idx);
    }
}

// ----------------------------------------------------------------------------
// resize
// ----------------------------------------------------------------------------
template <typename K, typename V, typename Hash>
void RHMapV1Linear<K, V, Hash>::resize() {
    std::size_t new_capacity = capacity_ * 2;
    std::vector<Slot> new_slots(new_capacity);

    // Rehash all OCCUPIED slots into new table
    // (DELETED tombstones are dropped — resize cleans them up)
    for (const Slot& slot : slots_) {
        if (slot.state == State::OCCUPIED) {
            insert_internal(new_slots, new_capacity, slot.key, slot.value);
        }
    }

    slots_     = std::move(new_slots);
    capacity_  = new_capacity;
    tombstones_ = 0;
    // size_ stays the same — same number of occupied entries
}

// ----------------------------------------------------------------------------
// insert_internal (used during resize — skips resize check)
// ----------------------------------------------------------------------------
template <typename K, typename V, typename Hash>
void RHMapV1Linear<K, V, Hash>::insert_internal(std::vector<Slot>& slots,
                                         std::size_t cap,
                                         const K& key, const V& value) {
    std::size_t idx = hasher_(key) & (cap - 1);

    while (true) {
        Slot& slot = slots[idx];
        if (slot.state != State::OCCUPIED) {
            slot.state = State::OCCUPIED;
            slot.key   = key;
            slot.value = value;
            return;
        }
        idx = (idx + 1) & (cap - 1);
    }
}

// ----------------------------------------------------------------------------
// average_probe_length (for benchmarking/debugging)
// ----------------------------------------------------------------------------
template <typename K, typename V, typename Hash>
double RHMapV1Linear<K, V, Hash>::average_probe_length() const {
    if (size_ == 0) return 0.0;

    std::size_t total_probes = 0;
    for (std::size_t i = 0; i < capacity_; ++i) {
        if (slots_[i].state == State::OCCUPIED) {
            total_probes += probe_length_at(i);
        }
    }
    return static_cast<double>(total_probes) / size_;
}

template <typename K, typename V, typename Hash>
std::size_t RHMapV1Linear<K, V, Hash>::max_probe_length() const {
    std::size_t max_probes = 0;
    for (std::size_t i = 0; i < capacity_; ++i) {
        if (slots_[i].state == State::OCCUPIED) {
            max_probes = std::max(max_probes, probe_length_at(i));
        }
    }
    return max_probes;
}

template <typename K, typename V, typename Hash>
std::vector<std::size_t> RHMapV1Linear<K, V, Hash>::probe_length_distribution() const {
    std::vector<std::size_t> distribution;
    distribution.reserve(size_);
    for (std::size_t i = 0; i < capacity_; ++i) {
        if (slots_[i].state == State::OCCUPIED) {
            distribution.push_back(probe_length_at(i));
        }
    }
    return distribution;
}