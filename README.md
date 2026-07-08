# Robin Hood + SIMD Hash Table

A cache-efficient open-addressed hash map built from scratch in C++17,
benchmarked against `std::unordered_map` and `absl::flat_hash_map`.

The project implements four progressively more sophisticated designs,
each demonstrating a distinct systems technique:

| Version | Technique | Key property |
|---------|-----------|--------------|
| V1 | Linear probing | Baseline open-addressing |
| V2 | Robin Hood hashing | Bounded worst-case probe length |
| V3 | SIMD Swiss table | Cache-line-efficient group scanning |
| V4 | Robin Hood + SIMD | Both techniques combined |

---

## Results Summary

All benchmarks run on: Intel Core i7 (16 × 2611 MHz), L1d 48 KiB, L2 1280 KiB, L3 20 MB.
Compiled with GCC, `-O3 -march=native`. Each benchmark repeated 5× (mean reported).

### Lookup latency (100K integer keys)

| Implementation | Hit latency | Miss latency |
|---|---|---|
| `std::unordered_map` | 15.2 ns | 18.9 ns |
| V1 (linear probing) | 7.42 ns | 14.2 ns |
| V2 (Robin Hood) | 8.21 ns | 14.4 ns |
| **V3 (SIMD Swiss)** | **5.85 ns** | **6.08 ns** |
| **V4 (RH + SIMD)** | **6.38 ns** | **6.22 ns** |
| `absl::flat_hash_map` | 4.29 ns | 8.20 ns |

**V3 and V4 beat `absl::flat_hash_map` on lookup-miss at 100K elements**
(6.08 ns and 6.22 ns vs absl's 8.20 ns).

### L3 cache misses (Valgrind Cachegrind, 100K insert + 100K lookup)

| Implementation | LLd misses | LLd miss rate |
|---|---|---|
| `absl::flat_hash_map` | 58,843 | 0.7% |
| **V3 (SIMD Swiss)** | **93,684** | **0.7%** |
| **V4 (RH + SIMD)** | **99,815** | **0.5%** |
| V1 (linear probing) | 120,302 | 1.3% |
| V2 (Robin Hood) | 218,605 | 2.1% |
| `std::unordered_map` | 111,916 | 0.5%* |

*std achieves a low L3 miss rate because most of its data references are
L1 misses (pointer-chasing into heap-allocated nodes) — it's not cache-efficient,
it just has a small working set. Its D1 miss count (1,298,083) is 2× higher than
every other implementation.

### Max probe length (the Robin Hood story)

| Table size | V1 (linear) | V2 (Robin Hood) | V3 (SIMD) | V4 (RH+SIMD) |
|---|---|---|---|---|
| 1,000 | 12 | 5 | 24 | **19** |
| 10,000 | 41 | 11 | 62 | **23** |
| 100,000 | 17 | 7 | 24 | **19** |

V4 cuts V3's worst-case probe length by **2.7× at 10K elements** (62 → 23)
while maintaining competitive lookup throughput. Average probe lengths are
identical between V2 and V4, and between V3 and V4 — Robin Hood redistributes
variance without changing total work.

---

## Architecture

### V1 — Linear Probing

Standard open-addressing with a flat slot array. Each slot stores
`{state, key, value}`. On collision, probe forward linearly until an empty slot.
Deletion uses tombstones (DELETED markers) to avoid breaking probe chains.

```
slots: [ {state|key|val} | {state|key|val} | {state|key|val} | ... ]
         slot 0             slot 1             slot 2
```

**Why it beats `std::unordered_map`:** eliminates per-node heap allocation and
pointer chasing. All data is contiguous in memory.

**Why it loses to absl:** every probe step loads a full slot (key + value) to
check if it matches. At 100K elements the table exceeds L2 cache, so each
probe step is a potential L3 miss.

---

### V2 — Robin Hood Hashing

Adds a `probe_distance` field to each slot. The "steal from the rich" insertion
rule: when inserting, if the slot we want is occupied by an entry closer to its
home slot (a "rich" entry), swap them and continue inserting the displaced entry.
This equalizes probe distances across all entries.

Deletion uses backward-shift instead of tombstones: when a slot is erased,
subsequent entries are pulled back one position (probe distance decremented)
until an empty slot or a distance-0 entry is reached. No tombstones, no
probe-chain pollution.

**What Robin Hood improves:** max probe length drops from 41 to 11 at 10K
elements — a 3.7× improvement. This directly reduces worst-case lookup latency.

**What Robin Hood does NOT improve:** average probe length is unchanged (1.77
for both V1 and V2 at 10K). Robin Hood redistributes variance, it does not
reduce total work.

**Why V2 has worse cache behavior than V1:** Robin Hood swaps during insertion
scatter entries away from their natural home positions. The backward-shift
deletion touches many slots per erase. Result: 2.1% L3 miss rate vs V1's 1.3%.

---

### V3 — SIMD Swiss Table

The fundamental redesign: **two parallel arrays** instead of one interleaved array.

```
metadata_: [ m0 | m1 | m2 | ... | m15 | m16 | ... ]   ← 1 byte per slot
             ↑ one 64-byte cache line covers 64 slots

slots_:    [ {K,V} | {K,V} | {K,V} | ... ]            ← separate array
```

Each metadata byte encodes:
- `0x80` — EMPTY (MSB=1)
- `0xFE` — DELETED tombstone (MSB=1)
- `0x00–0x7F` — OCCUPIED, lower 7 bits = H2 (hash fingerprint, MSB=0)

**Hash splitting:**
```cpp
uint64_t h = hasher_(key);
size_t  H1 = h >> 7;     // selects home group of 16 slots
uint8_t H2 = h & 0x7F;  // fingerprint stored in metadata byte
```

**SIMD group probe (the core loop):**
```cpp
// Load 16 metadata bytes → one cache line load
__m128i meta   = _mm_loadu_si128(metadata_ + group_start);

// Broadcast H2 to all 16 lanes
__m128i target = _mm_set1_epi8(h2);

// Compare all 16 simultaneously → 16-bit bitmask of candidates
int match = _mm_movemask_epi8(_mm_cmpeq_epi8(target, meta));

// Only load key-value data for set bits (typically 0–1 per group)
while (match) {
    int offset = __builtin_ctz(match);
    if (slots_[group_start + offset].key == key) return &slots_[...].value;
    match &= match - 1;
}
```

**Why this works:** one cache line of metadata covers 64 slots. The SIMD
comparison eliminates ~63/64 candidates before touching the key-value array.
Most lookups require zero or one key comparisons. This is why V3 matches
absl's L3 miss rate (0.7%) despite executing more total instructions.

---

### V4 — Robin Hood + SIMD (the actual project goal)

Combines both techniques using **three parallel arrays**:

```
metadata_[i]   : H2 fingerprint or CTRL_EMPTY (for SIMD scanning)
probe_dist_[i] : Robin Hood distance (for early-exit and swap decisions)
slots_[i]      : {K, V} actual data
```

**Lookup** uses SIMD first, then Robin Hood early exit per candidate:
```cpp
// SIMD: find H2 candidates in this group (same as V3)
int match = match_h2_in_group(meta, h2);
while (match) {
    int offset    = __builtin_ctz(match);
    size_t idx    = group_start + offset;

    // Robin Hood early exit: if resident is closer to home than we've traveled,
    // our key can't be here (it would have displaced this entry during insertion)
    if (probe_dist_[idx] < dist_traveled) return nullptr;

    if (slots_[idx].key == key) return &slots_[idx].value;
    match &= match - 1;
}
```

**The engineering challenge:** every Robin Hood swap must update all three arrays
in sync. When entry A displaces entry B at slot `idx`:
```cpp
// Save B's fingerprint BEFORE overwriting metadata_
uint8_t b_h2   = metadata_[idx];
uint8_t b_dist = probe_dist_[idx];

// Write A into slot idx — metadata must reflect A's H2, not B's
metadata_[idx]   = a_h2;       // ← critical: SIMD scan must find A here
probe_dist_[idx] = a_dist;
std::swap(a_key, slots_[idx].key);
std::swap(a_val, slots_[idx].value);

// Continue inserting B (now carrying b_h2, b_dist, b_key, b_val)
```

This metadata synchronization is why production Swiss tables (absl, hashbrown)
choose NOT to use Robin Hood — they avoid the three-array bookkeeping by
accepting slightly higher probe-length variance, controlled instead by
triangular group probing. V4 demonstrates the combination IS implementable,
at the cost of higher insert overhead.

**Erase** uses backward-shift (no tombstones), keeping all three arrays in sync
during each slot shift — the same synchronization requirement as insert swaps.

---

## Why V2 Has Higher L3 Misses Than V1

This is the most counterintuitive result and worth explaining carefully.

Robin Hood insertion displaces "rich" entries from positions close to their
home slot, pushing them further away to make room for "poorer" entries.
This equalization means entries are more spread out relative to their home
positions than in plain linear probing — the backward-shift deletion compounds
this by touching many slots per erase, each potentially in a different cache
line.

The result: V2's L3 miss rate (2.1%) is worse than V1 (1.3%), even though
V2 has better probe-length distribution. **Robin Hood optimizes for compute
work (comparisons), not memory access patterns.** SIMD group probing (V3/V4)
addresses the right bottleneck at 100K+ elements: memory access, not
comparison count.

---

## Build Instructions

**Requirements:**
- Linux (WSL2 works; `perf` requires native Linux)
- GCC or Clang with C++17 support
- CMake 3.14+
- CPU with SSE2 support (AVX2 recommended, detected automatically via `-march=native`)

```bash
git clone https://github.com/GreekGod10/robinhood-simd-hashmap
cd robinhood-simd-hashmap
mkdir build && cd build
cmake .. -DCMAKE_BUILD_TYPE=Release
cmake --build . -j$(nproc)
```

**Run unit tests:**
```bash
./tests/unit_tests
```

**Run benchmarks:**
```bash
# Full benchmark suite (all versions vs absl vs std)
./benchmarks/bench_rh_map_v4 \
  --benchmark_repetitions=5 \
  --benchmark_report_aggregates_only=true

# Per-phase benchmarks
./benchmarks/bench_rh_map_v1   # V1 vs std vs absl
./benchmarks/bench_rh_map_v2   # V2 vs V1 vs absl
./benchmarks/bench_rh_map_v3   # V3 vs all
./benchmarks/bench_rh_map_v4   # V4 vs V3 vs V2 vs absl
```

**Probe length distribution dump (generates CSVs for plotting):**
```bash
./benchmarks/dump_probe_distribution_v1 100000
./benchmarks/dump_probe_distribution_v2 100000
./benchmarks/dump_probe_distribution_v3 100000
./benchmarks/dump_probe_distribution_v4 100000
```

**Cache profiling (requires Valgrind):**
```bash
sudo apt install valgrind

valgrind --tool=cachegrind \
         --cache-sim=yes \
         ./benchmarks/perf_driver v4 2>&1 | tail -15
```

---

## Project Structure

```
include/
  v1_linear/rh_map_v1.hpp       # Linear probing (RHMapV1Linear)
  v2_robinhood/rh_map_v2.hpp    # Robin Hood (RHMapV2RobinHood)
  v3_simd/rh_map_v3.hpp         # SIMD Swiss table (RHMapV3SIMD)
  v4_rh_simd/rh_map_v4.hpp      # Robin Hood + SIMD (RHMapV4)
tests/
  v1_linear/test_rh_map_v1.cpp
  v2_robinhood/test_rh_map_v2.cpp
  v3_simd/test_rh_map_v3.cpp
  v4_rh_simd/test_rh_map_v4.cpp
benchmarks/
  v1_linear/bench_rh_map_v1.cpp
  v2_robinhood/bench_rh_map_v2.cpp
  v3_simd/bench_rh_map_v3.cpp
  v4_rh_simd/bench_rh_map_v4.cpp
  perf_driver.cpp                # Cachegrind workload driver
results/
  phase1_results.txt             # Baseline timing (V1)
  phase2_results.txt             # Robin Hood timing (V2)
  phase3_results.txt             # SIMD timing (V3)
  phase4_results.txt             # Combined timing (V4)
  phase*_probe_distribution.csv  # Probe length histograms
  cachegrind_summary.txt         # Cache miss measurements
```

---

## Honest Tradeoff Analysis

No single version wins across all metrics. Each makes a different tradeoff:

**V1 (linear probing):** fastest inserts, lowest instruction count, but
worst lookup latency at large scale and unbounded worst-case probe length.
Right choice for write-heavy workloads at small to medium table sizes.

**V2 (Robin Hood):** best worst-case probe length (max=7–11 vs V1's 17–41),
but highest L3 miss rate (2.1%) due to displacement-scattered entries.
The variance reduction doesn't translate to faster lookup when memory
access is the bottleneck. Right choice only when tail latency matters
more than throughput AND the table fits comfortably in cache.

**V3 (SIMD Swiss):** best lookup throughput at large scale, matches absl's
L3 miss rate (0.7%), beats absl on lookup-miss at 100K. Accepts higher
worst-case probe length (max=62 at 10K) since SIMD makes each group probe
cheap. Right choice for read-heavy workloads at large scale.

**V4 (Robin Hood + SIMD):** the combination this project set out to build.
Achieves bounded probe lengths (max=23 at 10K, vs V3's 62) while maintaining
SIMD cache efficiency (0.5% L3 miss rate). Pays higher insert cost due to
three-array synchronization on every Robin Hood swap. Right choice when both
tail latency and large-scale throughput matter.

**`absl::flat_hash_map`** remains faster on lookup-hit and insert across
most workloads — the result of years of engineering, a better hash function
(absl uses a cryptographic-quality hash vs `std::hash<int>` which is the
identity function on GCC), and production-grade memory allocation tuning.
V3 and V4 beat absl on lookup-miss at 100K — a real win — but not broadly.

---

## What I Would Add With More Time

- **Better hash function:** replacing `std::hash<int>` (identity on GCC)
  with wyhash or a Fibonacci mixer would improve probe-length distribution
  significantly and close more of the gap with absl on lookup-hit.
- **AVX2 group probing:** doubling group size from 16 to 32 bytes would
  halve the number of group probe steps needed per lookup.
- **Triangular group probing:** replacing linear group probing with
  triangular-number steps reduces secondary clustering at the group level —
  this is what absl actually uses.
- **Aligned metadata allocation:** 64-byte aligning the metadata array
  guarantees each group probe loads exactly one cache line.
- **String key benchmarks:** `std::hash<std::string>` is not the identity
  function, so string workloads would tell a meaningfully different
  performance story.

---

## References

- Matt Kulukundis, "Designing a Fast, Efficient, Cache-friendly Hash Table,
  Step by Step" (CppCon 2017) — Swiss table design
- Sebastian Sylvan, "Robin Hood Hashing" — backward-shift deletion
- Rust `hashbrown` source — well-commented SIMD group probing implementation
- Pedro Celis, "Robin Hood Hashing" (1986) — original paper
- Abseil C++ library (`absl::flat_hash_map`) — production Swiss table
