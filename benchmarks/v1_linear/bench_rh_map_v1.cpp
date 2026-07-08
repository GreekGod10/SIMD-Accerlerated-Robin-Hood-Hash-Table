#include <benchmark/benchmark.h>
#include "v1_linear/rh_map_v1.hpp"
#include <unordered_map>
#include <absl/container/flat_hash_map.h>
#include <string>
#include <random>
#include <vector>

// ============================================================================
// Helper: generate random keys for benchmarking
// ============================================================================
static std::vector<int> generate_int_keys(std::size_t n) {
    std::vector<int> keys(n);
    std::mt19937 rng(42); // fixed seed for reproducibility
    std::uniform_int_distribution<int> dist(0, 10'000'000);
    for (auto& k : keys) k = dist(rng);
    return keys;
}
static std::vector<int> generate_miss_keys(std::size_t n) {
    std::vector<int> keys(n);
    std::mt19937 rng(123); // different seed from insert keys
    std::uniform_int_distribution<int> dist(-10'000'000, -1); // disjoint range
    for (auto& k : keys) k = dist(rng);
    return keys;
}

// ============================================================================
// Insert benchmarks — int keys
// ============================================================================
static void BM_RHMapV1Linear_Insert_Int(benchmark::State& state) {
    auto keys = generate_int_keys(state.range(0));
    for (auto _ : state) {
        RHMapV1Linear<int, int> map;
        for (int k : keys) map.insert(k, k);
    }
}
BENCHMARK(BM_RHMapV1Linear_Insert_Int)->Arg(1000)->Arg(10000)->Arg(100000);

static void BM_StdUnorderedMap_Insert_Int(benchmark::State& state) {
    auto keys = generate_int_keys(state.range(0));
    for (auto _ : state) {
        std::unordered_map<int, int> map;
        for (int k : keys) map[k] = k;
    }
}
BENCHMARK(BM_StdUnorderedMap_Insert_Int)->Arg(1000)->Arg(10000)->Arg(100000);

static void BM_AbslFlatHashMap_Insert_Int(benchmark::State& state) {
    auto keys = generate_int_keys(state.range(0));
    for (auto _ : state) {
        absl::flat_hash_map<int, int> map;
        for (int k : keys) map[k] = k;
    }
}
BENCHMARK(BM_AbslFlatHashMap_Insert_Int)->Arg(1000)->Arg(10000)->Arg(100000);

// ============================================================================
// Lookup benchmarks (hit) — int keys
// ============================================================================
static void BM_RHMapV1Linear_LookupHit_Int(benchmark::State& state) {
    auto keys = generate_int_keys(state.range(0));
    RHMapV1Linear<int, int> map;
    for (int k : keys) map.insert(k, k);

    std::size_t i = 0;
    for (auto _ : state) {
        benchmark::DoNotOptimize(map.find(keys[i % keys.size()]));
        ++i;
    }
}
BENCHMARK(BM_RHMapV1Linear_LookupHit_Int)->Arg(1000)->Arg(10000)->Arg(100000);

static void BM_StdUnorderedMap_LookupHit_Int(benchmark::State& state) {
    auto keys = generate_int_keys(state.range(0));
    std::unordered_map<int, int> map;
    for (int k : keys) map[k] = k;

    std::size_t i = 0;
    for (auto _ : state) {
        benchmark::DoNotOptimize(map.find(keys[i % keys.size()]));
        ++i;
    }
}
BENCHMARK(BM_StdUnorderedMap_LookupHit_Int)->Arg(1000)->Arg(10000)->Arg(100000);

static void BM_AbslFlatHashMap_LookupHit_Int(benchmark::State& state) {
    auto keys = generate_int_keys(state.range(0));
    absl::flat_hash_map<int, int> map;
    for (int k : keys) map[k] = k;

    std::size_t i = 0;
    for (auto _ : state) {
        benchmark::DoNotOptimize(map.find(keys[i % keys.size()]));
        ++i;
    }
}
BENCHMARK(BM_AbslFlatHashMap_LookupHit_Int)->Arg(1000)->Arg(10000)->Arg(100000);

// ============================================================================
// Average probe length report (custom metric, not a timing benchmark)
// ============================================================================
static void BM_RHMapV1Linear_ProbeLength(benchmark::State& state) {
    auto keys = generate_int_keys(state.range(0));
    RHMapV1Linear<int, int> map;
    for (int k : keys) map.insert(k, k);

    for (auto _ : state) {
        benchmark::DoNotOptimize(map.average_probe_length());
    }
    state.counters["avg_probe_len"] = map.average_probe_length();
    state.counters["max_probe_len"] = map.max_probe_length();
}
BENCHMARK(BM_RHMapV1Linear_ProbeLength)->Arg(1000)->Arg(10000)->Arg(100000);

static void BM_RHMapV1Linear_LookupMiss_Int(benchmark::State& state) {
    auto keys = generate_int_keys(state.range(0));
    auto miss_keys = generate_miss_keys(state.range(0));
    RHMapV1Linear<int, int> map;
    for (int k : keys) map.insert(k, k);

    std::size_t i = 0;
    for (auto _ : state) {
        benchmark::DoNotOptimize(map.find(miss_keys[i % miss_keys.size()]));
        ++i;
    }
}
BENCHMARK(BM_RHMapV1Linear_LookupMiss_Int)->Arg(1000)->Arg(10000)->Arg(100000);

static void BM_StdUnorderedMap_LookupMiss_Int(benchmark::State& state) {
    auto keys = generate_int_keys(state.range(0));
    auto miss_keys = generate_miss_keys(state.range(0));
    std::unordered_map<int, int> map;
    for (int k : keys) map[k] = k;

    std::size_t i = 0;
    for (auto _ : state) {
        benchmark::DoNotOptimize(map.find(miss_keys[i % miss_keys.size()]));
        ++i;
    }
}
BENCHMARK(BM_StdUnorderedMap_LookupMiss_Int)->Arg(1000)->Arg(10000)->Arg(100000);

static void BM_AbslFlatHashMap_LookupMiss_Int(benchmark::State& state) {
    auto keys = generate_int_keys(state.range(0));
    auto miss_keys = generate_miss_keys(state.range(0));
    absl::flat_hash_map<int, int> map;
    for (int k : keys) map[k] = k;

    std::size_t i = 0;
    for (auto _ : state) {
        benchmark::DoNotOptimize(map.find(miss_keys[i % miss_keys.size()]));
        ++i;
    }
}
BENCHMARK(BM_AbslFlatHashMap_LookupMiss_Int)->Arg(1000)->Arg(10000)->Arg(100000);

BENCHMARK_MAIN();