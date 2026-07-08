#include <benchmark/benchmark.h>
#include "v2_robinhood/rh_map_v2.hpp"
#include "v1_linear/rh_map_v1.hpp"
#include <unordered_map>
#include <absl/container/flat_hash_map.h>
#include <random>
#include <vector>

static std::vector<int> generate_int_keys(std::size_t n) {
    std::vector<int> keys(n);
    std::mt19937 rng(42);
    std::uniform_int_distribution<int> dist(0, 10'000'000);
    for (auto& k : keys) k = dist(rng);
    return keys;
}

static std::vector<int> generate_miss_keys(std::size_t n) {
    std::vector<int> keys(n);
    std::mt19937 rng(123);
    std::uniform_int_distribution<int> dist(-10'000'000, -1);
    for (auto& k : keys) k = dist(rng);
    return keys;
}

// ---- Insert ----------------------------------------------------------------
static void BM_RHMapV2_Insert_Int(benchmark::State& state) {
    auto keys = generate_int_keys(state.range(0));
    for (auto _ : state) {
        RHMapV2RobinHood<int, int> map;
        for (int k : keys) map.insert(k, k);
    }
}
BENCHMARK(BM_RHMapV2_Insert_Int)->Arg(1000)->Arg(10000)->Arg(100000);

static void BM_RHMapV1_Insert_Int(benchmark::State& state) {
    auto keys = generate_int_keys(state.range(0));
    for (auto _ : state) {
        RHMapV1Linear<int, int> map;
        for (int k : keys) map.insert(k, k);
    }
}
BENCHMARK(BM_RHMapV1_Insert_Int)->Arg(1000)->Arg(10000)->Arg(100000);

static void BM_Absl_Insert_Int(benchmark::State& state) {
    auto keys = generate_int_keys(state.range(0));
    for (auto _ : state) {
        absl::flat_hash_map<int, int> map;
        for (int k : keys) map[k] = k;
    }
}
BENCHMARK(BM_Absl_Insert_Int)->Arg(1000)->Arg(10000)->Arg(100000);

// ---- Lookup hit ------------------------------------------------------------
static void BM_RHMapV2_LookupHit_Int(benchmark::State& state) {
    auto keys = generate_int_keys(state.range(0));
    RHMapV2RobinHood<int, int> map;
    for (int k : keys) map.insert(k, k);
    std::size_t i = 0;
    for (auto _ : state) {
        benchmark::DoNotOptimize(map.find(keys[i % keys.size()]));
        ++i;
    }
}
BENCHMARK(BM_RHMapV2_LookupHit_Int)->Arg(1000)->Arg(10000)->Arg(100000);

static void BM_RHMapV1_LookupHit_Int(benchmark::State& state) {
    auto keys = generate_int_keys(state.range(0));
    RHMapV1Linear<int, int> map;
    for (int k : keys) map.insert(k, k);
    std::size_t i = 0;
    for (auto _ : state) {
        benchmark::DoNotOptimize(map.find(keys[i % keys.size()]));
        ++i;
    }
}
BENCHMARK(BM_RHMapV1_LookupHit_Int)->Arg(1000)->Arg(10000)->Arg(100000);

static void BM_Absl_LookupHit_Int(benchmark::State& state) {
    auto keys = generate_int_keys(state.range(0));
    absl::flat_hash_map<int, int> map;
    for (int k : keys) map[k] = k;
    std::size_t i = 0;
    for (auto _ : state) {
        benchmark::DoNotOptimize(map.find(keys[i % keys.size()]));
        ++i;
    }
}
BENCHMARK(BM_Absl_LookupHit_Int)->Arg(1000)->Arg(10000)->Arg(100000);

// ---- Lookup miss -----------------------------------------------------------
static void BM_RHMapV2_LookupMiss_Int(benchmark::State& state) {
    auto keys      = generate_int_keys(state.range(0));
    auto miss_keys = generate_miss_keys(state.range(0));
    RHMapV2RobinHood<int, int> map;
    for (int k : keys) map.insert(k, k);
    std::size_t i = 0;
    for (auto _ : state) {
        benchmark::DoNotOptimize(map.find(miss_keys[i % miss_keys.size()]));
        ++i;
    }
}
BENCHMARK(BM_RHMapV2_LookupMiss_Int)->Arg(1000)->Arg(10000)->Arg(100000);

static void BM_RHMapV1_LookupMiss_Int(benchmark::State& state) {
    auto keys      = generate_int_keys(state.range(0));
    auto miss_keys = generate_miss_keys(state.range(0));
    RHMapV1Linear<int, int> map;
    for (int k : keys) map.insert(k, k);
    std::size_t i = 0;
    for (auto _ : state) {
        benchmark::DoNotOptimize(map.find(miss_keys[i % miss_keys.size()]));
        ++i;
    }
}
BENCHMARK(BM_RHMapV1_LookupMiss_Int)->Arg(1000)->Arg(10000)->Arg(100000);

static void BM_Absl_LookupMiss_Int(benchmark::State& state) {
    auto keys      = generate_int_keys(state.range(0));
    auto miss_keys = generate_miss_keys(state.range(0));
    absl::flat_hash_map<int, int> map;
    for (int k : keys) map[k] = k;
    std::size_t i = 0;
    for (auto _ : state) {
        benchmark::DoNotOptimize(map.find(miss_keys[i % miss_keys.size()]));
        ++i;
    }
}
BENCHMARK(BM_Absl_LookupMiss_Int)->Arg(1000)->Arg(10000)->Arg(100000);

// ---- Probe length ----------------------------------------------------------
static void BM_RHMapV2_ProbeLength(benchmark::State& state) {
    auto keys = generate_int_keys(state.range(0));
    RHMapV2RobinHood<int, int> map;
    for (int k : keys) map.insert(k, k);
    for (auto _ : state) {
        benchmark::DoNotOptimize(map.average_probe_length());
    }
    state.counters["avg_probe_len"] = map.average_probe_length();
    state.counters["max_probe_len"] = (double)map.max_probe_length();
}
BENCHMARK(BM_RHMapV2_ProbeLength)->Arg(1000)->Arg(10000)->Arg(100000);

static void BM_RHMapV1_ProbeLength(benchmark::State& state) {
    auto keys = generate_int_keys(state.range(0));
    RHMapV1Linear<int, int> map;
    for (int k : keys) map.insert(k, k);
    for (auto _ : state) {
        benchmark::DoNotOptimize(map.average_probe_length());
    }
    state.counters["avg_probe_len"] = map.average_probe_length();
    state.counters["max_probe_len"] = (double)map.max_probe_length();
}
BENCHMARK(BM_RHMapV1_ProbeLength)->Arg(1000)->Arg(10000)->Arg(100000);

BENCHMARK_MAIN();