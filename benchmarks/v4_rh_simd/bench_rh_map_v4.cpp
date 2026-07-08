#include <benchmark/benchmark.h>
#include "v4_rh_simd/rh_map_v4.hpp"
#include "v3_simd/rh_map_v3.hpp"
#include "v2_robinhood/rh_map_v2.hpp"
#include "v1_linear/rh_map_v1.hpp"
#include <absl/container/flat_hash_map.h>
#include <unordered_map>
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
static void BM_V4_Insert(benchmark::State& state) {
    auto keys = generate_int_keys(state.range(0));
    for (auto _ : state) {
        RHMapV4<int, int> map;
        for (int k : keys) map.insert(k, k);
    }
}
BENCHMARK(BM_V4_Insert)->Arg(1000)->Arg(10000)->Arg(100000);

static void BM_V3_Insert(benchmark::State& state) {
    auto keys = generate_int_keys(state.range(0));
    for (auto _ : state) {
        RHMapV3SIMD<int, int> map;
        for (int k : keys) map.insert(k, k);
    }
}
BENCHMARK(BM_V3_Insert)->Arg(1000)->Arg(10000)->Arg(100000);

static void BM_Absl_Insert(benchmark::State& state) {
    auto keys = generate_int_keys(state.range(0));
    for (auto _ : state) {
        absl::flat_hash_map<int, int> map;
        for (int k : keys) map[k] = k;
    }
}
BENCHMARK(BM_Absl_Insert)->Arg(1000)->Arg(10000)->Arg(100000);

// ---- Lookup hit ------------------------------------------------------------
static void BM_V4_LookupHit(benchmark::State& state) {
    auto keys = generate_int_keys(state.range(0));
    RHMapV4<int, int> map;
    for (int k : keys) map.insert(k, k);
    std::size_t i = 0;
    for (auto _ : state) {
        benchmark::DoNotOptimize(map.find(keys[i % keys.size()]));
        ++i;
    }
}
BENCHMARK(BM_V4_LookupHit)->Arg(1000)->Arg(10000)->Arg(100000);

static void BM_V3_LookupHit(benchmark::State& state) {
    auto keys = generate_int_keys(state.range(0));
    RHMapV3SIMD<int, int> map;
    for (int k : keys) map.insert(k, k);
    std::size_t i = 0;
    for (auto _ : state) {
        benchmark::DoNotOptimize(map.find(keys[i % keys.size()]));
        ++i;
    }
}
BENCHMARK(BM_V3_LookupHit)->Arg(1000)->Arg(10000)->Arg(100000);

static void BM_V2_LookupHit(benchmark::State& state) {
    auto keys = generate_int_keys(state.range(0));
    RHMapV2RobinHood<int, int> map;
    for (int k : keys) map.insert(k, k);
    std::size_t i = 0;
    for (auto _ : state) {
        benchmark::DoNotOptimize(map.find(keys[i % keys.size()]));
        ++i;
    }
}
BENCHMARK(BM_V2_LookupHit)->Arg(1000)->Arg(10000)->Arg(100000);

static void BM_Absl_LookupHit(benchmark::State& state) {
    auto keys = generate_int_keys(state.range(0));
    absl::flat_hash_map<int, int> map;
    for (int k : keys) map[k] = k;
    std::size_t i = 0;
    for (auto _ : state) {
        benchmark::DoNotOptimize(map.find(keys[i % keys.size()]));
        ++i;
    }
}
BENCHMARK(BM_Absl_LookupHit)->Arg(1000)->Arg(10000)->Arg(100000);

// ---- Lookup miss -----------------------------------------------------------
static void BM_V4_LookupMiss(benchmark::State& state) {
    auto keys      = generate_int_keys(state.range(0));
    auto miss_keys = generate_miss_keys(state.range(0));
    RHMapV4<int, int> map;
    for (int k : keys) map.insert(k, k);
    std::size_t i = 0;
    for (auto _ : state) {
        benchmark::DoNotOptimize(map.find(miss_keys[i % miss_keys.size()]));
        ++i;
    }
}
BENCHMARK(BM_V4_LookupMiss)->Arg(1000)->Arg(10000)->Arg(100000);

static void BM_V3_LookupMiss(benchmark::State& state) {
    auto keys      = generate_int_keys(state.range(0));
    auto miss_keys = generate_miss_keys(state.range(0));
    RHMapV3SIMD<int, int> map;
    for (int k : keys) map.insert(k, k);
    std::size_t i = 0;
    for (auto _ : state) {
        benchmark::DoNotOptimize(map.find(miss_keys[i % miss_keys.size()]));
        ++i;
    }
}
BENCHMARK(BM_V3_LookupMiss)->Arg(1000)->Arg(10000)->Arg(100000);

static void BM_V2_LookupMiss(benchmark::State& state) {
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
BENCHMARK(BM_V2_LookupMiss)->Arg(1000)->Arg(10000)->Arg(100000);

static void BM_Absl_LookupMiss(benchmark::State& state) {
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
BENCHMARK(BM_Absl_LookupMiss)->Arg(1000)->Arg(10000)->Arg(100000);

// ---- Probe length (the key metric showing RH+SIMD working together) --------
static void BM_V4_ProbeLength(benchmark::State& state) {
    auto keys = generate_int_keys(state.range(0));
    RHMapV4<int, int> map;
    for (int k : keys) map.insert(k, k);
    for (auto _ : state) {
        benchmark::DoNotOptimize(map.average_probe_length());
    }
    state.counters["avg_probe_len"] = map.average_probe_length();
    state.counters["max_probe_len"] = (double)map.max_probe_length();
}
BENCHMARK(BM_V4_ProbeLength)->Arg(1000)->Arg(10000)->Arg(100000);

static void BM_V3_ProbeLength(benchmark::State& state) {
    auto keys = generate_int_keys(state.range(0));
    RHMapV3SIMD<int, int> map;
    for (int k : keys) map.insert(k, k);
    for (auto _ : state) {
        benchmark::DoNotOptimize(map.average_probe_length());
    }
    state.counters["avg_probe_len"] = map.average_probe_length();
    state.counters["max_probe_len"] = (double)map.max_probe_length();
}
BENCHMARK(BM_V3_ProbeLength)->Arg(1000)->Arg(10000)->Arg(100000);

static void BM_V2_ProbeLength(benchmark::State& state) {
    auto keys = generate_int_keys(state.range(0));
    RHMapV2RobinHood<int, int> map;
    for (int k : keys) map.insert(k, k);
    for (auto _ : state) {
        benchmark::DoNotOptimize(map.average_probe_length());
    }
    state.counters["avg_probe_len"] = map.average_probe_length();
    state.counters["max_probe_len"] = (double)map.max_probe_length();
}
BENCHMARK(BM_V2_ProbeLength)->Arg(1000)->Arg(10000)->Arg(100000);

BENCHMARK_MAIN();