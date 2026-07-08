#include <benchmark/benchmark.h>
#include <absl/container/flat_hash_map.h>
#include <unordered_map>
#include <immintrin.h>

// Confirms SIMD intrinsics compile and basic logic works
static bool simd_sanity_check() {
    __m128i a = _mm_set1_epi8(0x42);
    __m128i b = _mm_set1_epi8(0x42);
    __m128i cmp = _mm_cmpeq_epi8(a, b);
    int mask = _mm_movemask_epi8(cmp);
    return mask == 0xFFFF; // all 16 bytes equal
}

static void BM_StdUnorderedMapInsert(benchmark::State& state) {
    for (auto _ : state) {
        std::unordered_map<int, int> m;
        for (int i = 0; i < 1000; ++i) m[i] = i;
    }
}
BENCHMARK(BM_StdUnorderedMapInsert);

static void BM_AbslFlatHashMapInsert(benchmark::State& state) {
    for (auto _ : state) {
        absl::flat_hash_map<int, int> m;
        for (int i = 0; i < 1000; ++i) m[i] = i;
    }
}
BENCHMARK(BM_AbslFlatHashMapInsert);

static void BM_SimdSanity(benchmark::State& state) {
    for (auto _ : state) {
        benchmark::DoNotOptimize(simd_sanity_check());
    }
}
BENCHMARK(BM_SimdSanity);