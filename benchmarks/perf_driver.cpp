#include "v1_linear/rh_map_v1.hpp"
#include "v2_robinhood/rh_map_v2.hpp"
#include "v3_simd/rh_map_v3.hpp"
#include "v4_rh_simd/rh_map_v4.hpp"
#include <absl/container/flat_hash_map.h>
#include <unordered_map>
#include <random>
#include <vector>
#include <iostream>
#include <string>

// Fixed workload: 100K inserts then 100K lookups (50% hit, 50% miss)
// Designed to run under Valgrind cachegrind — no timing, just work.
static std::vector<int> make_keys(std::size_t n, int seed) {
    std::vector<int> keys(n);
    std::mt19937 rng(seed);
    std::uniform_int_distribution<int> dist(0, 10'000'000);
    for (auto& k : keys) k = dist(rng);
    return keys;
}

template <typename Map>
void run_workload(const std::string& name,
                  const std::vector<int>& insert_keys,
                  const std::vector<int>& lookup_keys) {
    Map map;
    // Insert phase
    for (int k : insert_keys) map.insert(k, k);

    // Lookup phase: mix of hits and misses
    volatile int sink = 0; // prevent optimizer from eliding lookups
    for (int k : lookup_keys) {
        auto* v = map.find(k);
        if (v) sink += *v;
    }
    std::cout << name << " done (sink=" << sink << ")\n";
}

// absl specialization (uses operator[] not insert)
void run_absl(const std::vector<int>& insert_keys,
              const std::vector<int>& lookup_keys) {
    absl::flat_hash_map<int, int> map;
    for (int k : insert_keys) map[k] = k;
    volatile int sink = 0;
    for (int k : lookup_keys) {
        auto it = map.find(k);
        if (it != map.end()) sink += it->second;
    }
    std::cout << "absl done (sink=" << sink << ")\n";
}

void run_std(const std::vector<int>& insert_keys,
             const std::vector<int>& lookup_keys) {
    std::unordered_map<int, int> map;
    for (int k : insert_keys) map[k] = k;
    volatile int sink = 0;
    for (int k : lookup_keys) {
        auto it = map.find(k);
        if (it != map.end()) sink += it->second;
    }
    std::cout << "std done (sink=" << sink << ")\n";
}

int main(int argc, char** argv) {
    std::string target = (argc > 1) ? argv[1] : "v4";

    constexpr std::size_t N = 100'000;
    auto insert_keys = make_keys(N, 42);
    auto lookup_keys = make_keys(N, 99); // mix of hits and misses

    if      (target == "v1")   run_workload<RHMapV1Linear<int,int>>("V1", insert_keys, lookup_keys);
    else if (target == "v2")   run_workload<RHMapV2RobinHood<int,int>>("V2", insert_keys, lookup_keys);
    else if (target == "v3")   run_workload<RHMapV3SIMD<int,int>>("V3", insert_keys, lookup_keys);
    else if (target == "v4")   run_workload<RHMapV4<int,int>>("V4", insert_keys, lookup_keys);
    else if (target == "absl") run_absl(insert_keys, lookup_keys);
    else if (target == "std")  run_std(insert_keys, lookup_keys);
    else {
        std::cerr << "Unknown target: " << target << "\n";
        return 1;
    }
    return 0;
}