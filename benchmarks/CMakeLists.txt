add_executable(bench_sanity sanity_bench.cpp)
target_link_libraries(bench_sanity PRIVATE benchmark::benchmark benchmark::benchmark_main absl::flat_hash_map)

add_executable(bench_rh_map_v1 v1_linear/bench_rh_map_v1.cpp)
target_link_libraries(bench_rh_map_v1 PRIVATE benchmark::benchmark benchmark::benchmark_main absl::flat_hash_map)

add_executable(dump_probe_distribution_v1 v1_linear/dump_probe_distribution_v1.cpp)

add_executable(bench_rh_map_v2 v2_robinhood/bench_rh_map_v2.cpp)
target_link_libraries(bench_rh_map_v2 PRIVATE benchmark::benchmark benchmark::benchmark_main absl::flat_hash_map)

add_executable(dump_probe_distribution_v2 v2_robinhood/dump_probe_distribution_v2.cpp)

add_executable(bench_rh_map_v3 v3_simd/bench_rh_map_v3.cpp)
target_link_libraries(bench_rh_map_v3 PRIVATE benchmark::benchmark benchmark::benchmark_main absl::flat_hash_map)

add_executable(dump_probe_distribution_v3 v3_simd/dump_probe_distribution_v3.cpp)

add_executable(bench_rh_map_v4 v4_rh_simd/bench_rh_map_v4.cpp)
target_link_libraries(bench_rh_map_v4 PRIVATE benchmark::benchmark benchmark::benchmark_main absl::flat_hash_map)

add_executable(dump_probe_distribution_v4 v4_rh_simd/dump_probe_distribution_v4.cpp)

add_executable(perf_driver perf_driver.cpp)
target_link_libraries(perf_driver PRIVATE absl::flat_hash_map)