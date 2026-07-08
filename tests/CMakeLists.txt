add_executable(unit_tests
    sanity_test.cpp
    v1_linear/test_rh_map_v1.cpp
    v2_robinhood/test_rh_map_v2.cpp
    v3_simd/test_rh_map_v3.cpp
    v4_rh_simd/test_rh_map_v4.cpp
)
target_link_libraries(unit_tests PRIVATE GTest::gtest_main GTest::gtest)
add_test(NAME unit_tests COMMAND unit_tests)