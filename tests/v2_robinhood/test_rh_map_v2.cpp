#include <gtest/gtest.h>
#include "v2_robinhood/rh_map_v2.hpp"
#include <string>
#include <random>

TEST(RHMapV2Test, InsertAndFind) {
    RHMapV2RobinHood<int, int> map;
    map.insert(1, 100);
    map.insert(2, 200);
    map.insert(3, 300);
    EXPECT_EQ(*map.find(1), 100);
    EXPECT_EQ(*map.find(2), 200);
    EXPECT_EQ(*map.find(3), 300);
    EXPECT_EQ(map.find(99), nullptr);
    EXPECT_EQ(map.size(), 3);
}

TEST(RHMapV2Test, UpdateExistingKey) {
    RHMapV2RobinHood<int, int> map;
    map.insert(1, 100);
    map.insert(1, 999);
    EXPECT_EQ(*map.find(1), 999);
    EXPECT_EQ(map.size(), 1);
}

TEST(RHMapV2Test, Erase) {
    RHMapV2RobinHood<int, int> map;
    map.insert(1, 100);
    map.insert(2, 200);
    EXPECT_TRUE(map.erase(1));
    EXPECT_EQ(map.find(1), nullptr);
    EXPECT_EQ(map.size(), 1);
    EXPECT_FALSE(map.erase(99));
}

TEST(RHMapV2Test, EraseAndReinsert) {
    RHMapV2RobinHood<int, int> map;
    map.insert(1, 100);
    map.erase(1);
    map.insert(1, 200);
    EXPECT_EQ(*map.find(1), 200);
    EXPECT_EQ(map.size(), 1);
}

TEST(RHMapV2Test, ResizeCorrectness) {
    RHMapV2RobinHood<int, int> map(4);
    for (int i = 0; i < 100; ++i) map.insert(i, i * 10);
    for (int i = 0; i < 100; ++i) {
        ASSERT_NE(map.find(i), nullptr) << "Key " << i << " not found after resize";
        EXPECT_EQ(*map.find(i), i * 10);
    }
    EXPECT_EQ(map.size(), 100);
}

TEST(RHMapV2Test, StringKeys) {
    RHMapV2RobinHood<std::string, int> map;
    map.insert("hello", 1);
    map.insert("world", 2);
    EXPECT_EQ(*map.find("hello"), 1);
    EXPECT_EQ(*map.find("world"), 2);
    EXPECT_EQ(map.find("bar"), nullptr);
}

TEST(RHMapV2Test, SubscriptOperator) {
    RHMapV2RobinHood<std::string, int> map;
    map["hello"] = 42;
    map["world"] = 99;
    EXPECT_EQ(map["hello"], 42);
    EXPECT_EQ(map["world"], 99);
    EXPECT_EQ(map.size(), 2);
}

TEST(RHMapV2Test, CollisionHandling) {
    RHMapV2RobinHood<int, int> map(4);
    for (int i = 0; i < 3; ++i) map.insert(i * 4, i);
    for (int i = 0; i < 3; ++i) {
        ASSERT_NE(map.find(i * 4), nullptr);
        EXPECT_EQ(*map.find(i * 4), i);
    }
}

// Robin Hood specific: max probe length should be lower than Phase 1's
// plain linear probing under the same workload
TEST(RHMapV2Test, MaxProbeLengthBounded) {
    RHMapV2RobinHood<int, int> map;
    std::mt19937 rng(42);
    std::uniform_int_distribution<int> dist(0, 10'000'000);
    for (int i = 0; i < 10000; ++i) map.insert(dist(rng), i);

    std::size_t max_probe = map.max_probe_length();
    double avg_probe      = map.average_probe_length();

    std::cout << "V2 Robin Hood - avg probe: " << avg_probe
              << "  max probe: " << max_probe << "\n";

    // Robin Hood should keep max probe length well below
    // Phase 1's observed max of 41 at 10000 elements
    EXPECT_LT(max_probe, 41)
        << "Max probe length " << max_probe
        << " is not better than Phase 1's plain linear probing";
}

// Erase correctness: after erasing half the table, remaining keys
// should all still be findable (tests backward-shift correctness)
TEST(RHMapV2Test, EraseHalfTableCorrectness) {
    RHMapV2RobinHood<int, int> map;
    for (int i = 0; i < 200; ++i) map.insert(i, i * 10);
    for (int i = 0; i < 200; i += 2) map.erase(i); // erase even keys

    for (int i = 0; i < 200; ++i) {
        if (i % 2 == 0) {
            EXPECT_EQ(map.find(i), nullptr) << "Erased key " << i << " still found";
        } else {
            ASSERT_NE(map.find(i), nullptr) << "Key " << i << " lost after erase";
            EXPECT_EQ(*map.find(i), i * 10);
        }
    }
}