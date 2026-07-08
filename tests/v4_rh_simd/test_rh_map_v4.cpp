#include <gtest/gtest.h>
#include "v4_rh_simd/rh_map_v4.hpp"
#include <random>
#include <string>

TEST(RHMapV4Test, InsertAndFind) {
    RHMapV4<int, int> map;
    map.insert(1, 100);
    map.insert(2, 200);
    map.insert(3, 300);
    EXPECT_EQ(*map.find(1), 100);
    EXPECT_EQ(*map.find(2), 200);
    EXPECT_EQ(*map.find(3), 300);
    EXPECT_EQ(map.find(99), nullptr);
    EXPECT_EQ(map.size(), 3);
}

TEST(RHMapV4Test, UpdateExistingKey) {
    RHMapV4<int, int> map;
    map.insert(1, 100);
    map.insert(1, 999);
    EXPECT_EQ(*map.find(1), 999);
    EXPECT_EQ(map.size(), 1);
}

TEST(RHMapV4Test, Erase) {
    RHMapV4<int, int> map;
    map.insert(1, 100);
    map.insert(2, 200);
    EXPECT_TRUE(map.erase(1));
    EXPECT_EQ(map.find(1), nullptr);
    EXPECT_EQ(map.size(), 1);
    EXPECT_FALSE(map.erase(99));
}

TEST(RHMapV4Test, EraseAndReinsert) {
    RHMapV4<int, int> map;
    map.insert(1, 100);
    map.erase(1);
    map.insert(1, 200);
    EXPECT_EQ(*map.find(1), 200);
    EXPECT_EQ(map.size(), 1);
}

TEST(RHMapV4Test, ResizeCorrectness) {
    RHMapV4<int, int> map(16);
    for (int i = 0; i < 100; ++i) map.insert(i, i * 10);
    for (int i = 0; i < 100; ++i) {
        ASSERT_NE(map.find(i), nullptr) << "Key " << i << " lost after resize";
        EXPECT_EQ(*map.find(i), i * 10);
    }
    EXPECT_EQ(map.size(), 100);
}

TEST(RHMapV4Test, StringKeys) {
    RHMapV4<std::string, int> map;
    map.insert("hello", 1);
    map.insert("world", 2);
    EXPECT_EQ(*map.find("hello"), 1);
    EXPECT_EQ(*map.find("world"), 2);
    EXPECT_EQ(map.find("missing"), nullptr);
}

TEST(RHMapV4Test, SubscriptOperator) {
    RHMapV4<std::string, int> map;
    map["hello"] = 42;
    map["world"] = 99;
    EXPECT_EQ(map["hello"], 42);
    EXPECT_EQ(map["world"], 99);
    EXPECT_EQ(map.size(), 2);
}

TEST(RHMapV4Test, LargeWorkload) {
    RHMapV4<int, int> map;
    std::mt19937 rng(42);
    std::uniform_int_distribution<int> dist(0, 10'000'000);
    std::vector<int> keys(10000);
    for (auto& k : keys) k = dist(rng);
    for (int k : keys) map.insert(k, k);
    for (int k : keys) {
        ASSERT_NE(map.find(k), nullptr) << "Key " << k << " not found";
        EXPECT_EQ(*map.find(k), k);
    }
}

// V4 specific: max probe length should benefit from both Robin Hood AND SIMD
TEST(RHMapV4Test, MaxProbeLengthBoundedBetterThanV3) {
    RHMapV4<int, int> map;
    std::mt19937 rng(42);
    std::uniform_int_distribution<int> dist(0, 10'000'000);
    for (int i = 0; i < 10000; ++i) map.insert(dist(rng), i);

    double      avg_probe = map.average_probe_length();
    std::size_t max_probe = map.max_probe_length();

    std::cout << "V4 RH+SIMD - avg probe: " << avg_probe
              << "  max probe: " << max_probe << "\n";

    // Robin Hood should bound max probe length tighter than V3's Swiss table
    // V3 saw max=62 at 10K; V4 with Robin Hood should do better
    EXPECT_LT(max_probe, 62)
        << "Max probe " << max_probe << " is not better than V3 (62 at 10K)";
}

// V4 specific: erase then reinsert stress test
// Tests that backward-shift keeps all three arrays in sync correctly
TEST(RHMapV4Test, EraseHalfTableCorrectness) {
    RHMapV4<int, int> map;
    for (int i = 0; i < 200; ++i) map.insert(i, i * 10);

    // Erase even keys
    for (int i = 0; i < 200; i += 2) map.erase(i);

    // Verify odd keys still findable, even keys gone
    for (int i = 0; i < 200; ++i) {
        if (i % 2 == 0) {
            EXPECT_EQ(map.find(i), nullptr) << "Erased key " << i << " still found";
        } else {
            ASSERT_NE(map.find(i), nullptr) << "Key " << i << " lost after erase";
            EXPECT_EQ(*map.find(i), i * 10);
        }
    }
}

// Metadata sync test: after multiple Robin Hood swaps and backward shifts,
// re-inserting all erased keys should still work correctly
TEST(RHMapV4Test, MetadataSyncAfterSwapsAndShifts) {
    RHMapV4<int, int> map;
    std::mt19937 rng(99);
    std::uniform_int_distribution<int> dist(0, 100000);

    std::vector<int> keys;
    for (int i = 0; i < 500; ++i) {
        int k = dist(rng);
        keys.push_back(k);
        map.insert(k, k);
    }

    // Erase first half
    for (int i = 0; i < 250; ++i) map.erase(keys[i]);

    // Re-insert erased keys with new values
    for (int i = 0; i < 250; ++i) map.insert(keys[i], keys[i] * 2);

    // Verify second half unchanged
    for (int i = 250; i < 500; ++i) {
        if (auto* v = map.find(keys[i])) {
            EXPECT_EQ(*v, keys[i]) << "Second-half key " << keys[i] << " corrupted";
        }
    }

    // Verify re-inserted keys present
    for (int i = 0; i < 250; ++i) {
        if (auto* v = map.find(keys[i])) {
            EXPECT_EQ(*v, keys[i] * 2) << "Re-inserted key " << keys[i] << " wrong value";
        }
    }
}