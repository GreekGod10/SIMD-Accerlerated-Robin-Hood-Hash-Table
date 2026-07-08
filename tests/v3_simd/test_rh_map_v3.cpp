#include <gtest/gtest.h>
#include "v3_simd/rh_map_v3.hpp"
#include <random>
#include <string>

TEST(RHMapV3Test, InsertAndFind) {
    RHMapV3SIMD<int, int> map;
    map.insert(1, 100);
    map.insert(2, 200);
    map.insert(3, 300);
    EXPECT_EQ(*map.find(1), 100);
    EXPECT_EQ(*map.find(2), 200);
    EXPECT_EQ(*map.find(3), 300);
    EXPECT_EQ(map.find(99), nullptr);
    EXPECT_EQ(map.size(), 3);
}

TEST(RHMapV3Test, UpdateExistingKey) {
    RHMapV3SIMD<int, int> map;
    map.insert(1, 100);
    map.insert(1, 999);
    EXPECT_EQ(*map.find(1), 999);
    EXPECT_EQ(map.size(), 1);
}

TEST(RHMapV3Test, Erase) {
    RHMapV3SIMD<int, int> map;
    map.insert(1, 100);
    map.insert(2, 200);
    EXPECT_TRUE(map.erase(1));
    EXPECT_EQ(map.find(1), nullptr);
    EXPECT_EQ(map.size(), 1);
    EXPECT_FALSE(map.erase(99));
}

TEST(RHMapV3Test, EraseAndReinsert) {
    RHMapV3SIMD<int, int> map;
    map.insert(1, 100);
    map.erase(1);
    map.insert(1, 200);
    EXPECT_EQ(*map.find(1), 200);
    EXPECT_EQ(map.size(), 1);
}

TEST(RHMapV3Test, ResizeCorrectness) {
    RHMapV3SIMD<int, int> map(16);
    for (int i = 0; i < 100; ++i) map.insert(i, i * 10);
    for (int i = 0; i < 100; ++i) {
        ASSERT_NE(map.find(i), nullptr) << "Key " << i << " not found after resize";
        EXPECT_EQ(*map.find(i), i * 10);
    }
    EXPECT_EQ(map.size(), 100);
}

TEST(RHMapV3Test, StringKeys) {
    RHMapV3SIMD<std::string, int> map;
    map.insert("hello", 1);
    map.insert("world", 2);
    EXPECT_EQ(*map.find("hello"), 1);
    EXPECT_EQ(*map.find("world"), 2);
    EXPECT_EQ(map.find("bar"), nullptr);
}

TEST(RHMapV3Test, SubscriptOperator) {
    RHMapV3SIMD<std::string, int> map;
    map["hello"] = 42;
    map["world"] = 99;
    EXPECT_EQ(map["hello"], 42);
    EXPECT_EQ(map["world"], 99);
    EXPECT_EQ(map.size(), 2);
}

TEST(RHMapV3Test, LargeWorkload) {
    RHMapV3SIMD<int, int> map;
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

TEST(RHMapV3Test, EraseHalfTableCorrectness) {
    RHMapV3SIMD<int, int> map;
    for (int i = 0; i < 200; ++i) map.insert(i, i * 10);
    for (int i = 0; i < 200; i += 2) map.erase(i);
    for (int i = 0; i < 200; ++i) {
        if (i % 2 == 0) {
            EXPECT_EQ(map.find(i), nullptr) << "Erased key " << i << " still found";
        } else {
            ASSERT_NE(map.find(i), nullptr) << "Key " << i << " lost after erase";
            EXPECT_EQ(*map.find(i), i * 10);
        }
    }
}