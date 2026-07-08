#include <gtest/gtest.h>
#include "v1_linear/rh_map_v1.hpp"
#include <string>

// ------------------------------------------------
// Basic insert and find
// ------------------------------------------------
TEST(RHMapV1LinearTest, InsertAndFind) {
    RHMapV1Linear<int, int> map;
    map.insert(1, 100);
    map.insert(2, 200);
    map.insert(3, 300);

    EXPECT_EQ(*map.find(1), 100);
    EXPECT_EQ(*map.find(2), 200);
    EXPECT_EQ(*map.find(3), 300);
    EXPECT_EQ(map.find(99), nullptr); // not found
    EXPECT_EQ(map.size(), 3);
}

// ------------------------------------------------
// Update existing key
// ------------------------------------------------
TEST(RHMapV1LinearTest, UpdateExistingKey) {
    RHMapV1Linear<int, int> map;
    map.insert(1, 100);
    map.insert(1, 999); // update
    EXPECT_EQ(*map.find(1), 999);
    EXPECT_EQ(map.size(), 1); // still 1 entry
}

// ------------------------------------------------
// Erase
// ------------------------------------------------
TEST(RHMapV1LinearTest, Erase) {
    RHMapV1Linear<int, int> map;
    map.insert(1, 100);
    map.insert(2, 200);

    EXPECT_TRUE(map.erase(1));
    EXPECT_EQ(map.find(1), nullptr);
    EXPECT_EQ(map.size(), 1);

    EXPECT_FALSE(map.erase(99)); // erase non-existent key
}

// ------------------------------------------------
// Erase then re-insert (tombstone handling)
// ------------------------------------------------
TEST(RHMapV1LinearTest, EraseAndReinsert) {
    RHMapV1Linear<int, int> map;
    map.insert(1, 100);
    map.erase(1);
    map.insert(1, 200); // re-insert same key
    EXPECT_EQ(*map.find(1), 200);
    EXPECT_EQ(map.size(), 1);
}

// ------------------------------------------------
// Resize/rehash
// ------------------------------------------------
TEST(RHMapV1LinearTest, ResizeCorrectness) {
    RHMapV1Linear<int, int> map(4); // start with tiny capacity to force resize
    for (int i = 0; i < 100; ++i) {
        map.insert(i, i * 10);
    }
    // Verify all entries are still findable after multiple resizes
    for (int i = 0; i < 100; ++i) {
        ASSERT_NE(map.find(i), nullptr) << "Key " << i << " not found after resize";
        EXPECT_EQ(*map.find(i), i * 10);
    }
    EXPECT_EQ(map.size(), 100);
}

// ------------------------------------------------
// String keys
// ------------------------------------------------
TEST(RHMapV1LinearTest, StringKeys) {
    RHMapV1Linear<std::string, int> map;
    map.insert("hello", 1);
    map.insert("world", 2);
    map.insert("foo",   3);

    EXPECT_EQ(*map.find("hello"), 1);
    EXPECT_EQ(*map.find("world"), 2);
    EXPECT_EQ(map.find("bar"), nullptr);
}

// ------------------------------------------------
// Operator[]
// ------------------------------------------------
TEST(RHMapV1LinearTest, SubscriptOperator) {
    RHMapV1Linear<std::string, int> map;
    map["hello"] = 42;
    map["world"] = 99;

    EXPECT_EQ(map["hello"], 42);
    EXPECT_EQ(map["world"], 99);
    EXPECT_EQ(map.size(), 2);
}

// ------------------------------------------------
// Collision handling (keys that hash to same slot)
// ------------------------------------------------
TEST(RHMapV1LinearTest, CollisionHandling) {
    // Use a tiny map to force lots of collisions
    RHMapV1Linear<int, int> map(4);
    for (int i = 0; i < 3; ++i) {
        map.insert(i * 4, i); // all hash to same home slot in capacity=4
    }
    for (int i = 0; i < 3; ++i) {
        ASSERT_NE(map.find(i * 4), nullptr);
        EXPECT_EQ(*map.find(i * 4), i);
    }
}