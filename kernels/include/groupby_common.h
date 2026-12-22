#pragma once

#include <cstdint>
#include <limits>

#ifdef __CUDACC__
#define HD __host__ __device__
#else
#define HD
#endif

namespace groupby {

constexpr int64_t EMPTY_KEY = std::numeric_limits<int64_t>::min();
constexpr int64_t MIN_SENTINEL = std::numeric_limits<int64_t>::max();
constexpr int64_t MAX_SENTINEL = std::numeric_limits<int64_t>::min();

struct GroupBySlot {
    int64_t key;
    int64_t sum;
    int64_t min_val;
    int64_t max_val;
    uint64_t count;
};

struct LaunchParams {
    int block_size;
    int grid_size;
    uint32_t table_capacity;
    uint32_t shared_capacity;
    uint32_t num_partitions;
    uint64_t hash_seed;
};

// SplitMix64 avalanche mixer resistant to power-of-two stride collision attacks.
HD inline uint64_t splitmix64_hash(uint64_t x, uint64_t seed = 0x9e3779b97f4a7c15ULL) {
    x += seed;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

// Murmur3 64-bit finalizer for double-hashing probe sequences.
HD inline uint64_t murmur3_fmix64(uint64_t k) {
    k ^= k >> 33;
    k *= 0xff51afd7ed558ccdULL;
    k ^= k >> 33;
    k *= 0xc4ceb9fe1a85ec53ULL;
    k ^= k >> 33;
    return k;
}

// Fast Fibonacci multiplicative hashing (susceptible to crafted adversarial multiples).
HD inline uint64_t fibonacci_hash(uint64_t x, uint32_t shift = 32) {
    return (x * 11400714819323198485ULL) >> shift;
}

#ifdef __CUDACC__
__device__ inline unsigned long long atomicAddU64(unsigned long long* addr, unsigned long long val) {
    return atomicAdd(addr, val);
}

__device__ inline long long atomicAddI64(long long* addr, long long val) {
    return static_cast<long long>(
        atomicAdd(reinterpret_cast<unsigned long long*>(addr), static_cast<unsigned long long>(val))
    );
}

__device__ inline void atomicMinI64(int64_t* addr, int64_t val) {
    unsigned long long* uaddr = reinterpret_cast<unsigned long long*>(addr);
    unsigned long long old = *uaddr;
    unsigned long long assumed;
    do {
        assumed = old;
        if (static_cast<int64_t>(assumed) <= val) {
            break;
        }
        old = atomicCAS(uaddr, assumed, static_cast<unsigned long long>(val));
    } while (assumed != old);
}

__device__ inline void atomicMaxI64(int64_t* addr, int64_t val) {
    unsigned long long* uaddr = reinterpret_cast<unsigned long long*>(addr);
    unsigned long long old = *uaddr;
    unsigned long long assumed;
    do {
        assumed = old;
        if (static_cast<int64_t>(assumed) >= val) {
            break;
        }
        old = atomicCAS(uaddr, assumed, static_cast<unsigned long long>(val));
    } while (assumed != old);
}

__device__ inline void global_table_insert(
    GroupBySlot* __restrict__ table,
    uint32_t capacity_mask,
    uint64_t hash_seed,
    int64_t key,
    int64_t sum_delta,
    int64_t min_delta,
    int64_t max_delta,
    uint64_t cnt_delta) {
    uint32_t slot = static_cast<uint32_t>(splitmix64_hash(static_cast<uint64_t>(key), hash_seed)) & capacity_mask;
    while (true) {
        long long prev = atomicCAS(
            reinterpret_cast<unsigned long long*>(&table[slot].key),
            static_cast<unsigned long long>(EMPTY_KEY),
            static_cast<unsigned long long>(key));
        if (prev == EMPTY_KEY || prev == key) {
            atomicAddI64(reinterpret_cast<long long*>(&table[slot].sum), sum_delta);
            atomicAddU64(reinterpret_cast<unsigned long long*>(&table[slot].count), cnt_delta);
            atomicMinI64(&table[slot].min_val, min_delta);
            atomicMaxI64(&table[slot].max_val, max_delta);
            break;
        }
        slot = (slot + 1U) & capacity_mask;
    }
}
#endif

}  // namespace groupby
