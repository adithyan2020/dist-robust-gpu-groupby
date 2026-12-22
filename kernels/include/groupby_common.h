#pragma once

#include <cstdint>

#ifdef __CUDACC__
#define HD __host__ __device__
#else
#define HD
#endif

namespace groupby {

constexpr int64_t EMPTY_KEY = INT64_MIN;

struct GroupBySlot {
    int64_t key;
    int64_t sum;
    uint64_t count;
};

struct LaunchParams {
    int block_size;
    int grid_size;
    uint32_t table_capacity;
    uint32_t shared_capacity;
    uint32_t hash_seed;
};

// SplitMix64 finalizer resistant to power-of-two stride collision attacks.
HD inline uint64_t splitmix64_hash(uint64_t x, uint64_t seed = 0x9e3779b97f4a7c15ULL) {
    x += seed;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

// Fast Fibonacci multiplicative hashing (vulnerable to tailored adversarial multiples).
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
#endif

}  // namespace groupby
