#include "groupby_common.h"
#include <cuda_runtime.h>

namespace groupby {

// Evolved two-tier hybrid Group-By kernel:
// Tier 1: Register-resident heavy-hitter accumulator for top-K frequent keys.
// Tier 2: Global open-addressing hash table for long-tail cold keys.
constexpr int NUM_HOT_SLOTS = 4;

__global__ void heavy_hitter_hybrid_groupby_kernel(
    const int64_t* __restrict__ keys,
    const int64_t* __restrict__ values,
    int64_t num_rows,
    const int64_t* __restrict__ predicted_hot_keys,
    GroupBySlot* __restrict__ global_table,
    uint32_t global_mask,
    uint64_t hash_seed) {
    int64_t hot_k[NUM_HOT_SLOTS];
    int64_t hot_sum[NUM_HOT_SLOTS];
    uint64_t hot_cnt[NUM_HOT_SLOTS];

    #pragma unroll
    for (int h = 0; h < NUM_HOT_SLOTS; ++h) {
        hot_k[h] = predicted_hot_keys[h];
        hot_sum[h] = 0;
        hot_cnt[h] = 0;
    }

    int64_t tid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;

    for (int64_t i = tid; i < num_rows; i += stride) {
        int64_t k = keys[i];
        int64_t v = values[i];

        bool hit_hot = false;
        #pragma unroll
        for (int h = 0; h < NUM_HOT_SLOTS; ++h) {
            if (k == hot_k[h]) {
                hot_sum[h] += v;
                hot_cnt[h] += 1ULL;
                hit_hot = true;
                break;
            }
        }
        if (hit_hot) {
            continue;
        }

        uint32_t slot = static_cast<uint32_t>(splitmix64_hash(static_cast<uint64_t>(k), hash_seed)) & global_mask;
        while (true) {
            long long prev = atomicCAS(
                reinterpret_cast<unsigned long long*>(&global_table[slot].key),
                static_cast<unsigned long long>(EMPTY_KEY),
                static_cast<unsigned long long>(k));
            if (prev == EMPTY_KEY || prev == k) {
                atomicAddI64(reinterpret_cast<long long*>(&global_table[slot].sum), v);
                atomicAddU64(reinterpret_cast<unsigned long long*>(&global_table[slot].count), 1ULL);
                break;
            }
            slot = (slot + 1U) & global_mask;
        }
    }

    // Warp-reduce register accumulators before emitting a single atomic per warp per hot key.
    int lane = threadIdx.x & 31;
    #pragma unroll
    for (int h = 0; h < NUM_HOT_SLOTS; ++h) {
        int64_t s = hot_sum[h];
        uint64_t c = hot_cnt[h];
        for (int offset = 16; offset > 0; offset >>= 1) {
            s += __shfl_down_sync(0xffffffffU, s, offset);
            c += __shfl_down_sync(0xffffffffU, c, offset);
        }
        if (lane == 0 && c > 0ULL) {
            int64_t k = hot_k[h];
            uint32_t slot = static_cast<uint32_t>(splitmix64_hash(static_cast<uint64_t>(k), hash_seed)) & global_mask;
            while (true) {
                long long prev = atomicCAS(
                    reinterpret_cast<unsigned long long*>(&global_table[slot].key),
                    static_cast<unsigned long long>(EMPTY_KEY),
                    static_cast<unsigned long long>(k));
                if (prev == EMPTY_KEY || prev == k) {
                    atomicAddI64(reinterpret_cast<long long*>(&global_table[slot].sum), s);
                    atomicAddU64(reinterpret_cast<unsigned long long*>(&global_table[slot].count), c);
                    break;
                }
                slot = (slot + 1U) & global_mask;
            }
        }
    }
}

}  // namespace groupby
