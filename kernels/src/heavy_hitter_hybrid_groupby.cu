#include "groupby_common.h"
#include <cuda_runtime.h>

namespace groupby {

// Family 5: Evolved Two-Tier Heavy-Hitter Hybrid Group-By.
// Tier 1: Thread-register accumulators for top-K sketch-identified heavy hitters
//         (zero global atomics during scan, flushed via warp shuffle + 1 block atomic).
// Tier 2: Global open-addressing hash table for long-tail cold keys.
template <int NUM_HOT_SLOTS>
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
    int64_t hot_min[NUM_HOT_SLOTS];
    int64_t hot_max[NUM_HOT_SLOTS];
    uint64_t hot_cnt[NUM_HOT_SLOTS];

    #pragma unroll
    for (int h = 0; h < NUM_HOT_SLOTS; ++h) {
        hot_k[h] = predicted_hot_keys[h];
        hot_sum[h] = 0;
        hot_min[h] = MIN_SENTINEL;
        hot_max[h] = MAX_SENTINEL;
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
                if (v < hot_min[h]) hot_min[h] = v;
                if (v > hot_max[h]) hot_max[h] = v;
                hot_cnt[h] += 1ULL;
                hit_hot = true;
                break;
            }
        }
        if (hit_hot) {
            continue;
        }
        global_table_insert(global_table, global_mask, hash_seed, k, v, v, v, 1ULL);
    }

    int lane = threadIdx.x & 31;
    #pragma unroll
    for (int h = 0; h < NUM_HOT_SLOTS; ++h) {
        int64_t s = hot_sum[h];
        int64_t mn = hot_min[h];
        int64_t mx = hot_max[h];
        uint64_t c = hot_cnt[h];

        for (int offset = 16; offset > 0; offset >>= 1) {
            s += __shfl_down_sync(0xffffffffU, s, offset);
            int64_t o_mn = __shfl_down_sync(0xffffffffU, mn, offset);
            int64_t o_mx = __shfl_down_sync(0xffffffffU, mx, offset);
            c += __shfl_down_sync(0xffffffffU, c, offset);
            if (o_mn < mn) mn = o_mn;
            if (o_mx > mx) mx = o_mx;
        }
        if (lane == 0 && c > 0ULL) {
            global_table_insert(global_table, global_mask, hash_seed, hot_k[h], s, mn, mx, c);
        }
    }
}

template __global__ void heavy_hitter_hybrid_groupby_kernel<4>(
    const int64_t*, const int64_t*, int64_t, const int64_t*, GroupBySlot*, uint32_t, uint64_t);
template __global__ void heavy_hitter_hybrid_groupby_kernel<8>(
    const int64_t*, const int64_t*, int64_t, const int64_t*, GroupBySlot*, uint32_t, uint64_t);

}  // namespace groupby
