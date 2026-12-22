#include "groupby_common.h"
#include <cuda_runtime.h>

namespace groupby {

// Family 2: Warp-Aggregated Global Hash Group-By (__match_any_sync + leader election).
// Collapses duplicate keys within each 32-thread warp into a single global atomic,
// cutting HBM atomic traffic up to 32x on clustered and moderate Zipfian skew.
__global__ void warp_agg_hash_groupby_kernel(
    const int64_t* __restrict__ keys,
    const int64_t* __restrict__ values,
    int64_t num_rows,
    GroupBySlot* __restrict__ table,
    uint32_t capacity_mask,
    uint64_t hash_seed) {
    int64_t tid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    int lane = threadIdx.x & 31;

    for (int64_t i = tid; i < num_rows; i += stride) {
        int64_t k = keys[i];
        int64_t v = values[i];

        unsigned active = __activemask();
        unsigned peers = __match_any_sync(active, k);
        int leader = __ffs(peers) - 1;

        int64_t agg_sum = v;
        int64_t agg_min = v;
        int64_t agg_max = v;
        uint64_t agg_cnt = 1ULL;

        // Reduce across matching lanes inside the warp.
        unsigned remaining = peers & ~(1U << leader);
        while (remaining != 0U) {
            int src_lane = __ffs(remaining) - 1;
            int64_t other_v = __shfl_sync(peers, v, src_lane);
            if (lane == leader) {
                agg_sum += other_v;
                if (other_v < agg_min) agg_min = other_v;
                if (other_v > agg_max) agg_max = other_v;
                agg_cnt += 1ULL;
            }
            remaining &= (remaining - 1U);
        }

        if (lane == leader) {
            global_table_insert(table, capacity_mask, hash_seed, k, agg_sum, agg_min, agg_max, agg_cnt);
        }
    }
}

}  // namespace groupby
