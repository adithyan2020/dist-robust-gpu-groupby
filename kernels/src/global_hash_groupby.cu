#include "groupby_common.h"
#include <cuda_runtime.h>

namespace groupby {

__global__ void global_hash_groupby_kernel(
    const int64_t* __restrict__ keys,
    const int64_t* __restrict__ values,
    int64_t num_rows,
    GroupBySlot* __restrict__ table,
    uint32_t capacity_mask,
    uint64_t hash_seed) {
    int64_t tid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;

    for (int64_t i = tid; i < num_rows; i += stride) {
        int64_t k = keys[i];
        int64_t v = values[i];

        // Warp-level match aggregation collapses identical keys before global atomics.
        unsigned active_mask = __activemask();
        unsigned peer_mask = __match_any_sync(active_mask, k);
        int leader = __ffs(peer_mask) - 1;
        int lane = threadIdx.x & 31;

        int64_t agg_sum = v;
        uint64_t agg_cnt = 1ULL;
        for (int offset = 16; offset > 0; offset >>= 1) {
            int64_t other_sum = __shfl_down_sync(peer_mask, agg_sum, offset);
            uint64_t other_cnt = __shfl_down_sync(peer_mask, agg_cnt, offset);
            if (((lane + offset) < 32) && ((peer_mask >> (lane + offset)) & 1U)) {
                agg_sum += other_sum;
                agg_cnt += other_cnt;
            }
        }

        if (lane != leader) {
            continue;
        }

        uint32_t slot = static_cast<uint32_t>(splitmix64_hash(static_cast<uint64_t>(k), hash_seed)) & capacity_mask;
        while (true) {
            long long prev = atomicCAS(
                reinterpret_cast<unsigned long long*>(&table[slot].key),
                static_cast<unsigned long long>(EMPTY_KEY),
                static_cast<unsigned long long>(k));
            if (prev == EMPTY_KEY || prev == k) {
                atomicAddI64(reinterpret_cast<long long*>(&table[slot].sum), agg_sum);
                atomicAddU64(reinterpret_cast<unsigned long long*>(&table[slot].count), agg_cnt);
                break;
            }
            slot = (slot + 1U) & capacity_mask;
        }
    }
}

}  // namespace groupby
