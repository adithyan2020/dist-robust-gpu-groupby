#include "groupby_common.h"
#include <cuda_runtime.h>

namespace groupby {

// Warp-level bitonic sort followed by segmented run-length reduction.
// Immune to hash-collision attacks and ideal for clustered or adversarial key streams.
__device__ inline void warp_bitonic_sort(int64_t& key, int64_t& val, int lane) {
    for (int size = 2; size <= 32; size <<= 1) {
        bool dir = ((lane & size) == 0);
        for (int stride = size >> 1; stride > 0; stride >>= 1) {
            int partner = lane ^ stride;
            int64_t other_key = __shfl_xor_sync(0xffffffffU, key, stride);
            int64_t other_val = __shfl_xor_sync(0xffffffffU, val, stride);
            bool swap = (partner > lane) ? (dir ? (key > other_key) : (key < other_key))
                                         : (dir ? (key < other_key) : (key > other_key));
            if (swap) {
                key = other_key;
                val = other_val;
            }
        }
    }
}

__global__ void warp_sort_reduce_groupby_kernel(
    const int64_t* __restrict__ keys,
    const int64_t* __restrict__ values,
    int64_t num_rows,
    GroupBySlot* __restrict__ global_table,
    uint32_t global_mask,
    uint64_t hash_seed) {
    int64_t tid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    int lane = threadIdx.x & 31;

    for (int64_t base = (tid - lane); base < num_rows; base += stride) {
        int64_t idx = base + lane;
        bool valid = (idx < num_rows);
        int64_t k = valid ? keys[idx] : INT64_MAX;
        int64_t v = valid ? values[idx] : 0;

        warp_bitonic_sort(k, v, lane);

        int64_t prev_k = __shfl_up_sync(0xffffffffU, k, 1);
        bool is_head = (lane == 0) || (k != prev_k);
        unsigned head_mask = __ballot_sync(0xffffffffU, is_head);

        int64_t run_sum = v;
        uint64_t run_cnt = valid ? 1ULL : 0ULL;

        for (int offset = 1; offset < 32; offset <<= 1) {
            int64_t next_k = __shfl_down_sync(0xffffffffU, k, offset);
            int64_t next_sum = __shfl_down_sync(0xffffffffU, run_sum, offset);
            uint64_t next_cnt = __shfl_down_sync(0xffffffffU, run_cnt, offset);
            if ((lane + offset < 32) && (next_k == k)) {
                run_sum += next_sum;
                run_cnt += next_cnt;
            }
        }

        if (is_head && valid && (head_mask != 0U)) {
            uint32_t gslot = static_cast<uint32_t>(splitmix64_hash(static_cast<uint64_t>(k), hash_seed)) & global_mask;
            while (true) {
                long long prev = atomicCAS(
                    reinterpret_cast<unsigned long long*>(&global_table[gslot].key),
                    static_cast<unsigned long long>(EMPTY_KEY),
                    static_cast<unsigned long long>(k));
                if (prev == EMPTY_KEY || prev == k) {
                    atomicAddI64(reinterpret_cast<long long*>(&global_table[gslot].sum), run_sum);
                    atomicAddU64(reinterpret_cast<unsigned long long*>(&global_table[gslot].count), run_cnt);
                    break;
                }
                gslot = (gslot + 1U) & global_mask;
            }
        }
    }
}

}  // namespace groupby
