#include "groupby_common.h"
#include <cuda_runtime.h>

namespace groupby {

// Family 3: Block-Privatized Shared-Memory Hash Table with bounded linear probing
// and direct global overflow spill. Ideal for low-to-medium cardinality and heavy skew.
__global__ void shared_privatized_groupby_kernel(
    const int64_t* __restrict__ keys,
    const int64_t* __restrict__ values,
    int64_t num_rows,
    GroupBySlot* __restrict__ global_table,
    uint32_t global_mask,
    uint32_t shared_capacity,
    uint64_t hash_seed) {
    extern __shared__ GroupBySlot smem_table[];
    uint32_t shared_mask = shared_capacity - 1U;

    for (uint32_t idx = threadIdx.x; idx < shared_capacity; idx += blockDim.x) {
        smem_table[idx].key = EMPTY_KEY;
        smem_table[idx].sum = 0;
        smem_table[idx].min_val = MIN_SENTINEL;
        smem_table[idx].max_val = MAX_SENTINEL;
        smem_table[idx].count = 0;
    }
    __syncthreads();

    int64_t tid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;

    for (int64_t i = tid; i < num_rows; i += stride) {
        int64_t k = keys[i];
        int64_t v = values[i];
        uint32_t slot = static_cast<uint32_t>(splitmix64_hash(static_cast<uint64_t>(k), hash_seed)) & shared_mask;

        bool inserted = false;
        #pragma unroll
        for (uint32_t probe = 0; probe < 8U; ++probe) {
            uint32_t pos = (slot + probe) & shared_mask;
            long long prev = atomicCAS(
                reinterpret_cast<unsigned long long*>(&smem_table[pos].key),
                static_cast<unsigned long long>(EMPTY_KEY),
                static_cast<unsigned long long>(k));
            if (prev == EMPTY_KEY || prev == k) {
                atomicAddI64(reinterpret_cast<long long*>(&smem_table[pos].sum), v);
                atomicAddU64(reinterpret_cast<unsigned long long*>(&smem_table[pos].count), 1ULL);
                atomicMinI64(&smem_table[pos].min_val, v);
                atomicMaxI64(&smem_table[pos].max_val, v);
                inserted = true;
                break;
            }
        }

        if (!inserted) {
            global_table_insert(global_table, global_mask, hash_seed, k, v, v, v, 1ULL);
        }
    }
    __syncthreads();

    // Flush privatized block aggregates once per populated shared-memory slot.
    for (uint32_t idx = threadIdx.x; idx < shared_capacity; idx += blockDim.x) {
        int64_t k = smem_table[idx].key;
        if (k == EMPTY_KEY) {
            continue;
        }
        global_table_insert(
            global_table,
            global_mask,
            hash_seed,
            k,
            smem_table[idx].sum,
            smem_table[idx].min_val,
            smem_table[idx].max_val,
            smem_table[idx].count);
    }
}

}  // namespace groupby
