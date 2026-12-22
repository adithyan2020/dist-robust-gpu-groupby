#include "groupby_common.h"
#include <cuda_runtime.h>

namespace groupby {

// Family 6: Cache-Conscious Radix-Partitioned Group-By.
// Phase 1 partitions keys into L2-resident buckets using SplitMix64 radix bits;
// Phase 2 aggregates each partition in shared memory with zero inter-block contention.
__global__ void radix_histogram_kernel(
    const int64_t* __restrict__ keys,
    int64_t num_rows,
    uint32_t* __restrict__ part_counts,
    uint32_t num_parts_mask,
    uint64_t hash_seed) {
    extern __shared__ uint32_t local_hist[];
    uint32_t num_parts = num_parts_mask + 1U;
    for (uint32_t p = threadIdx.x; p < num_parts; p += blockDim.x) {
        local_hist[p] = 0U;
    }
    __syncthreads();

    int64_t tid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    for (int64_t i = tid; i < num_rows; i += stride) {
        uint32_t part = static_cast<uint32_t>(splitmix64_hash(static_cast<uint64_t>(keys[i]), hash_seed)) & num_parts_mask;
        atomicAdd(&local_hist[part], 1U);
    }
    __syncthreads();

    for (uint32_t p = threadIdx.x; p < num_parts; p += blockDim.x) {
        if (local_hist[p] > 0U) {
            atomicAdd(&part_counts[p], local_hist[p]);
        }
    }
}

__global__ void partitioned_aggregate_kernel(
    const int64_t* __restrict__ part_keys,
    const int64_t* __restrict__ part_values,
    const uint32_t* __restrict__ part_offsets,
    GroupBySlot* __restrict__ global_table,
    uint32_t global_mask,
    uint32_t shared_capacity,
    uint64_t hash_seed) {
    extern __shared__ GroupBySlot smem_table[];
    uint32_t shared_mask = shared_capacity - 1U;
    uint32_t part_id = blockIdx.x;
    uint32_t begin = part_offsets[part_id];
    uint32_t end = part_offsets[part_id + 1U];

    for (uint32_t idx = threadIdx.x; idx < shared_capacity; idx += blockDim.x) {
        smem_table[idx].key = EMPTY_KEY;
        smem_table[idx].sum = 0;
        smem_table[idx].min_val = MIN_SENTINEL;
        smem_table[idx].max_val = MAX_SENTINEL;
        smem_table[idx].count = 0;
    }
    __syncthreads();

    for (uint32_t i = begin + threadIdx.x; i < end; i += blockDim.x) {
        int64_t k = part_keys[i];
        int64_t v = part_values[i];
        uint32_t slot = static_cast<uint32_t>(murmur3_fmix64(static_cast<uint64_t>(k) ^ hash_seed)) & shared_mask;
        bool inserted = false;
        for (uint32_t probe = 0; probe < 12U; ++probe) {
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

    for (uint32_t idx = threadIdx.x; idx < shared_capacity; idx += blockDim.x) {
        int64_t k = smem_table[idx].key;
        if (k != EMPTY_KEY) {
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
}

}  // namespace groupby
