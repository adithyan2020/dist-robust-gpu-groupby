#include "groupby_common.h"
#include <cuda_runtime.h>

namespace groupby {

// Family 1: Baseline global open-addressing hash Group-By.
// Near peak HBM throughput on uniform high-cardinality keys, but degrades rapidly
// under heavy-hitter atomic contention or non-avalanche hash collisions.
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
        global_table_insert(table, capacity_mask, hash_seed, k, v, v, v, 1ULL);
    }
}

}  // namespace groupby
