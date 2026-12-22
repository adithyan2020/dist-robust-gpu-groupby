#include <algorithm>
#include <cstdint>
#include <unordered_map>
#include <vector>

extern "C" {

// Bit-exact deterministic CPU reference oracle for Group-By SUM and COUNT.
// Outputs canonical key-sorted arrays into caller-provided buffers.
int64_t cpu_oracle_groupby_i64(
    const int64_t* keys,
    const int64_t* values,
    int64_t num_rows,
    int64_t* out_keys,
    int64_t* out_sums,
    uint64_t* out_counts,
    int64_t out_capacity) {
    struct Acc {
        int64_t sum = 0;
        uint64_t count = 0;
    };

    std::unordered_map<int64_t, Acc> groups;
    groups.reserve(static_cast<size_t>(std::min<int64_t>(num_rows, 1 << 20)));

    for (int64_t i = 0; i < num_rows; ++i) {
        auto& acc = groups[keys[i]];
        acc.sum += values[i];
        acc.count += 1ULL;
    }

    std::vector<int64_t> sorted_keys;
    sorted_keys.reserve(groups.size());
    for (const auto& kv : groups) {
        sorted_keys.push_back(kv.first);
    }
    std::sort(sorted_keys.begin(), sorted_keys.end());

    int64_t num_groups = static_cast<int64_t>(sorted_keys.size());
    if (num_groups > out_capacity) {
        return -num_groups;
    }

    for (int64_t i = 0; i < num_groups; ++i) {
        int64_t k = sorted_keys[static_cast<size_t>(i)];
        const auto& acc = groups.at(k);
        out_keys[i] = k;
        out_sums[i] = acc.sum;
        out_counts[i] = acc.count;
    }
    return num_groups;
}

}  // extern "C"
