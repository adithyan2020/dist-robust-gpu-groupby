#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <unordered_map>
#include <vector>

extern "C" {

// Bit-exact deterministic C++17 CPU reference oracle for Group-By SUM, COUNT, MIN, MAX.
// Outputs canonical key-sorted arrays into caller-provided buffers.
int64_t cpu_oracle_groupby_full_i64(
    const int64_t* keys,
    const int64_t* values,
    int64_t num_rows,
    int64_t* out_keys,
    int64_t* out_sums,
    int64_t* out_mins,
    int64_t* out_maxs,
    uint64_t* out_counts,
    int64_t out_capacity) {
    struct Acc {
        int64_t sum = 0;
        int64_t min_v = std::numeric_limits<int64_t>::max();
        int64_t max_v = std::numeric_limits<int64_t>::min();
        uint64_t count = 0;
    };

    std::unordered_map<int64_t, Acc> groups;
    groups.reserve(static_cast<size_t>(std::min<int64_t>(num_rows, 1 << 20)));

    for (int64_t i = 0; i < num_rows; ++i) {
        auto& acc = groups[keys[i]];
        int64_t v = values[i];
        acc.sum += v;
        if (v < acc.min_v) acc.min_v = v;
        if (v > acc.max_v) acc.max_v = v;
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
        if (out_mins != nullptr) out_mins[i] = acc.min_v;
        if (out_maxs != nullptr) out_maxs[i] = acc.max_v;
        out_counts[i] = acc.count;
    }
    return num_groups;
}

// Backwards-compatible wrapper for SUM and COUNT only.
int64_t cpu_oracle_groupby_i64(
    const int64_t* keys,
    const int64_t* values,
    int64_t num_rows,
    int64_t* out_keys,
    int64_t* out_sums,
    uint64_t* out_counts,
    int64_t out_capacity) {
    return cpu_oracle_groupby_full_i64(
        keys, values, num_rows, out_keys, out_sums, nullptr, nullptr, out_counts, out_capacity);
}

// Neumaier-compensated IEEE-754 float64 Group-By oracle to catch floating-point drift.
int64_t cpu_oracle_groupby_f64_neumaier(
    const int64_t* keys,
    const double* values,
    int64_t num_rows,
    int64_t* out_keys,
    double* out_sums,
    uint64_t* out_counts,
    int64_t out_capacity) {
    struct AccF64 {
        double sum = 0.0;
        double comp = 0.0;
        uint64_t count = 0;
    };

    std::unordered_map<int64_t, AccF64> groups;
    groups.reserve(static_cast<size_t>(std::min<int64_t>(num_rows, 1 << 20)));

    for (int64_t i = 0; i < num_rows; ++i) {
        auto& acc = groups[keys[i]];
        double x = values[i];
        double t = acc.sum + x;
        if (std::fabs(acc.sum) >= std::fabs(x)) {
            acc.comp += (acc.sum - t) + x;
        } else {
            acc.comp += (x - t) + acc.sum;
        }
        acc.sum = t;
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
        out_sums[i] = acc.sum + acc.comp;
        out_counts[i] = acc.count;
    }
    return num_groups;
}

}  // extern "C"
