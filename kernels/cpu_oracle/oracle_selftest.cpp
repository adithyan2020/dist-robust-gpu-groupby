#include <cassert>
#include <cstdint>
#include <iostream>
#include <vector>

extern "C" int64_t cpu_oracle_groupby_full_i64(
    const int64_t* keys, const int64_t* values, int64_t num_rows,
    int64_t* out_keys, int64_t* out_sums, int64_t* out_mins,
    int64_t* out_maxs, uint64_t* out_counts, int64_t out_capacity);

int main() {
    std::vector<int64_t> keys = {42, 7, 42, -3, 7, 42, -3};
    std::vector<int64_t> vals = {10, 5, -2, 100, 15, 4, -50};

    std::vector<int64_t> ok(7), os(7), omn(7), omx(7);
    std::vector<uint64_t> oc(7);

    int64_t ng = cpu_oracle_groupby_full_i64(
        keys.data(), vals.data(), static_cast<int64_t>(keys.size()),
        ok.data(), os.data(), omn.data(), omx.data(), oc.data(), 7);

    assert(ng == 3);
    // Group -3: vals {100, -50} -> sum=50, min=-50, max=100, cnt=2
    assert(ok[0] == -3 && os[0] == 50 && omn[0] == -50 && omx[0] == 100 && oc[0] == 2);
    // Group 7: vals {5, 15} -> sum=20, min=5, max=15, cnt=2
    assert(ok[1] == 7 && os[1] == 20 && omn[1] == 5 && omx[1] == 15 && oc[1] == 2);
    // Group 42: vals {10, -2, 4} -> sum=12, min=-2, max=10, cnt=3
    assert(ok[2] == 42 && os[2] == 12 && omn[2] == -2 && omx[2] == 10 && oc[2] == 3);

    std::cout << "[PASS] C++17 Bit-Exact CPU Oracle selftest verified (" << ng << " groups)\n";
    return 0;
}
