// Brute-force Hamming k-NN for 256-bit binary descriptors (ORB), the hot loop of place recognition and
// 2D-3D matching. 32-byte descriptors are read as 4 x uint64 and compared with hardware popcount;
// queries are split across threads. Built as a Python module with pybind11.
#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include <cstdint>
#include <cstring>
#include <thread>
#include <vector>
#include <stdexcept>
namespace py = pybind11;

static inline int ham256(const uint64_t* a, const uint64_t* b) {
    return __builtin_popcountll(a[0] ^ b[0]) + __builtin_popcountll(a[1] ^ b[1]) +
           __builtin_popcountll(a[2] ^ b[2]) + __builtin_popcountll(a[3] ^ b[3]);
}

// For each query row returns (best index, best distance, second-best distance).
py::tuple knn2(py::array_t<uint8_t, py::array::c_style> q, py::array_t<uint8_t, py::array::c_style> db, int threads) {
    if (q.ndim() != 2 || db.ndim() != 2 || q.shape(1) != 32 || db.shape(1) != 32)
        throw std::invalid_argument("descriptors must be N x 32 uint8");
    const ssize_t nq = q.shape(0), nd = db.shape(0);
    // copy into 8-byte aligned buffers so the uint64 reads are safe
    std::vector<uint64_t> Q(nq * 4), D(nd * 4);
    std::memcpy(Q.data(), q.data(), nq * 32); std::memcpy(D.data(), db.data(), nd * 32);
    py::array_t<int32_t> idx(nq), d1(nq), d2(nq);
    int32_t *pi = idx.mutable_data(), *p1 = d1.mutable_data(), *p2 = d2.mutable_data();
    auto work = [&](ssize_t s, ssize_t e) {
        for (ssize_t i = s; i < e; ++i) {
            int b1 = 257, b2 = 257, bi = -1;
            const uint64_t* qi = &Q[i * 4];
            for (ssize_t j = 0; j < nd; ++j) {
                int d = ham256(qi, &D[j * 4]);
                if (d < b1) { b2 = b1; b1 = d; bi = (int)j; } else if (d < b2) b2 = d;
            }
            pi[i] = bi; p1[i] = b1; p2[i] = b2;
        }
    };
    {
        py::gil_scoped_release release;
        int T = threads > 0 ? threads : 1;
        std::vector<std::thread> pool;
        ssize_t chunk = (nq + T - 1) / T;
        for (int t = 0; t < T; ++t) {
            ssize_t s = t * chunk, e = std::min(nq, s + chunk);
            if (s < e) pool.emplace_back(work, s, e);
        }
        for (auto& th : pool) th.join();
    }
    return py::make_tuple(idx, d1, d2);
}

PYBIND11_MODULE(rdv_hamming, m) {
    m.doc() = "Fast Hamming k-NN (k=2) for ORB descriptors";
    m.def("knn2", &knn2, py::arg("query"), py::arg("database"), py::arg("threads") = 2);
}
