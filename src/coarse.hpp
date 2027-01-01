#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

#include "bandq.hpp"
#include "layout.hpp"

namespace bandq::detail {

// Shared 16-column ZMM panel packing `[padded_cols / 16][rows][16]` and `8 x 32` register-blocked GEMM.
void pack_panels_avx512(const float* matrix_rowmajor,
                        std::size_t rows,
                        std::size_t cols,
                        AlignedBuffer<float>& out_panels);

void gemm_panels_avx512(const float* A, std::size_t M, std::size_t K,
                        const float* B_panels, std::size_t N_pad,
                        const float* row_init_16,
                        float* C, std::size_t ldc) noexcept;

// Register-blocked AVX-512 coarse IVF searcher + active query transformer.
// Stores coarse centroids and query rotation in 16-column ZMM panels `[panel][dim][16]`
// so multi-query batches (`8 x 32` ZMM micro-kernel) and single queries (`1 x 64` ZMM
// micro-kernel) run straight out of L2/L3 cache with zero BLAS/Eigen overhead and
// zero random-access centroid re-reads.
class CoarseEngine {
public:
    CoarseEngine() = default;
    explicit CoarseEngine(const CodebookSpec& spec);

    // Rotates `count` raw queries [count * dim] into centred active coordinates:
    //   out_centred[q * active_dim + j] = (q * R)[j] - rot_anchor[j].
    void transform_queries(const float* raw_queries, std::size_t count,
                           const float* rot_anchor, float* out_centred) const noexcept;

    // Computes top `nprobe` IVF lists and their metric-native coarse scores
    // (`||q - c_l||^2` for L2, `-<q, c_l>` for InnerProduct) for `count` raw queries.
    // `scratch_dists` must hold at least `count * padded_nlist()` floats,
    // `scratch_heap` at least `nprobe + 1` uint64_ts.
    void search_coarse_batch(const float* raw_queries, std::size_t count,
                             std::size_t nprobe,
                             float* scratch_dists,
                             std::uint64_t* scratch_heap,
                             std::uint32_t* out_lists,
                             float* out_coarse_keys) const noexcept;

    void set_anchor(const std::vector<float>& raw_anchor);
    void clear_build_temporaries() noexcept { std::vector<float>{}.swap(rotated_centroids_); }

    const float* rotated_centroids() const noexcept { return rotated_centroids_.data(); }
    std::size_t dim() const noexcept { return dim_; }
    std::size_t active_dim() const noexcept { return active_dim_; }
    std::size_t nlist() const noexcept { return nlist_; }
    std::size_t padded_nlist() const noexcept { return padded_nlist_; }
    Metric metric() const noexcept { return metric_; }
    bool identity_rot() const noexcept { return identity_rot_; }

    const std::vector<float>& raw_anchor() const noexcept { return raw_anchor_; }
    const AlignedBuffer<float>& rot_panels() const noexcept { return rot_panels_; }
    const AlignedBuffer<float>& cent_panels() const noexcept { return cent_panels_; }
    const AlignedBuffer<double>& cent_shifted_norm2() const noexcept { return cent_shifted_norm2_; }

    void restore_serialized(std::size_t dim, std::size_t active_dim, std::size_t nlist,
                            Metric metric, bool identity_rot,
                            std::vector<float>&& raw_anchor,
                            AlignedBuffer<float>&& rot_panels,
                            AlignedBuffer<float>&& cent_panels,
                            AlignedBuffer<double>&& cent_shifted_norm2);

private:
    std::size_t dim_ = 0;
    std::size_t active_dim_ = 0;
    std::size_t padded_active_ = 0;
    std::size_t nlist_ = 0;
    std::size_t padded_nlist_ = 0;
    Metric metric_ = Metric::L2;
    bool identity_rot_ = false;

    std::vector<float> raw_anchor_;                 // [dim]
    std::vector<float> rotated_centroids_;          // [nlist * active_dim]
    AlignedBuffer<float> rot_panels_;               // [padded_active/16][dim][16]
    AlignedBuffer<float> cent_panels_;              // [padded_nlist/16][dim][16] (centred by raw_anchor for L2)
    AlignedBuffer<double> cent_shifted_norm2_;      // [padded_nlist] (||c_l - raw_anchor||^2 in double; +inf on pad)
};

}  // namespace bandq::detail
