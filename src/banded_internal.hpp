#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

#include "layout.hpp"

namespace bandq::detail {

inline constexpr int kMaxLag = 7;  // Supports overlap t up to 8 (`L_prev = t - 1 <= 7`)

struct ProjRow16 {
    std::uint32_t u_pos = 0;
    alignas(64) float neg2_cw[16];  // -2.0f * C[m - d][0..15, loc]
};

struct LagLinearSpec {
    alignas(64) float norm2_w[16];  // ||C_{m-d, U_m}[0..15]||_{W_m}^2
    std::vector<ProjRow16> rows;
};

struct CosetTerm {
    std::uint32_t coord = 0;
    float rmu_shift = 0.0f;
    float weight = 1.0f;
    float dlt = 1.0f;
    float inv_dlt = 1.0f;
    float K_levels = 2.0f;
    float half_Km1 = 0.5f;
    alignas(64) float cw0[16];
    float cw_prev[kMaxLag][16];
};

struct DoneCoordTerm {
    std::uint32_t coord = 0;
    bool has_priv = false;
    float dlt = 1.0f;
    float inv_dlt = 1.0f;
    float K_levels = 2.0f;
    float half_Km1 = 0.5f;
    float cw[kMaxLag + 1][16];
};

struct CompiledEncodeStep {
    int L_prev = 0;
    std::vector<std::uint32_t> dp_plain_coords;
    std::vector<std::uint32_t> act_coords;
    std::vector<float> rmu;
    std::vector<float> Q_mat;

    LagLinearSpec lags[kMaxLag + 1];
    AlignedBuffer<float> P0[kMaxLag];  // [256] 2 * <C_{m-d}, W_m C_m>
    std::vector<float> P_par;          // [num_pairs * 256]

    std::vector<CosetTerm> coset_terms;
    std::vector<DoneCoordTerm> done_terms;
};

struct CompiledBandedEncoder {
    std::size_t Dc = 0;
    std::size_t M_chain = 0;
    std::vector<std::vector<std::uint32_t>> supports;
    std::vector<std::vector<float>> tables_rowmajor;  // [M_chain][16 * w_m]
    std::vector<CompiledEncodeStep> steps;
};

struct EncodeThreadScratch {
    static constexpr int kMaxBeam = 256;

    alignas(64) float sc_buf[kMaxBeam * 16];
    alignas(64) float done_cur[kMaxBeam];
    alignas(64) float done_nxt[kMaxBeam];
    std::uint8_t recent_cur[kMaxBeam][kMaxLag];
    std::uint8_t recent_nxt[kMaxBeam][kMaxLag];

    alignas(64) float comp_sc[kMaxBeam * 16];
    alignas(64) std::uint32_t comp_id[kMaxBeam * 16];
    std::uint64_t sort_kv[kMaxBeam * 16];

    std::vector<float> y_buf;
    std::vector<float> z_buf;
    std::vector<std::uint8_t> back_parent;
    std::vector<std::uint8_t> back_sym;

    void init(std::size_t M_chain, std::size_t Dc) {
        back_parent.resize(M_chain * kMaxBeam);
        back_sym.resize(M_chain * kMaxBeam);
        y_buf.resize(Dc);
        z_buf.resize(Dc);
    }
};

void encode_vector_banded_avx512(const CompiledBandedEncoder& enc,
                                 const float* x_coding,
                                 int beam,
                                 std::uint8_t* out_chain_codes,
                                 EncodeThreadScratch& ws) noexcept;

void accumulate_residual_cov_avx512(const float* data,
                                    const float* centroids,
                                    const VectorId* cids,
                                    const std::size_t* sample_rows,
                                    std::size_t sample_count,
                                    std::size_t dim,
                                    int num_threads,
                                    double* cov_out) noexcept;

void project_residuals_batch_avx512(const float* data,
                                    const float* centroids,
                                    const VectorId* cids,
                                    const std::size_t* opt_rows,
                                    std::size_t start_row,
                                    std::size_t count,
                                    std::size_t dim,
                                    const float* rot_panels,
                                    std::size_t out_dim,
                                    std::size_t padded_out,
                                    float* out_proj,
                                    double* out_norms2) noexcept;

// Internal builder entry point defined in `src/quantizer.cpp`.
std::pair<CodebookSpec, EncodedDatabase> encode_banded_aq(
    const float* data,
    std::size_t num_vectors,
    std::size_t dim,
    const float* centroids,
    std::size_t nlist,
    const VectorId* cluster_ids,
    const BuildOptions& options,
    int num_threads,
    BuildStats* out_stats);

}  // namespace bandq::detail
