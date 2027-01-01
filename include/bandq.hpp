#pragma once

#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <string>
#include <vector>

namespace bandq {

using VectorId = std::uint32_t;
inline constexpr VectorId kInvalidId = std::numeric_limits<VectorId>::max();

enum class Metric : std::uint8_t {
    L2 = 0,
    InnerProduct = 1,
};

enum class QueryPrior : std::uint8_t {
    InDistribution = 0,  // Assumes queries follow the base distribution (zero query samples needed)
    Isotropic = 1,       // Zero-assumption uniform directional weights (standard reconstruction MSE)
    Sampled = 2,         // Learns directional weights from `BuildOptions::train_queries`
};

struct BuildOptions {
    // Total code bits per vector (positive multiple of 4, e.g. 128, 256, 512, 960, 1536, 3840).
    std::size_t total_bits = 0;
    Metric metric = Metric::L2;

    // Directional query prior controlling PCA water-filling bit allocation.
    QueryPrior query_prior = QueryPrior::InDistribution;
    const float* train_queries = nullptr;   // Optional [num_train_queries * dim] for `QueryPrior::Sampled`
    std::size_t num_train_queries = 0;

    // Banded overlap window depth `t` (`t = 5` is the distortion-complexity sweet spot).
    std::size_t overlap = 5;

    // M-algorithm survivor beam width during base encoding (`16`, `32`, `64`, `128`).
    int beam_width = 32;

    // Run 2-stage progressive cyclic mini-batch sparse Cholesky codebook training.
    // Set `false` for `K = 0` data-free closed-form Walsh tight-frame initialization.
    bool train_codebook = true;

    // Maximum number of residual vectors sampled for PCA & codebook training.
    std::size_t max_train_samples = 100000;

    std::uint32_t seed = 1;
};

struct BuildStats {
    double assign_seconds = 0.0;
    double pca_seconds = 0.0;
    double init_seconds = 0.0;
    double train_seconds = 0.0;
    double encode_seconds = 0.0;
    double pack_seconds = 0.0;
    double total_seconds = 0.0;

    double coding_wmse = 0.0;
    double shannon_ratio = 0.0;
    double relative_residual_mse = 0.0;

    std::size_t active_dim = 0;
    std::size_t chain_tables = 0;
    std::size_t coset_tables = 0;
};

struct SearchOptions {
    std::size_t top_k = 100;
    std::size_t nprobe = 64;

    float prune_sigma = 3.0f;
    float lut_span_ratio = 8.0f;

    // Dequantize survivor `uint8` LUT scores back to `float32` LUT using 4-bit codes (zero raw vectors).
    bool refine_lut = true;
    float refine_lut_fraction = 0.30f;
    float refine_lut_sigma = 3.0f;
};

struct SearchResult {
    std::size_t num_queries = 0;
    std::size_t top_k = 0;
    std::vector<VectorId> ids;
    std::vector<float> scores;
};

namespace detail {
struct CodebookSpec;
struct EncodedDatabase;
}  // namespace detail

class Index {
public:
    Index(detail::CodebookSpec&& spec, detail::EncodedDatabase&& db, int num_threads = 0);
    ~Index();

    Index(Index&&) noexcept;
    Index& operator=(Index&&) noexcept;
    Index(const Index&) = delete;
    Index& operator=(const Index&) = delete;

    // End-to-end index builder from raw float32 vectors [num_vectors * dim] and coarse IVF
    // centroids [nlist * dim] using Banded-AQ (t = 5 + 4-bit orthogonal coset LUTs).
    // If `cluster_ids` is null, vectors are automatically assigned to their nearest centroid.
    static Index build(const float* data, std::size_t num_vectors, std::size_t dim,
                       const float* centroids, std::size_t nlist,
                       const VectorId* cluster_ids,
                       const BuildOptions& options,
                       int num_threads = 0,
                       BuildStats* out_stats = nullptr);

    void save(const std::string& path) const;
    static Index load(const std::string& path, int num_threads = 0);

    // Thread-safe, zero-allocation hot path: may be called concurrently from multiple threads.
    void search(const float* queries, std::size_t num_queries,
                const SearchOptions& options,
                VectorId* out_ids, float* out_scores,
                int num_threads = 0) const;

    SearchResult search(const float* queries, std::size_t num_queries,
                        const SearchOptions& options,
                        int num_threads = 0) const;

    std::size_t num_vectors() const noexcept;
    std::size_t dim() const noexcept;
    std::size_t num_tables() const noexcept;
    std::size_t total_bits() const noexcept;
    std::size_t nlist() const noexcept;
    Metric metric() const noexcept;

private:
    struct Impl;
    explicit Index(std::unique_ptr<Impl> impl) noexcept;
    std::unique_ptr<Impl> impl_;
};

}  // namespace bandq
