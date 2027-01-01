#pragma once

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <new>
#include <vector>

#include "bandq.hpp"

namespace bandq::detail {

inline constexpr std::size_t kCodewords = 16;
inline constexpr std::size_t kTileSize = 32;
inline constexpr std::size_t kTailBlockPairs = 16;

struct TableSpec {
    std::vector<std::uint32_t> coords;  // Rotated coordinate indices in [0, active_dim)
    std::vector<float> codewords;       // [16 * coords.size()] row-major
};

struct CodebookSpec {
    std::size_t dim = 0;
    std::size_t active_dim = 0;
    std::size_t nlist = 0;
    Metric metric = Metric::L2;
    std::vector<float> centroids;       // [nlist * dim]
    std::vector<float> rotation;        // [dim * active_dim] (empty if identity)
    std::vector<TableSpec> tables;      // M = total_bits / 4 tables
    std::vector<float> sample_queries;  // Optional [num_sample_queries * dim] raw held-out queries for OOD layout tuning
};

// Encoded vectors belonging to one IVF list (packed 4-bit nibbles: low = 2k, high = 2k+1).
struct EncodedList {
    std::vector<VectorId> ids;
    std::vector<std::uint8_t> codes;    // [N_l * ((M + 1) / 2)]
    std::vector<float> scales;          // [N_l] per-vector scale s_x >= 0
    std::vector<float> norms2;          // Optional ||x - c_l||^2 folded into TileMeta::add at pack time

    std::size_t size() const noexcept { return ids.size(); }
};

struct EncodedDatabase {
    std::vector<EncodedList> lists;
};

// 64-byte cache-line aligned buffer for zero-split ZMM loads and stores.
template <class T>
class AlignedBuffer {
public:
    AlignedBuffer() = default;
    explicit AlignedBuffer(std::size_t n) { resize(n); }
    ~AlignedBuffer() { std::free(data_); }

    AlignedBuffer(const AlignedBuffer&) = delete;
    AlignedBuffer& operator=(const AlignedBuffer&) = delete;

    AlignedBuffer(AlignedBuffer&& other) noexcept : data_(other.data_), size_(other.size_) {
        other.data_ = nullptr;
        other.size_ = 0;
    }
    AlignedBuffer& operator=(AlignedBuffer&& other) noexcept {
        if (this != &other) {
            std::free(data_);
            data_ = other.data_;
            size_ = other.size_;
            other.data_ = nullptr;
            other.size_ = 0;
        }
        return *this;
    }

    void resize(std::size_t n) {
        std::free(data_);
        data_ = nullptr;
        size_ = n;
        if (n == 0) return;
        const std::size_t bytes = ((n * sizeof(T) + 63) & ~std::size_t{63});
        void* p = std::aligned_alloc(64, bytes);
        if (!p) throw std::bad_alloc();
        data_ = static_cast<T*>(p);
    }

    T* data() noexcept { return data_; }
    const T* data() const noexcept { return data_; }
    std::size_t size() const noexcept { return size_; }
    bool empty() const noexcept { return size_ == 0; }
    T& operator[](std::size_t i) noexcept { return data_[i]; }
    const T& operator[](std::size_t i) const noexcept { return data_[i]; }

private:
    T* data_ = nullptr;
    std::size_t size_ = 0;
};

// Compiled metadata for one 16-entry lookup row (in analytical variance-sorted scan order).
struct CompiledRow {
    std::uint32_t offset = 0;          // Start coordinate if `contiguous == true`
    std::uint32_t width = 0;           // Number of covered rotated coordinates
    std::uint32_t weights_offset = 0;  // Offset in `transposed_weights` ([width * 16], 64B-aligned)
    std::uint32_t coords_offset = 0;   // Offset in `scattered_coords` (if `!contiguous`)
    std::uint32_t orig_table = 0;      // Original table index in CodebookSpec::tables
    bool contiguous = true;
};

struct CompiledLayout {
    std::size_t dim = 0;
    std::size_t active_dim = 0;
    std::size_t num_rows = 0;          // M = tables.size()
    std::size_t padded_rows = 0;       // Multiple of 4 (each 64B group holds 4 rows = 2 pairs)
    std::size_t pair_count = 0;        // padded_rows / 2 (even)
    std::size_t head_pairs = 0;        // Even pair count in sequential 32-lane head stream
    std::size_t tail_pairs = 0;        // Multiple of `kTailBlockPairs` (16) in row-major dynamic tail codes

    // Top-3 variance-ranked active coordinates used for zero-storage geometric octant grouping.
    std::uint32_t octant_coords[3]{0, 0, 0};

    // Population-weighted centroid anchor in raw space [dim] and rotated space [active_dim].
    std::vector<float> raw_anchor;
    std::vector<float> rot_anchor;

    std::vector<CompiledRow> rows;              // Size == num_rows, sorted by expected centred LUT var
    float z_mean = 2.5f;                        // Empirical mean standardized total score of true neighbours
    float z_var = 0.5f;                         // Empirical variance of standardized neighbour score
    AlignedBuffer<float> row_probs;             // [padded_rows * 16]: empirical 4-bit codeword marginals
    std::vector<float> row_nn_corr;             // [num_rows]: empirical per-row neighbour alignment correlation
    std::vector<float> head_var_scale;          // [pair_count + 1]: empirical prefix variance inflation ratio
    std::vector<float> tail_var_scale;          // [pair_count + 1]: empirical suffix variance inflation ratio
    std::vector<std::uint32_t> ckpt_pairs;      // 1D Bellman-DP optimal forced stage boundaries
    AlignedBuffer<float> transposed_weights;    // [sum(width) * 16], each slice of 16 is 64B-aligned
    std::vector<std::uint32_t> scattered_coords;
};

// Contiguous 64B-aligned per-tile metadata (32 lanes, 256B = 4 ZMMs):
//   add[32]   (128B = 2 ZMMs): folded `s_x^2 ||rhat_x||^2 + 2 s_x <c'_l - cbar', rhat_x>` (0 for IP; +inf on padding)
//   scale[32] (128B = 2 ZMMs): `-2 * s_x` for L2, `-s_x` for InnerProduct
struct alignas(64) TileMeta {
    float add[kTileSize];
    float scale[kTileSize];
};

struct PackedList {
    std::size_t real_size = 0;
    std::size_t tile_count = 0;
    std::uint32_t slot_base = 0;
    AlignedBuffer<TileMeta> meta;          // [tile_count]
    AlignedBuffer<std::uint8_t> head_codes;// [tile_count * head_pairs * kTileSize] static 32-lane VBMI tiles
    AlignedBuffer<std::uint8_t> tail_codes;// [tile_count * kTileSize * tail_pairs] row-major per vector (16B blocks)
};

// Packs 2 consecutive row codes (even pair `pair` or odd `pair`) of `lane` in [0, 32)
// into a 64-byte 4-row VBMI group:
//   byte `4 * (lane & 15) + r` holds `lane` (low nibble) and `lane + 16` (high nibble) for row `r` in 0..3.
// Crucially, all 4 row codes of `lane` sit inside ONE `uint32_t` word `((uint32_t*)group)[lane & 15]`!
[[gnu::always_inline]] inline void pack_group_pair(std::uint8_t c0, std::uint8_t c1,
                                                   std::size_t lane, std::size_t pair,
                                                   std::uint8_t* group64) noexcept {
    const std::size_t byte_off = 4 * (lane & 15U) + 2 * (pair & 1U);
    const unsigned shift = lane < 16 ? 0U : 4U;
    group64[byte_off]     |= static_cast<std::uint8_t>((c0 & 0x0fU) << shift);
    group64[byte_off + 1] |= static_cast<std::uint8_t>((c1 & 0x0fU) << shift);
}

// Extracts all 4 nibbles (rows 0..3 of the 64B group) for `lane` in ONE 32-bit load:
//   bits [0..3] = row 0, [8..11] = row 1, [16..19] = row 2, [24..27] = row 3 (masked with 0x0f).
[[gnu::always_inline]] inline std::uint32_t unpack_group_word4(const std::uint8_t* group64,
                                                               std::size_t lane) noexcept {
    const auto* words = reinterpret_cast<const std::uint32_t*>(group64);
    const unsigned shift = lane < 16 ? 0U : 4U;
    return (words[lane & 15U] >> shift) & 0x0f0f0f0fU;
}

CompiledLayout build_compiled_layout(const CodebookSpec& spec,
                                     const EncodedDatabase& db,
                                     const float* rotated_centroids,
                                     int num_threads = 1);

PackedList pack_list(const CodebookSpec& spec,
                     const CompiledLayout& layout,
                     const EncodedList& src,
                     const float* rotated_centroid,
                     std::uint32_t global_slot_base,
                     VectorId* slot_ids_dst);

}  // namespace bandq::detail
