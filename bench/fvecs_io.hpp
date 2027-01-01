#pragma once

#include <cstddef>
#include <cstdint>
#include <fstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include "bandq.hpp"

namespace bench_io {

struct FvecsData {
    std::size_t rows = 0;
    std::size_t dim = 0;
    std::vector<float> data;
};

struct IvecsData {
    std::size_t rows = 0;
    std::size_t dim = 0;
    std::vector<std::int32_t> data;
};

inline bool has_suffix(std::string_view s, std::string_view suffix) noexcept {
    return s.size() >= suffix.size() && s.substr(s.size() - suffix.size()) == suffix;
}

// Reads either `.fvecs` (`[int32 dim, float[dim]] * N`) or `.fbin` (`[uint32 N, uint32 dim, float[N*dim]]`).
inline FvecsData read_fvecs(const std::string& path) {
    std::ifstream in(path, std::ios::binary | std::ios::ate);
    if (!in) throw std::runtime_error("Cannot open vector file: " + path);
    const auto bytes = static_cast<std::size_t>(in.tellg());
    in.seekg(0);

    if (has_suffix(path, ".fbin")) {
        if (bytes < 8) throw std::runtime_error("fbin file too small: " + path);
        std::uint32_t n32 = 0, d32 = 0;
        in.read(reinterpret_cast<char*>(&n32), 4);
        in.read(reinterpret_cast<char*>(&d32), 4);
        const auto n = static_cast<std::size_t>(n32);
        const auto d = static_cast<std::size_t>(d32);
        if (d == 0 || bytes != 8 + n * d * sizeof(float)) {
            throw std::runtime_error("Corrupt fbin header or file size: " + path);
        }
        FvecsData out{n, d, std::vector<float>(n * d)};
        if (n * d > 0 && !in.read(reinterpret_cast<char*>(out.data.data()),
                                  static_cast<std::streamsize>(n * d * sizeof(float)))) {
            throw std::runtime_error("Unexpected EOF reading fbin: " + path);
        }
        return out;
    }

    if (bytes < 4) throw std::runtime_error("fvecs file too small: " + path);
    std::int32_t d = 0;
    in.read(reinterpret_cast<char*>(&d), 4);
    if (d <= 0) throw std::runtime_error("Invalid fvecs dimension in: " + path);
    const std::size_t stride = 4 + static_cast<std::size_t>(d) * 4;
    if (bytes % stride != 0) throw std::runtime_error("Corrupt fvecs file size: " + path);
    const std::size_t n = bytes / stride;
    in.seekg(0);
    FvecsData out{n, static_cast<std::size_t>(d), std::vector<float>(n * static_cast<std::size_t>(d))};
    for (std::size_t r = 0; r < n; ++r) {
        std::int32_t rd = 0;
        in.read(reinterpret_cast<char*>(&rd), 4);
        if (rd != d) throw std::runtime_error("Inconsistent row dim in fvecs: " + path);
        in.read(reinterpret_cast<char*>(out.data.data() + r * out.dim),
                static_cast<std::streamsize>(out.dim * sizeof(float)));
    }
    return out;
}

// Reads either `.ivecs` (`[int32 dim, int32[dim]] * N`) or `.ibin`/`.u32bin` (`[uint32 N, uint32 dim, int32[N*dim]]`).
inline IvecsData read_ivecs(const std::string& path) {
    std::ifstream in(path, std::ios::binary | std::ios::ate);
    if (!in) throw std::runtime_error("Cannot open integer vector file: " + path);
    const auto bytes = static_cast<std::size_t>(in.tellg());
    in.seekg(0);

    if (has_suffix(path, ".ibin") || has_suffix(path, ".u32bin")) {
        if (bytes < 8) throw std::runtime_error("ibin file too small: " + path);
        std::uint32_t n32 = 0, d32 = 0;
        in.read(reinterpret_cast<char*>(&n32), 4);
        in.read(reinterpret_cast<char*>(&d32), 4);
        const auto n = static_cast<std::size_t>(n32);
        const auto d = static_cast<std::size_t>(d32);
        if (d == 0 || bytes != 8 + n * d * sizeof(std::int32_t)) {
            throw std::runtime_error("Corrupt ibin header or file size: " + path);
        }
        IvecsData out{n, d, std::vector<std::int32_t>(n * d)};
        if (n * d > 0 && !in.read(reinterpret_cast<char*>(out.data.data()),
                                  static_cast<std::streamsize>(n * d * sizeof(std::int32_t)))) {
            throw std::runtime_error("Unexpected EOF reading ibin: " + path);
        }
        return out;
    }

    if (bytes < 4) throw std::runtime_error("ivecs file too small: " + path);
    std::int32_t d = 0;
    in.read(reinterpret_cast<char*>(&d), 4);
    if (d <= 0) throw std::runtime_error("Invalid ivecs dimension in: " + path);
    const std::size_t stride = 4 + static_cast<std::size_t>(d) * 4;
    if (bytes % stride != 0) throw std::runtime_error("Corrupt ivecs file size: " + path);
    const std::size_t n = bytes / stride;
    in.seekg(0);
    IvecsData out{n, static_cast<std::size_t>(d), std::vector<std::int32_t>(n * static_cast<std::size_t>(d))};
    for (std::size_t r = 0; r < n; ++r) {
        std::int32_t rd = 0;
        in.read(reinterpret_cast<char*>(&rd), 4);
        if (rd != d) throw std::runtime_error("Inconsistent row dim in ivecs: " + path);
        in.read(reinterpret_cast<char*>(out.data.data() + r * out.dim),
                static_cast<std::streamsize>(out.dim * sizeof(std::int32_t)));
    }
    return out;
}

inline std::vector<bandq::VectorId> read_cids_ivecs(const std::string& path, std::size_t expected_rows) {
    if (!has_suffix(path, ".ibin") && !has_suffix(path, ".u32bin")) {
        std::ifstream in(path, std::ios::binary | std::ios::ate);
        if (!in) throw std::runtime_error("Cannot open cids file: " + path);
        const auto bytes = static_cast<std::size_t>(in.tellg());
        if (bytes == expected_rows * sizeof(bandq::VectorId)) {
            in.seekg(0);
            std::vector<bandq::VectorId> out(expected_rows);
            in.read(reinterpret_cast<char*>(out.data()), static_cast<std::streamsize>(bytes));
            return out;
        }
    }

    const IvecsData iv = read_ivecs(path);
    if (iv.rows != expected_rows) {
        throw std::runtime_error("cids row count mismatch vs base vectors");
    }
    std::vector<bandq::VectorId> out(iv.rows);
    for (std::size_t r = 0; r < iv.rows; ++r) {
        out[r] = static_cast<bandq::VectorId>(iv.data[r * iv.dim]);
    }
    return out;
}

}  // namespace bench_io
