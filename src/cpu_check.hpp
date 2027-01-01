#pragma once

#include <stdexcept>

namespace bandq::detail {

inline bool has_required_cpu_features() {
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
    __builtin_cpu_init();
    return
        __builtin_cpu_supports("avx512f") &&
        __builtin_cpu_supports("avx512bw") &&
        __builtin_cpu_supports("avx512vl") &&
        __builtin_cpu_supports("avx512dq") &&
        __builtin_cpu_supports("avx512vbmi") &&
        __builtin_cpu_supports("avx512vnni");
#else
    return false;
#endif
}

inline void ensure_cpu_supports_avx512_bandq() {
    if (!has_required_cpu_features()) {
        throw std::runtime_error("bandq: x86-64 CPU with AVX-512 VBMI + VNNI required");
    }
}

}  // namespace bandq::detail
