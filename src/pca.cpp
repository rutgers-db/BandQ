#include "pca.hpp"

#include <omp.h>

#include <algorithm>
#include <cmath>
#include <numeric>
#include <vector>

namespace bandq::detail {

void symmetric_eigen_desc(std::size_t n,
                          const std::vector<double>& a_sym,
                          std::vector<double>& evals_desc,
                          std::vector<double>& evecs_rowmajor,
                          int num_threads) {
    evals_desc.assign(n, 0.0);
    evecs_rowmajor.assign(n * n, 0.0);
    if (n == 0) return;
    if (n == 1) {
        evals_desc[0] = a_sym[0];
        evecs_rowmajor[0] = 1.0;
        return;
    }

    std::vector<double> z = a_sym;
    std::vector<double> d(n, 0.0);
    std::vector<double> e(n, 0.0);
    const int ni = static_cast<int>(n);

    // 1. Householder reduction to tridiagonal form (`tred2`).
    for (int i = ni - 1; i >= 1; --i) {
        const int l = i - 1;
        double h = 0.0;
        double scale = 0.0;
        if (l > 0) {
            for (int k = 0; k <= l; ++k) scale += std::abs(z[static_cast<std::size_t>(i) * n + k]);
            if (scale == 0.0) {
                e[i] = z[static_cast<std::size_t>(i) * n + l];
            } else {
                for (int k = 0; k <= l; ++k) {
                    double& zik = z[static_cast<std::size_t>(i) * n + k];
                    zik /= scale;
                    h += zik * zik;
                }
                double f = z[static_cast<std::size_t>(i) * n + l];
                const double g = (f >= 0.0) ? -std::sqrt(h) : std::sqrt(h);
                e[i] = scale * g;
                h -= f * g;
                z[static_cast<std::size_t>(i) * n + l] = f - g;

                #pragma omp parallel for num_threads(num_threads) if (l >= 256) schedule(dynamic, 16)
                for (int j = 0; j <= l; ++j) {
                    z[static_cast<std::size_t>(j) * n + i] = z[static_cast<std::size_t>(i) * n + j] / h;
                    double g_loc = 0.0;
                    const double* zj = &z[static_cast<std::size_t>(j) * n];
                    const double* zi = &z[static_cast<std::size_t>(i) * n];
                    for (int k = 0; k <= j; ++k) g_loc += zj[k] * zi[k];
                    for (int k = j + 1; k <= l; ++k) g_loc += z[static_cast<std::size_t>(k) * n + j] * zi[k];
                    e[j] = g_loc / h;
                }

                f = 0.0;
                for (int j = 0; j <= l; ++j) f += e[j] * z[static_cast<std::size_t>(i) * n + j];
                const double hh = f / (h + h);
                for (int j = 0; j <= l; ++j) e[j] -= hh * z[static_cast<std::size_t>(i) * n + j];

                #pragma omp parallel for num_threads(num_threads) if (l >= 256) schedule(dynamic, 16)
                for (int j = 0; j <= l; ++j) {
                    const double fj = z[static_cast<std::size_t>(i) * n + j];
                    const double gj = e[j];
                    double* zj = &z[static_cast<std::size_t>(j) * n];
                    const double* zi = &z[static_cast<std::size_t>(i) * n];
                    for (int k = 0; k <= j; ++k) zj[k] -= (fj * e[k] + gj * zi[k]);
                }
            }
        } else {
            e[i] = z[static_cast<std::size_t>(i) * n + l];
        }
        d[i] = h;
    }
    d[0] = 0.0;
    e[0] = 0.0;

    // Accumulate Q in column-major layout `zt[col * n + row]` for contiguous Givens sweeps.
    std::vector<double> zt(n * n, 0.0);
    for (int i = 0; i < ni; ++i) {
        const double di = d[i];
        d[i] = z[static_cast<std::size_t>(i) * n + i];
        if (di != 0.0) {
            const double* v_row = &z[static_cast<std::size_t>(i) * n];
            std::vector<double> u_vec(i);
            for (int k = 0; k < i; ++k) u_vec[k] = z[static_cast<std::size_t>(k) * n + i];

            #pragma omp parallel for num_threads(num_threads) if (i >= 256) schedule(static)
            for (int j = 0; j < i; ++j) {
                double* col_j = &zt[static_cast<std::size_t>(j) * n];
                double g = 0.0;
                for (int k = 0; k < i; ++k) g += v_row[k] * col_j[k];
                for (int k = 0; k < i; ++k) col_j[k] -= g * u_vec[k];
            }
        }
        zt[static_cast<std::size_t>(i) * n + i] = 1.0;
    }
    z.clear();
    z.shrink_to_fit();

    // 2. Implicit QL iteration with Wilkinson shifts (`tqli`).
    for (int i = 1; i < ni; ++i) e[i - 1] = e[i];
    e[ni - 1] = 0.0;

    for (int l = 0; l < ni; ++l) {
        int iter = 0;
        int m = l;
        do {
            for (m = l; m < ni - 1; ++m) {
                const double dd = std::abs(d[m]) + std::abs(d[m + 1]);
                if (std::abs(e[m]) <= 1e-15 * dd) break;
            }
            if (m != l) {
                if (++iter > 120) break;
                double g = (d[l + 1] - d[l]) / (2.0 * e[l]);
                double r = std::hypot(g, 1.0);
                g = d[m] - d[l] + e[l] / (g + (g >= 0.0 ? r : -r));
                double s = 1.0;
                double c = 1.0;
                double p = 0.0;
                int i = m - 1;
                for (; i >= l; --i) {
                    const double f = s * e[i];
                    const double b = c * e[i];
                    r = std::hypot(f, g);
                    e[i + 1] = r;
                    if (r == 0.0) {
                        d[i + 1] -= p;
                        e[m] = 0.0;
                        break;
                    }
                    s = f / r;
                    c = g / r;
                    g = d[i + 1] - p;
                    r = (d[i] - g) * s + 2.0 * c * b;
                    p = s * r;
                    d[i + 1] = g + p;
                    g = c * r - b;

                    double* __restrict col_i = &zt[static_cast<std::size_t>(i) * n];
                    double* __restrict col_ip1 = &zt[static_cast<std::size_t>(i + 1) * n];
                    #pragma omp simd
                    for (int k = 0; k < ni; ++k) {
                        const double v0 = col_i[k];
                        const double v1 = col_ip1[k];
                        col_ip1[k] = s * v0 + c * v1;
                        col_i[k] = c * v0 - s * v1;
                    }
                }
                if (r == 0.0 && i >= l) continue;
                d[l] -= p;
                e[l] = g;
                e[m] = 0.0;
            }
        } while (m != l);
    }

    // 3. Sort descending and canonicalize eigenvector signs.
    std::vector<std::size_t> order(n);
    std::iota(order.begin(), order.end(), std::size_t{0});
    std::sort(order.begin(), order.end(), [&](std::size_t a, std::size_t b) { return d[a] > d[b]; });

    for (std::size_t j = 0; j < n; ++j) {
        const std::size_t src_col = order[j];
        evals_desc[j] = std::max(d[src_col], 0.0);
        const double* col_ptr = &zt[src_col * n];
        std::size_t max_r = 0;
        double max_abs = 0.0;
        for (std::size_t r = 0; r < n; ++r) {
            if (std::abs(col_ptr[r]) > max_abs) {
                max_abs = std::abs(col_ptr[r]);
                max_r = r;
            }
        }
        const double sign = (col_ptr[max_r] < 0.0) ? -1.0 : 1.0;
        for (std::size_t r = 0; r < n; ++r) evecs_rowmajor[r * n + j] = sign * col_ptr[r];
    }
}

void cholesky_solve_spd(int n,
                        std::vector<double>& A,
                        const std::vector<double>& b,
                        std::vector<double>& x) {
    x.assign(n, 0.0);
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j <= i; ++j) {
            double sum = A[i * n + j];
            for (int k = 0; k < j; ++k) sum -= A[i * n + k] * A[j * n + k];
            if (i == j) A[i * n + i] = std::sqrt(std::max(sum, 1e-15));
            else A[i * n + j] = sum / A[j * n + j];
        }
    }
    for (int i = 0; i < n; ++i) {
        double sum = b[i];
        for (int k = 0; k < i; ++k) sum -= A[i * n + k] * x[k];
        x[i] = sum / A[i * n + i];
    }
    for (int i = n - 1; i >= 0; --i) {
        double sum = x[i];
        for (int k = i + 1; k < n; ++k) sum -= A[k * n + i] * x[k];
        x[i] = sum / A[i * n + i];
    }
}

void cholesky_invert_spd(int n,
                         const std::vector<double>& M_in,
                         std::vector<double>& inv_out) {
    inv_out.assign(n * n, 0.0);
    if (n == 0) return;
    std::vector<double> L = M_in;
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j <= i; ++j) {
            double sum = L[i * n + j];
            for (int k = 0; k < j; ++k) sum -= L[i * n + k] * L[j * n + k];
            if (i == j) L[i * n + i] = std::sqrt(std::max(sum, 1e-18));
            else L[i * n + j] = sum / L[j * n + j];
        }
    }
    std::vector<double> Linv(n * n, 0.0);
    for (int i = 0; i < n; ++i) {
        Linv[i * n + i] = 1.0 / L[i * n + i];
        for (int j = 0; j < i; ++j) {
            double sum = 0.0;
            for (int k = j; k < i; ++k) sum -= L[i * n + k] * Linv[k * n + j];
            Linv[i * n + j] = sum / L[i * n + i];
        }
    }
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j <= i; ++j) {
            double sum = 0.0;
            for (int k = i; k < n; ++k) sum += Linv[k * n + i] * Linv[k * n + j];
            inv_out[i * n + j] = sum;
            inv_out[j * n + i] = sum;
        }
    }
}

}  // namespace bandq::detail
