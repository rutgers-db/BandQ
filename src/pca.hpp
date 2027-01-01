#pragma once

#include <cstddef>
#include <vector>

namespace bandq::detail {

// Householder tridiagonalization + Wilkinson-shifted implicit QL eigensolver
// on symmetric `n x n` row-major matrix `a_sym`.
// Outputs eigenvalues sorted descending, and eigenvectors as columns of `evecs_rowmajor`
// (`evecs_rowmajor[row * n + col]`).
void symmetric_eigen_desc(std::size_t n,
                          const std::vector<double>& a_sym,
                          std::vector<double>& evals_desc,
                          std::vector<double>& evecs_rowmajor,
                          int num_threads);

// Small symmetric positive-definite Cholesky linear solver (`A x = b`, overwrites `A`)
// and inverse (`inv_out = M_in^{-1}`).
void cholesky_solve_spd(int n,
                        std::vector<double>& A,
                        const std::vector<double>& b,
                        std::vector<double>& x);

void cholesky_invert_spd(int n,
                         const std::vector<double>& M_in,
                         std::vector<double>& inv_out);

}  // namespace bandq::detail
