/*
 * blas3.h — minimal in-tree BLAS-3 kernels used by the blocked Cholesky.
 *
 * These are naive triple-loop reference implementations (no cache blocking, no
 * SIMD, no threading): the goal is a self-contained, obviously-correct port,
 * not performance. Argument conventions follow BLAS (column-major, char flags)
 * so each kernel can be checked element-for-element against cblas in the tests.
 * Only the parameter combinations exercised by poc_dpotrf are relied upon, but
 * the kernels implement the general flags for testability.
 */
#ifndef POC_BLAS3_H
#define POC_BLAS3_H

#include <stddef.h>

/*
 * C := alpha*op(A)*op(B) + beta*C, with op(X)=X for 'N'/'n' and X^T for 'T'/'t'.
 * op(A) is m-by-k, op(B) is k-by-n, C is m-by-n. All column-major.
 */
void poc_dgemm(char transa, char transb, int m, int n, int k, double alpha,
               const double *A, int lda, const double *B, int ldb,
               double beta, double *C, int ldc);

/*
 * Symmetric rank-k update of the `uplo` triangle of C (n-by-n):
 *   trans 'N': C := alpha*A*A^T + beta*C, A is n-by-k.
 *   trans 'T': C := alpha*A^T*A + beta*C, A is k-by-n.
 * Only the referenced triangle of C is written.
 */
void poc_dsyrk(char uplo, char trans, int n, int k, double alpha,
               const double *A, int lda, double beta, double *C, int ldc);

/*
 * Triangular solve, B (m-by-n) overwritten by the solution X:
 *   side 'L': solve op(A)*X = alpha*B, A is m-by-m.
 *   side 'R': solve X*op(A) = alpha*B, A is n-by-n.
 * `uplo` selects the referenced triangle of A, `transa` selects op, `diag` 'U'
 * treats A as unit-triangular (diagonal not read), 'N' as non-unit.
 */
void poc_dtrsm(char side, char uplo, char transa, char diag, int m, int n,
               double alpha, const double *A, int lda, double *B, int ldb);

#endif /* POC_BLAS3_H */
