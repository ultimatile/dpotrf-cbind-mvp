/*
 * poc_lapack.h — public API for a self-contained pure-C port of LAPACK's
 * double-precision Cholesky factorization (dpotrf / dpotf2).
 *
 * Rationale: this is a teaching/POC port of reference-LAPACK. The factorization
 * is implemented in plain C with no Fortran or external BLAS linked, so the
 * library is dependency-free; correctness is validated separately against the
 * reference LAPACKE oracle in the test target.
 *
 * Conventions match LAPACK so results are directly comparable to the reference:
 *   - column-major storage: element (i,j) lives at a[i + (size_t)j*lda] (0-based).
 *   - only the triangle named by `uplo` is read and overwritten; the other
 *     triangle is left untouched.
 *   - the input matrix A is overwritten in place by its Cholesky factor.
 *   - INFO-style return: 0 success; k>0 means the leading minor of order k is
 *     not positive definite (1-based, as in LAPACK); <0 means the |info|-th
 *     argument was invalid (LAPACK calls XERBLA here; we return the code). A
 *     NULL `a` with n>0 returns -3 — a C-API addition Fortran LAPACK lacks.
 */
#ifndef POC_LAPACK_H
#define POC_LAPACK_H

#ifdef __cplusplus
extern "C" {
#endif

/*
 * poc_dpotf2 — unblocked (level-2) Cholesky factorization.
 *
 *   uplo  'U'/'u': factor A = U^T U, U stored in the upper triangle.
 *         'L'/'l': factor A = L L^T, L stored in the lower triangle.
 *   n     order of A (n >= 0).
 *   a     column-major matrix, overwritten by the factor. May be NULL when
 *         n == 0 (empty matrix, unused); n > 0 requires storage (else INFO -3).
 *   lda   leading dimension, lda >= max(1, n).
 *
 * Returns 0 on success, k>0 on a non-positive-definite leading minor of order k,
 * or a negative argument index on invalid input.
 */
int poc_dpotf2(char uplo, int n, double *a, int lda);

/*
 * poc_dpotrf — blocked Cholesky factorization (right-looking).
 *
 * Same contract as poc_dpotf2, plus a caller-supplied block size `nb`. When
 * nb <= 1 or nb >= n the routine falls back to the unblocked poc_dpotf2.
 * Diagonal blocks are factored by poc_dpotf2; trailing blocks are updated with
 * the in-tree naive BLAS-3 kernels (see src/blas3.h).
 *
 * `nb` is an MVP tuning knob, not a stable auto-selected parameter; LAPACK's
 * ILAENV-style selection is intentionally out of scope.
 */
int poc_dpotrf(char uplo, int n, double *a, int lda, int nb);

#ifdef __cplusplus
}
#endif

#endif /* POC_LAPACK_H */
