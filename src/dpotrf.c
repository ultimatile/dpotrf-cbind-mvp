/*
 * dpotrf.c — blocked (right-looking) Cholesky factorization, port of LAPACK
 * dpotrf's structure. Each block step factors the jb-by-jb diagonal block with
 * the unblocked poc_dpotf2, then propagates the factor into the trailing block
 * via the in-tree BLAS-3 kernels.
 *
 * This uses the unblocked dpotf2 for the diagonal block rather than LAPACK's
 * recursive dpotrf2; the two give the same factor for an SPD matrix because the
 * Cholesky factor with positive diagonal is unique. Block size `nb` is a caller
 * knob; nb <= 1 or nb >= n delegates to the unblocked routine.
 *
 * Ported from reference-LAPACK SRC/dpotrf.f (BSD-3-Clause). See THIRD_PARTY.md.
 */
#include "poc_lapack.h"
#include "poc_internal.h"
#include "blas3.h"

#define A(i, j) a[(size_t)(i) + (size_t)(j) * (size_t)lda]

int poc_dpotrf(char uplo, int n, double *a, int lda, int nb)
{
    char u;
    int info = poc_chol_validate(uplo, n, a, lda, &u);
    if (info != 0) return info;

    if (nb <= 1 || nb >= n) return poc_dpotf2(u, n, a, lda);

    if (u == 'L') {
        for (int j = 0; j < n; j += nb) {
            int jb = (nb < n - j) ? nb : n - j;
            /* update and factor the diagonal block */
            poc_dsyrk('L', 'N', jb, j, -1.0, &A(j, 0), lda, 1.0, &A(j, j), lda);
            int li = poc_dpotf2('L', jb, &A(j, j), lda);
            if (li != 0) return li + j; /* local 1-based + 0-based block start */
            int m = n - j - jb;
            if (m > 0) {
                /* update the trailing block-column and solve against L11^T */
                poc_dgemm('N', 'T', m, jb, j, -1.0, &A(j + jb, 0), lda,
                          &A(j, 0), lda, 1.0, &A(j + jb, j), lda);
                poc_dtrsm('R', 'L', 'T', 'N', m, jb, 1.0, &A(j, j), lda,
                          &A(j + jb, j), lda);
            }
        }
    } else {
        for (int j = 0; j < n; j += nb) {
            int jb = (nb < n - j) ? nb : n - j;
            poc_dsyrk('U', 'T', jb, j, -1.0, &A(0, j), lda, 1.0, &A(j, j), lda);
            int li = poc_dpotf2('U', jb, &A(j, j), lda);
            if (li != 0) return li + j;
            int ncol = n - j - jb;
            if (ncol > 0) {
                /* update the trailing block-row and solve against U11^T */
                poc_dgemm('T', 'N', jb, ncol, j, -1.0, &A(0, j), lda,
                          &A(0, j + jb), lda, 1.0, &A(j, j + jb), lda);
                poc_dtrsm('L', 'U', 'T', 'N', jb, ncol, 1.0, &A(j, j), lda,
                          &A(j, j + jb), lda);
            }
        }
    }
    return 0;
}
