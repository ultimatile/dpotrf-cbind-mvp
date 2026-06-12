/*
 * dpotf2.c — unblocked (level-2) Cholesky factorization, port of LAPACK dpotf2.
 *
 * For Lower the j-th step subtracts the squared/cross dot products of row j's
 * already-computed entries; for Upper it does the column-wise transpose-dual.
 * The first non-positive (or NaN) pivot stops the factorization and reports the
 * 1-based index, exactly as LAPACK does, so the INFO contract matches.
 *
 * Ported from reference-LAPACK SRC/dpotf2.f (BSD-3-Clause). See THIRD_PARTY.md.
 */
#include "poc_lapack.h"
#include "poc_internal.h"
#include <math.h>

#define A(i, j) a[(size_t)(i) + (size_t)(j) * (size_t)lda]

int poc_dpotf2(char uplo, int n, double *a, int lda)
{
    char u;
    int info = poc_chol_validate(uplo, n, a, lda, &u);
    if (info != 0) return info;

    if (u == 'L') {
        /* A = L L^T : pivot uses row j to the left of the diagonal. */
        for (int j = 0; j < n; j++) {
            double ajj = A(j, j);
            for (int k = 0; k < j; k++) ajj -= A(j, k) * A(j, k);
            if (ajj <= 0.0 || isnan(ajj)) { A(j, j) = ajj; return j + 1; }
            ajj = sqrt(ajj);
            A(j, j) = ajj;
            for (int i = j + 1; i < n; i++) {
                double s = A(i, j);
                for (int k = 0; k < j; k++) s -= A(i, k) * A(j, k);
                A(i, j) = s / ajj;
            }
        }
    } else {
        /* A = U^T U : pivot uses column j above the diagonal. */
        for (int j = 0; j < n; j++) {
            double ajj = A(j, j);
            for (int k = 0; k < j; k++) ajj -= A(k, j) * A(k, j);
            if (ajj <= 0.0 || isnan(ajj)) { A(j, j) = ajj; return j + 1; }
            ajj = sqrt(ajj);
            A(j, j) = ajj;
            for (int i = j + 1; i < n; i++) {
                double s = A(j, i);
                for (int k = 0; k < j; k++) s -= A(k, j) * A(k, i);
                A(j, i) = s / ajj;
            }
        }
    }
    return 0;
}
