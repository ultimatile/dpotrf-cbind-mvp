/*
 * blas3.c — naive reference BLAS-3 kernels (see blas3.h for the contract).
 *
 * Correctness over speed: every kernel is a direct transcription of the defining
 * matrix equation. They are validated element-for-element against cblas in the
 * test target, which is what justifies trusting the blocked driver built on top.
 *
 * Reimplement the reference BLAS-3 kernels (dgemm/dsyrk/dtrsm) that LAPACK's
 * dpotrf calls; see THIRD_PARTY.md for upstream attribution.
 */
#include "blas3.h"

/* column-major element access, 0-based */
#define AT(M, i, j, ld) ((M)[(size_t)(i) + (size_t)(j) * (size_t)(ld)])

static int is_n(char c) { return c == 'N' || c == 'n'; }
static int is_lower(char c) { return c == 'L' || c == 'l'; }
static int is_left(char c) { return c == 'L' || c == 'l'; }
static int is_unit(char c) { return c == 'U' || c == 'u'; }

void poc_dgemm(char transa, char transb, int m, int n, int k, double alpha,
               const double *A, int lda, const double *B, int ldb,
               double beta, double *C, int ldc)
{
    int na = is_n(transa), nb = is_n(transb);
    for (int j = 0; j < n; j++) {
        for (int i = 0; i < m; i++) {
            double s = 0.0;
            for (int l = 0; l < k; l++) {
                double a = na ? AT(A, i, l, lda) : AT(A, l, i, lda);
                double b = nb ? AT(B, l, j, ldb) : AT(B, j, l, ldb);
                s += a * b;
            }
            AT(C, i, j, ldc) = alpha * s + beta * AT(C, i, j, ldc);
        }
    }
}

void poc_dsyrk(char uplo, char trans, int n, int k, double alpha,
               const double *A, int lda, double beta, double *C, int ldc)
{
    int lower = is_lower(uplo), na = is_n(trans);
    for (int j = 0; j < n; j++) {
        int istart = lower ? j : 0;
        int iend = lower ? n : (j + 1);
        for (int i = istart; i < iend; i++) {
            double s = 0.0;
            for (int l = 0; l < k; l++) {
                double a = na ? AT(A, i, l, lda) : AT(A, l, i, lda);
                double b = na ? AT(A, j, l, lda) : AT(A, l, j, lda);
                s += a * b;
            }
            AT(C, i, j, ldc) = alpha * s + beta * AT(C, i, j, ldc);
        }
    }
}

void poc_dtrsm(char side, char uplo, char transa, char diag, int m, int n,
               double alpha, const double *A, int lda, double *B, int ldb)
{
    int left = is_left(side), lower = is_lower(uplo);
    int trans = !is_n(transa), unit = is_unit(diag);

    if (alpha != 1.0)
        for (int j = 0; j < n; j++)
            for (int i = 0; i < m; i++)
                AT(B, i, j, ldb) *= alpha;

    if (left) {
        /* solve op(A) * X = B, A is m-by-m. The triangular shape of op(A)
         * fixes the substitution direction. */
        for (int j = 0; j < n; j++) {
            int down = (lower && !trans) || (!lower && trans); /* op(A) lower => forward */
            for (int t = 0; t < m; t++) {
                int i = down ? t : (m - 1 - t);
                double x = AT(B, i, j, ldb);
                if (down) {
                    for (int p = 0; p < i; p++)
                        x -= (trans ? AT(A, p, i, lda) : AT(A, i, p, lda)) * AT(B, p, j, ldb);
                } else {
                    for (int p = i + 1; p < m; p++)
                        x -= (trans ? AT(A, p, i, lda) : AT(A, i, p, lda)) * AT(B, p, j, ldb);
                }
                if (!unit) x /= AT(A, i, i, lda);
                AT(B, i, j, ldb) = x;
            }
        }
    } else {
        /* solve X * op(A) = B, A is n-by-n. */
        for (int i = 0; i < m; i++) {
            int fwd = (lower && trans) || (!lower && !trans); /* op(A) upper => columns ascending */
            for (int t = 0; t < n; t++) {
                int j = fwd ? t : (n - 1 - t);
                double x = AT(B, i, j, ldb);
                if (fwd) {
                    for (int p = 0; p < j; p++)
                        x -= AT(B, i, p, ldb) * (trans ? AT(A, j, p, lda) : AT(A, p, j, lda));
                } else {
                    for (int p = j + 1; p < n; p++)
                        x -= AT(B, i, p, ldb) * (trans ? AT(A, j, p, lda) : AT(A, p, j, lda));
                }
                if (!unit) x /= AT(A, j, j, lda);
                AT(B, i, j, ldb) = x;
            }
        }
    }
}
