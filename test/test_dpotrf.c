/*
 * test_dpotrf.c — validation harness for the pure-C Cholesky port.
 *
 * Two independent oracles, both linked only by this test (never by the library):
 *   - cblas (OpenBLAS) validates the in-tree BLAS-3 kernels element-for-element,
 *     so a kernel bug is caught directly, not only end-to-end.
 *   - LAPACKE_dpotrf validates the factorization itself.
 *
 * The factor is compared against the oracle factor on the referenced triangle
 * (not merely via a symmetric reconstruction residual), which is what exposes a
 * transpose/layout bug. The non-referenced triangle is poisoned with NaN and
 * asserted unchanged, so reading/writing the wrong triangle cannot slip through.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <cblas.h>
#include <lapacke.h>

#include "poc_lapack.h"
#include "blas3.h"

#define AT(M, i, j, ld) ((M)[(size_t)(i) + (size_t)(j) * (size_t)(ld)])

static int g_fail = 0;
#define CHECK(cond, ...) do { if (!(cond)) { g_fail++; printf("  FAIL: "); printf(__VA_ARGS__); printf("\n"); } } while (0)

/* allocation wrappers: a NULL here would otherwise segfault and hide the real
 * test outcome, so fail loudly and deterministically instead. */
static void *xmalloc(size_t n) {
    void *p = malloc(n);
    if (!p) { fprintf(stderr, "FATAL: allocation failed (%zu bytes)\n", n); exit(2); }
    return p;
}
static void *xcalloc(size_t n, size_t sz) {
    void *p = calloc(n, sz);
    if (!p) { fprintf(stderr, "FATAL: allocation failed (%zu x %zu bytes)\n", n, sz); exit(2); }
    return p;
}

/* deterministic LCG in [-0.5, 0.5) */
static double rnd(unsigned *s) {
    *s = *s * 1664525u + 1013904223u;
    return (double)(*s >> 8) / (double)(1u << 24) - 0.5;
}

static enum CBLAS_TRANSPOSE cbt(char c) { return (c == 'N' || c == 'n') ? CblasNoTrans : CblasTrans; }
static enum CBLAS_UPLO cbu(char c) { return (c == 'L' || c == 'l') ? CblasLower : CblasUpper; }
static enum CBLAS_SIDE cbs(char c) { return (c == 'L' || c == 'l') ? CblasLeft : CblasRight; }
static enum CBLAS_DIAG cbd(char c) { return (c == 'U' || c == 'u') ? CblasUnit : CblasNonUnit; }

static double maxdiff(const double *x, const double *y, size_t n) {
    double mx = 0.0;
    for (size_t i = 0; i < n; i++) { double d = fabs(x[i] - y[i]); if (d > mx) mx = d; }
    return mx;
}

/* SPD fixture A = M^T M + n*I, both triangles filled (eigenvalues >= n > 0). */
static void fill_spd(double *a, int n, int lda, unsigned seed) {
    int ld = lda;
    double *M = xcalloc((size_t)ld * (n > 0 ? n : 1), sizeof(double));
    unsigned s = seed;
    for (int j = 0; j < n; j++)
        for (int i = 0; i < n; i++)
            AT(M, i, j, ld) = rnd(&s);
    for (int i = 0; i < n; i++)
        for (int j = 0; j < n; j++) {
            double v = 0.0;
            for (int k = 0; k < n; k++) v += AT(M, k, i, ld) * AT(M, k, j, ld);
            AT(a, i, j, ld) = v + (i == j ? (double)n : 0.0);
        }
    free(M);
}

/* ---------- Section A: BLAS-3 kernels vs cblas ---------- */
static void test_kernels(void) {
    printf("[A] BLAS-3 kernels vs cblas\n");
    unsigned s = 7u;
    const double tol = 1e-11;

    /* dgemm: all four trans combinations */
    char tcombo[4][2] = {{'N','N'},{'N','T'},{'T','N'},{'T','T'}};
    for (int c = 0; c < 4; c++) {
        int m = 5, n = 4, k = 3, lda = (tcombo[c][0]=='N'?m:k)+1, ldb = (tcombo[c][1]=='N'?k:n)+1, ldc = m + 1;
        double *A = xcalloc((size_t)lda*8, sizeof(double));
        double *B = xcalloc((size_t)ldb*8, sizeof(double));
        double *C1 = xcalloc((size_t)ldc*8, sizeof(double));
        double *C2 = xcalloc((size_t)ldc*8, sizeof(double));
        for (size_t i = 0; i < (size_t)lda*8; i++) A[i] = rnd(&s);
        for (size_t i = 0; i < (size_t)ldb*8; i++) B[i] = rnd(&s);
        for (size_t i = 0; i < (size_t)ldc*8; i++) C1[i] = C2[i] = rnd(&s);
        poc_dgemm(tcombo[c][0], tcombo[c][1], m, n, k, -1.0, A, lda, B, ldb, 1.0, C1, ldc);
        cblas_dgemm(CblasColMajor, cbt(tcombo[c][0]), cbt(tcombo[c][1]), m, n, k, -1.0, A, lda, B, ldb, 1.0, C2, ldc);
        CHECK(maxdiff(C1, C2, (size_t)ldc*8) < tol, "dgemm %c%c diff", tcombo[c][0], tcombo[c][1]);
        free(A); free(B); free(C1); free(C2);
    }

    /* dsyrk: uplo x trans */
    char us[2] = {'L','U'}, ts[2] = {'N','T'};
    for (int ui = 0; ui < 2; ui++) for (int ti = 0; ti < 2; ti++) {
        int n = 5, k = 3, lda = (ts[ti]=='N'?n:k)+1, ldc = n + 1;
        double *A = xcalloc((size_t)lda*8, sizeof(double));
        double *C1 = xcalloc((size_t)ldc*8, sizeof(double));
        double *C2 = xcalloc((size_t)ldc*8, sizeof(double));
        for (size_t i = 0; i < (size_t)lda*8; i++) A[i] = rnd(&s);
        for (size_t i = 0; i < (size_t)ldc*8; i++) C1[i] = C2[i] = rnd(&s);
        poc_dsyrk(us[ui], ts[ti], n, k, -1.0, A, lda, 1.0, C1, ldc);
        cblas_dsyrk(CblasColMajor, cbu(us[ui]), cbt(ts[ti]), n, k, -1.0, A, lda, 1.0, C2, ldc);
        /* compare only the referenced triangle */
        double mx = 0.0;
        for (int j = 0; j < n; j++) for (int i = 0; i < n; i++) {
            int ref = (us[ui]=='L') ? (i >= j) : (i <= j);
            if (ref) { double d = fabs(AT(C1,i,j,ldc) - AT(C2,i,j,ldc)); if (d > mx) mx = d; }
        }
        CHECK(mx < tol, "dsyrk %c%c diff %.2e", us[ui], ts[ti], mx);
        free(A); free(C1); free(C2);
    }

    /* dtrsm: the two combos used by dpotrf plus extras */
    char combos[4][4] = {{'R','L','T','N'},{'L','U','T','N'},{'L','L','N','N'},{'R','U','N','N'}};
    for (int c = 0; c < 4; c++) {
        char side=combos[c][0], uplo=combos[c][1], tra=combos[c][2], diag=combos[c][3];
        int m = 5, n = 4;
        int ka = (side=='L') ? m : n, lda = ka + 1, ldb = m + 1;
        double *A = xcalloc((size_t)lda*(ka+1), sizeof(double));
        double *B1 = xcalloc((size_t)ldb*8, sizeof(double));
        double *B2 = xcalloc((size_t)ldb*8, sizeof(double));
        /* diagonally dominant triangular A so the solve is well-conditioned */
        for (int j = 0; j < ka; j++) for (int i = 0; i < ka; i++) AT(A,i,j,lda) = rnd(&s);
        for (int i = 0; i < ka; i++) AT(A,i,i,lda) = 4.0 + (double)i * 0.1;
        for (size_t i = 0; i < (size_t)ldb*8; i++) B1[i] = B2[i] = rnd(&s);
        poc_dtrsm(side, uplo, tra, diag, m, n, -0.5, A, lda, B1, ldb);
        cblas_dtrsm(CblasColMajor, cbs(side), cbu(uplo), cbt(tra), cbd(diag), m, n, -0.5, A, lda, B2, ldb);
        double mx = 0.0;
        for (int j = 0; j < n; j++) for (int i = 0; i < m; i++) {
            double d = fabs(AT(B1,i,j,ldb) - AT(B2,i,j,ldb)); if (d > mx) mx = d;
        }
        CHECK(mx < 1e-9, "dtrsm %c%c%c%c diff %.2e", side, uplo, tra, diag, mx);
        free(A); free(B1); free(B2);
    }
}

/* reconstruct A from the stored factor and return max abs residual vs orig */
static double recon_resid(char uplo, const double *fac, const double *orig, int n, int lda) {
    double mx = 0.0;
    int lower = (uplo == 'L' || uplo == 'l');
    for (int i = 0; i < n; i++) for (int j = 0; j < n; j++) {
        int ref = lower ? (i >= j) : (i <= j);
        if (!ref) continue;
        double s = 0.0;
        if (lower) { for (int k = 0; k <= j; k++) s += AT(fac,i,k,lda) * AT(fac,j,k,lda); }
        else       { for (int k = 0; k <= i; k++) s += AT(fac,k,i,lda) * AT(fac,k,j,lda); }
        double d = fabs(s - AT(orig,i,j,lda)); if (d > mx) mx = d;
    }
    return mx;
}

/* ---------- Section B: success grid vs LAPACKE + triangle contract ---------- */
static void test_success_grid(void) {
    printf("[B] success grid vs LAPACKE (+ NaN triangle contract)\n");
    char uplos[4] = {'L','l','U','u'};
    int sizes[] = {0,1,2,3,7,16,17,31,32,33,63,64,65};
    double maxfac = 0.0, maxres = 0.0;
    for (int ui = 0; ui < 4; ui++) {
        char uplo = uplos[ui];
        int lower = (uplo == 'L' || uplo == 'l');
        for (size_t si = 0; si < sizeof(sizes)/sizeof(sizes[0]); si++) {
            int n = sizes[si], lda = n + 3;
            size_t sz = (size_t)lda * (n > 0 ? n : 1);
            double *a0 = xcalloc(sz, sizeof(double));
            double *am = xmalloc(sz * sizeof(double));
            double *al = xmalloc(sz * sizeof(double));
            fill_spd(a0, n, lda, 12345u + (unsigned)si * 7u + (unsigned)ui);
            memcpy(am, a0, sz * sizeof(double));
            memcpy(al, a0, sz * sizeof(double));
            /* poison the non-referenced strict triangle of the poc copy */
            for (int j = 0; j < n; j++) for (int i = 0; i < n; i++) {
                int nonref = lower ? (i < j) : (i > j);
                if (nonref) AT(am,i,j,lda) = NAN;
            }
            int ip = poc_dpotrf(uplo, n, am, lda, 32);
            int il = LAPACKE_dpotrf(LAPACK_COL_MAJOR, lower ? 'L' : 'U', n, al, lda);
            CHECK(ip == 0 && il == 0, "n=%d uplo=%c INFO poc=%d ref=%d", n, uplo, ip, il);
            /* factor match on referenced triangle */
            double fac = 0.0;
            for (int j = 0; j < n; j++) for (int i = 0; i < n; i++) {
                int ref = lower ? (i >= j) : (i <= j);
                if (ref) { double d = fabs(AT(am,i,j,lda) - AT(al,i,j,lda)); if (d > fac) fac = d; }
            }
            CHECK(fac < 1e-11, "n=%d uplo=%c factor diff %.2e", n, uplo, fac);
            /* non-referenced triangle untouched (still NaN) */
            int poisoned_ok = 1;
            for (int j = 0; j < n; j++) for (int i = 0; i < n; i++) {
                int nonref = lower ? (i < j) : (i > j);
                if (nonref && !isnan(AT(am,i,j,lda))) poisoned_ok = 0;
            }
            CHECK(poisoned_ok, "n=%d uplo=%c non-referenced triangle was modified", n, uplo);
            double res = recon_resid(uplo, am, a0, n, lda);
            double scale = n > 0 ? (double)n : 1.0; /* ||A||_max ~ O(n) for this fixture */
            CHECK(res < 1e-10 * scale, "n=%d uplo=%c recon residual %.2e", n, uplo, res);
            if (fac > maxfac) maxfac = fac;
            if (res > maxres) maxres = res;
            free(a0); free(am); free(al);
        }
    }
    printf("  max factor diff %.2e, max recon residual %.2e\n", maxfac, maxres);
}

/* ---------- Section C: nb sweep + cross-API (dpotrf vs dpotf2 vs oracle) ----------
 * Checks numerical correctness across block sizes. It does NOT prove the blocked
 * path executed: blocked and unblocked produce identical output, so an nb-ignoring
 * fallback would also pass. Observable proof of nb-driven blocking is deferred
 * (would need a white-box hook); see PLAN.md Deferred items. */
static void test_nb_sweep(void) {
    printf("[C] nb sweep + cross-API consistency\n");
    int nbs[] = {1, 2, 8, 16, 32};
    int sizes[] = {7, 16, 33, 40};
    char uplos[2] = {'L','U'};
    for (int ui = 0; ui < 2; ui++) {
        char uplo = uplos[ui];
        int lower = (uplo == 'L');
        for (size_t si = 0; si < sizeof(sizes)/sizeof(sizes[0]); si++) {
            int n = sizes[si], lda = n + 1;
            size_t sz = (size_t)lda * n;
            double *a0 = xcalloc(sz, sizeof(double));
            fill_spd(a0, n, lda, 555u + (unsigned)si + (unsigned)ui * 13u);
            /* reference unblocked result via dpotf2 */
            double *ref = xmalloc(sz * sizeof(double));
            memcpy(ref, a0, sz * sizeof(double));
            int ref_info = poc_dpotf2(uplo, n, ref, lda);
            CHECK(ref_info == 0, "nb-sweep reference dpotf2 failed n=%d uplo=%c INFO=%d", n, uplo, ref_info);
            if (ref_info != 0) { free(a0); free(ref); continue; }
            for (size_t bi = 0; bi < sizeof(nbs)/sizeof(nbs[0]); bi++) {
                double *am = xmalloc(sz * sizeof(double));
                memcpy(am, a0, sz * sizeof(double));
                int info = poc_dpotrf(uplo, n, am, lda, nbs[bi]);
                CHECK(info == 0, "nb=%d n=%d uplo=%c INFO=%d", nbs[bi], n, uplo, info);
                double mx = 0.0;
                for (int j = 0; j < n; j++) for (int i = 0; i < n; i++) {
                    int rf = lower ? (i >= j) : (i <= j);
                    if (rf) { double d = fabs(AT(am,i,j,lda) - AT(ref,i,j,lda)); if (d > mx) mx = d; }
                }
                CHECK(mx < 1e-12, "nb=%d n=%d uplo=%c blocked vs unblocked diff %.2e", nbs[bi], n, uplo, mx);
                free(am);
            }
            free(a0); free(ref);
        }
    }
}

/* ---------- Section D: trailing-block failure, both uplo ---------- */
static void test_trailing_failure(void) {
    printf("[D] non-SPD failure inside a trailing block (L and U)\n");
    char uplos[2] = {'L','U'};
    for (int ui = 0; ui < 2; ui++) {
        char uplo = uplos[ui];
        int n = 40, lda = n, k = 20; /* identity with one deep negative pivot */
        size_t sz = (size_t)lda * n;
        double *am = xcalloc(sz, sizeof(double));
        double *al = xcalloc(sz, sizeof(double));
        for (int i = 0; i < n; i++) { AT(am,i,i,lda) = 1.0; AT(al,i,i,lda) = 1.0; }
        AT(am,k,k,lda) = -1.0; AT(al,k,k,lda) = -1.0;
        int ip = poc_dpotrf(uplo, n, am, lda, 8);
        int il = LAPACKE_dpotrf(LAPACK_COL_MAJOR, uplo, n, al, lda);
        CHECK(ip == il && ip == k + 1, "uplo=%c trailing INFO poc=%d ref=%d (expect %d)", uplo, ip, il, k + 1);
        free(am); free(al);
    }
}

/* ---------- Section E: small non-SPD ---------- */
static void test_non_spd(void) {
    printf("[E] small non-SPD matrix\n");
    char uplos[2] = {'L','U'};
    for (int ui = 0; ui < 2; ui++) {
        char uplo = uplos[ui];
        double am[4] = {1, 2, 2, 1}; /* [[1,2],[2,1]], eigenvalues 3,-1 */
        double al[4] = {1, 2, 2, 1};
        int ip = poc_dpotrf(uplo, 2, am, 2, 1);
        int il = LAPACKE_dpotrf(LAPACK_COL_MAJOR, uplo, 2, al, 2);
        CHECK(ip == il && ip == 2, "uplo=%c non-SPD INFO poc=%d ref=%d (expect 2)", uplo, ip, il);
    }
}

/* ---------- Section F: argument-error edges ---------- */
static void test_arg_edges(void) {
    printf("[F] argument validation edges\n");
    double dummy[4] = {1, 0, 0, 1};
    CHECK(poc_dpotf2('X', 2, dummy, 2) == -1, "bad uplo should be -1");
    CHECK(poc_dpotf2('L', -1, dummy, 2) == -2, "negative n should be -2");
    CHECK(poc_dpotf2('L', 2, dummy, 1) == -4, "lda<n should be -4");
    CHECK(poc_dpotrf('L', 2, dummy, 1, 1) == -4, "blocked lda<n should be -4");
    /* NULL matrix with n>0 returns -3 instead of dereferencing (C-API addition) */
    CHECK(poc_dpotf2('L', 2, NULL, 2) == -3, "NULL a with n>0 should be -3");
    CHECK(poc_dpotrf('L', 2, NULL, 2, 1) == -3, "blocked NULL a with n>0 should be -3");
    /* n=0 is a valid empty problem: lda>=1 succeeds (a unused), lda=0 fails */
    CHECK(poc_dpotf2('U', 0, dummy, 1) == 0, "n=0 lda=1 should be 0");
    CHECK(poc_dpotf2('U', 0, NULL, 1) == 0, "n=0 NULL a should be 0 (a unused)");
    CHECK(poc_dpotf2('U', 0, dummy, 0) == -4, "n=0 lda=0 should be -4");
}

int main(void) {
    test_kernels();
    test_success_grid();
    test_nb_sweep();
    test_trailing_failure();
    test_non_spd();
    test_arg_edges();
    printf("\n%s (%d failing checks)\n", g_fail ? "RESULT: FAIL" : "RESULT: PASS", g_fail);
    return g_fail ? 1 : 0;
}
