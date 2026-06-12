/*
 * poc_internal.h — shared internal helpers for the Cholesky routines.
 *
 * Centralizes argument validation and `uplo` normalization in one place so the
 * lowercase forms ('l'/'u') cannot misroute to the wrong triangle: a literal
 * "if (uplo == 'L') ... else (assume Upper)" dispatch would silently send 'l'
 * down the Upper path. Validate first, normalize to uppercase, then dispatch.
 */
#ifndef POC_INTERNAL_H
#define POC_INTERNAL_H

#include <ctype.h>
#include <stddef.h>

/*
 * Validate the arguments common to the Cholesky entry points and produce the
 * normalized uplo. On success returns 0 and writes 'U' or 'L' to *uplo_norm.
 * On failure returns the negative LAPACK-style argument index:
 *   -1 invalid uplo, -2 invalid n, -3 NULL a with n > 0, -4 invalid lda.
 * Argument positions match dpotf2/dpotrf: uplo(1), n(2), a(3), lda(4). The -3
 * NULL check is a C-API addition (Fortran LAPACK has no nullable A) so callers
 * get a defined INFO instead of a dereference crash.
 */
static inline int poc_chol_validate(char uplo, int n, const double *a, int lda,
                                    char *uplo_norm)
{
    char u = (char)toupper((unsigned char)uplo);
    if (u != 'U' && u != 'L') return -1;
    if (n < 0) return -2;
    if (n > 0 && a == NULL) return -3;
    if (lda < (n > 1 ? n : 1)) return -4;
    *uplo_norm = u;
    return 0;
}

#endif /* POC_INTERNAL_H */
