# poc-dpotrf

A small, self-contained **pure-C port of LAPACK's double-precision Cholesky
factorization** (`dpotrf` / `dpotf2`), built as a demo of porting reference
Fortran LAPACK to C.

The library links **no Fortran and no external BLAS** — the BLAS-3 trailing
updates are naive in-tree kernels — so it is dependency-free. Correctness is
validated against the reference `LAPACKE_dpotrf` (and the kernels against cblas),
which are linked **only by the test target**.

## API

```c
#include "poc_lapack.h"

int poc_dpotf2(char uplo, int n, double *a, int lda);            /* unblocked */
int poc_dpotrf(char uplo, int n, double *a, int lda, int nb);    /* blocked  */
```

- `uplo` — `'U'`/`'u'` factors `A = UᵀU` (upper triangle); `'L'`/`'l'` factors
  `A = LLᵀ` (lower triangle). Lowercase is accepted and normalized.
- Storage is **column-major**: element `(i,j)` is `a[i + (size_t)j*lda]`.
- `A` is overwritten in place by its factor; the non-referenced triangle is left
  untouched.
- Return value follows LAPACK's `INFO`: `0` success; `k>0` means the leading
  minor of order `k` is not positive definite (1-based); `<0` means the
  `|info|`-th argument is invalid.
- `nb` is the block size for `poc_dpotrf`; `nb <= 1` or `nb >= n` falls back to
  the unblocked routine.

## Build & test

```sh
make            # build libpocchol.a (no Fortran/BLAS dependency)
make test       # build and run the validation harness vs LAPACKE + cblas
```

The test paths assume Homebrew `lapack` and `openblas`; override
`LAPACK_PREFIX` / `OPENBLAS_PREFIX` if they live elsewhere.

## Algorithm

`dpotf2` is the unblocked level-2 factorization (per-column dot-product
elimination). `dpotrf` is the right-looking blocked driver: for each `nb`-wide
panel it updates and factors the diagonal block (via `dpotf2`), then propagates
the factor into the trailing block with `dsyrk` / `dgemm` / `dtrsm`. The block
recurrence is mathematically identical to the unblocked one because the Cholesky
factor of an SPD matrix is unique.

## Scope (MVP)

In scope: both triangles, column-major, blocked + unblocked, argument
validation, oracle-validated tests across sizes/leading-dimensions/block-sizes.

Out of scope (deferred): high-performance kernels (cache blocking, SIMD,
threading, external BLAS), LAPACK's `ILAENV` block-size auto-selection (`nb` is a
caller knob here), and the recursive `dpotrf2` diagonal-block variant.

Intentional deviations from reference LAPACK: invalid arguments return a negative
`INFO` instead of calling `XERBLA`; results match the reference to floating-point
tolerance rather than bit-for-bit (the summation order differs from the BLAS).

## Attribution

This is a derivative work ported from reference LAPACK (BSD-3-Clause). See
[`THIRD_PARTY.md`](THIRD_PARTY.md) for the upstream copyright, source files, and
license text.
