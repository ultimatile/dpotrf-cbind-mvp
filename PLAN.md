# Implementation Plan — dpotrf reference-LAPACK → pure-C port (MVP)

Status: **approved** (codex-plan-review: *approve with conditions*; conditions folded in below).
Branch: `feat/dpotrf-cbind-mvp`. Recorded locally (no GitHub remote for this POC).

## Goal / deliverable

Port reference-LAPACK `dpotf2` (unblocked) and `dpotrf` (blocked) to **self-contained pure C
(no Fortran linked)**. Both `Upper` and `Lower`, column-major. The BLAS-3 trailing updates
(`dsyrk`/`dgemm`/`dtrsm` equivalents) are implemented as **naive pure-C kernels** so the library
is dependency-free. Correctness is validated against the reference `LAPACKE_dpotrf` oracle (the
oracle is linked only by the test target, never by the library).

## Scope decisions (settled with user)

- Mode: **pure-C port (translation)**, not an FFI binding.
- Depth: **blocked `dpotrf`** on top of unblocked `dpotf2`; diagonal blocks factored by the
  unblocked `dpotf2` (the classic right-looking blocked Cholesky), **not** the recursive
  `dpotrf2` of reference-LAPACK. Equivalence verified numerically against the oracle (≤7.1e-15).
- Storage: **Upper and Lower**, **column-major**.
- BLAS-3: **self-contained naive triple-loop kernels** (no external BLAS / no Fortran).
- `nb` (block size): **caller-supplied MVP knob**, default 32. ILAENV-style auto-selection is
  out of scope (deferred). It is NOT positioned as a stable public tuning API.

## File layout (changes checklist)

```
poc-dpotrf/
  Makefile                 # build static lib + test; test target links -llapacke (oracle) only
  README.md                # porting approach, algorithm, build/run, scope & deviations
  include/poc_lapack.h     # public C API + doc comments
  src/dpotf2.c             # unblocked Cholesky (U/L)
  src/dpotrf.c             # blocked driver (U/L); diagonal block via poc_dpotf2
  src/blas3.c, src/blas3.h # naive dsyrk/dgemm/dtrsm kernels used by dpotrf.c
  test/test_dpotrf.c       # validation harness vs LAPACKE_dpotrf oracle
```

## Public API

```c
/* Cholesky factorization of an n-by-n real SPD matrix A, column-major, leading dim lda.
 *   uplo 'U'/'u': A = U^T U, factor stored in the upper triangle.
 *   uplo 'L'/'l': A = L L^T, factor stored in the lower triangle.
 * Returns: 0 success;
 *          k>0  the leading minor of order k is not positive definite (1-based, LAPACK-compatible);
 *          <0   the |info|-th argument is invalid.
 * The non-referenced triangle of A is left untouched. A is overwritten in place. */
int poc_dpotf2(char uplo, int n, double *a, int lda);                 /* unblocked */
int poc_dpotrf(char uplo, int n, double *a, int lda, int nb);         /* blocked; nb<=1||nb>=n -> poc_dpotf2 */
```

Argument validation (before any compute), returning negative info instead of calling XERBLA:
`uplo ∉ {U,u,L,l} → -1`, `n < 0 → -2`, `lda < max(1,n) → -4`. After validation, **normalize**
`uplo = toupper(uplo)` and dispatch on `'U'/'L'` (condition F1: a literal `if(=='L') else /*U*/`
would misroute lowercase `'l'` to the Upper path).

## Algorithm (verified against oracle in /tmp scratch, ≤7.1e-15 on referenced triangle)

- **dpotf2 Lower**: for j=0..n-1: `ajj = A(j,j) - Σ_{k<j} A(j,k)²`; if `!(ajj>0) || isnan(ajj)`
  → store ajj, return `j+1` (1-based) immediately; else `A(j,j)=√ajj`; for i>j:
  `A(i,j) = (A(i,j) - Σ_{k<j} A(i,k)A(j,k)) / ajj`.
- **dpotf2 Upper**: column-wise transpose-symmetric version (`Σ_{k<j} A(k,j)²`; update `A(j,i)`).
- **dpotrf blocked (right-looking)**: step j over 0,nb,2nb,…; `jb=min(nb,n-j)`:
  - Lower: `dsyrk` diagonal update `A(j..,j..) -= A(j..,0:j)·A(j..,0:j)^T`; factor diagonal via
    `poc_dpotf2('L',jb,…)`; if trailing rows exist, `dgemm` `A(j+jb..,j..) -= A(j+jb..,0:j)·A(j..,0:j)^T`
    then `dtrsm` Right-Lower-Transpose solve `X·L11^T = B`.
  - Upper: `dsyrk` `A(j..,j..) -= A(0:j,j..)^T·A(0:j,j..)`; factor via `poc_dpotf2('U',jb,…)`; if
    trailing cols exist, `dgemm` `A(j..,j+jb..) -= A(0:j,j..)^T·A(0:j,j+jb..)` then `dtrsm`
    Left-Upper-Transpose solve `U11^T·X = B`.
  - INFO propagation: `global = local_1based + j_0based` (== LAPACK `INFO + J - 1`). Verified at a
    non-first block (n=40,nb=8, bad pivot at column 20 → INFO=21).

## Test plan (strengthened per codex conditions)

Oracle: `LAPACKE_dpotrf(LAPACK_COL_MAJOR, …)` (Homebrew netlib lapack, deterministic).
Tolerances: factor-vs-oracle (referenced triangle) max abs diff `< 1e-11`; reconstruction
relative residual `< 1e-10` (observed margins ≥4 orders).

- **Success grid**: uplo ∈ **{L,l,U,u}** × n ∈ **{0,1,2,3,7,16,17,31,32,33,63,64,65}** × **lda > n**
  (e.g. n+3, to catch column-major indexing bugs). SPD fixture `A = MᵀM + n·I` (provably SPD).
  Assert: (1) `poc` factor matches oracle factor on the referenced triangle `< 1e-11`;
  (2) reconstruction relative residual `< 1e-10`; (3) INFO == 0.
- **Storage-triangle contract (F3)**: initialize the **non-referenced** triangle with NaN/sentinel
  and assert it is **unchanged** after the call (catches reads/writes of the wrong triangle that
  symmetric fixtures would mask). The factor-vs-oracle comparison (not reconstruction residual) is
  the element-wise check that catches transpose/layout bugs.
- **Block-driving (F4)**: vary `nb ∈ {1,2,8,16,32}` and assert `poc_dpotrf` agrees with both the
  oracle and `poc_dpotf2` (cross-API sibling consistency) across block sizes. NOTE: because the
  blocked and unblocked paths produce identical output, this checks numerical correctness for each
  `nb` but does NOT prove the blocked path actually executed — an implementation that ignored `nb`
  and always fell back to unblocked would still pass. Proving `1 < nb < n` drives the blocked path
  needs white-box instrumentation; see Deferred items.
- **Trailing-block failure (F2)**: for **both** L and U, identity matrix with a deep negative
  diagonal (n=40, A(k,k)=-1, k=20, small nb) → assert `poc` INFO == oracle INFO == `k+1`.
- **Non-SPD small**: `[[1,2],[2,1]]` (eigenvalues 3,-1) → INFO==2 == oracle, both uplo.
- **API edges (F5)**: `n=0` with lda=1 → 0 (success, empty); `n=0` with lda=0 → -4; `uplo='X'` → -1;
  `n<0` → -2; `NULL a` with n>0 → -3; `n=0` with `NULL a` → 0 (empty, a unused); `lda<max(1,n)` → -4;
  lowercase `l`/`u` exercised in the success grid.

## Implementation guards (assertions, not comments)

- `uplo` normalization centralized in one helper; dispatch only on `'U'/'L'`.
- Non-referenced triangle never written (enforced by the NaN-poison test).
- INFO 0/1-based conversion centralized in the blocked driver (`local + j`).
- A overwritten in place; tests keep an original copy for residual checks.

## Derivations (compressed; full numerical check in scratch)

- **D2 Lower**: `A=LLᵀ ⇒ A(j,j)=Σ_{k≤j}L(j,k)² ⇒ L(j,j)=√(A(j,j)-Σ_{k<j}L(j,k)²)`; for i>j,
  `A(i,j)=Σ_{k≤j}L(i,k)L(j,k) ⇒ L(i,j)=(A(i,j)-Σ_{k<j}L(i,k)L(j,k))/L(j,j)`. Upper is transpose-dual.
- **D1**: Fortran 1-based col-major `a(i+(j-1)·lda)` and C 0-based `a[(i-1)+(j-1)·lda]` are the same
  byte offset → identical storage; loop bodies are the index-shifted same recurrence.
- **D3**: the Cholesky factor of an SPD matrix is unique (positive diagonal) ⇒ the blocked partition
  (diagonal factor + trsm/syrk trailing update) yields the same factor as unblocked. Numerically ≤7.1e-15.
- **D4**: `MᵀM + nI` has eigenvalues ≥ n > 0 ⇒ SPD (factor exists). `[[1,2],[2,1]]` has leading
  minor of order 2 = -3 < 0 ⇒ not PD; failure at pivot 2 ⇒ INFO=2.

## Inconclusive / Deferred items (discovery contract for Phase 2)

- deferred — separate `src/blas3.c` kernels (`dsyrk/dgemm/dtrsm`) are NOT yet verified in isolation;
  the scratch validated the **fused** inline loops. reason: production modularizes them.
  resolution-point: at implement time, cross-check the modular kernels reproduce the fused-scratch
  result and the oracle on the same grid (a kernel-level unit assertion, not just end-to-end).
  expected branches: if modular kernels match oracle → continue per plan; if they diverge →
  the modularization introduced a side/trans/layout bug → fix kernel, do not touch the driver logic.
- deferred — `nb` auto-selection (ILAENV equivalent). reason: MVP uses a fixed caller-supplied nb.
  resolution-point: performance/tuning phase.
- deferred — high-performance BLAS-3 (cache blocking / SIMD / external BLAS link). reason: MVP
  prioritizes correctness with naive kernels. resolution-point: benchmarking phase.
- deferred — recursive `dpotrf2` structure port. reason: diagonal block uses unblocked dpotf2;
  equivalence verified. resolution-point: only if exact structural reproduction is required.
- deferred — observable proof that `1 < nb < n` drives the blocked path. reason: blocked and
  unblocked produce identical output, so no black-box test can distinguish them; an `nb`-ignoring
  fallback would pass the numerical suite. A faithful check needs white-box instrumentation (a
  test-only counter/hook in the blocked loop), which the MVP does not add to keep the shipped
  library free of test state. resolution-point: when mutation-coverage of the `nb` contract is
  required, add a `#ifdef`-guarded blocked-step counter and assert it in the nb sweep.

Intentional deviations (NOT inconclusive): negative-INFO instead of XERBLA stop; tolerance match
(not bit-exact) with the oracle because the summation order differs from DDOT/DGEMV.

**Inconclusive items that could trigger a re-plan: none identified** — every algorithm fact is
numerically verified against the LAPACKE oracle (both uplo, blocked + unblocked, boundary sizes,
trailing-block failure, INFO propagation).
```
