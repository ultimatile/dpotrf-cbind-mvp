# Third-party attribution

This project is a derivative work: the Cholesky factorization routines in
`src/dpotf2.c` and `src/dpotrf.c` are a line-for-line **C port of the Fortran
algorithms** in reference LAPACK, and the BLAS-3 kernels in `src/blas3.c`
reimplement the reference BLAS operations those routines call.

## Reference LAPACK

- **Upstream project:** Reference-LAPACK (netlib LAPACK)
- **Source URL:** https://github.com/Reference-LAPACK/lapack
- **Ported source files:** `SRC/dpotf2.f` (unblocked) and `SRC/dpotrf.f` (the
  right-looking blocked driver); BLAS reference kernels `dgemm`/`dsyrk`/`dtrsm`.
  The recursive `SRC/dpotrf2.f` was intentionally not ported — diagonal blocks
  use the unblocked `dpotf2` (see the modifications below).
- **License:** modified BSD (BSD-3-Clause).
- **License compatibility:** BSD-3-Clause is permissive and compatible with use
  here; this attribution surface retains the upstream copyright notice, the
  list of conditions, and the disclaimer as the license requires.

### Notable modifications from upstream

- Translated from Fortran (column-major, 1-based) to C (column-major, 0-based).
- Diagonal blocks in the blocked driver are factored with the unblocked
  `dpotf2` rather than the recursive `dpotrf2`.
- Invalid arguments return a negative `INFO` instead of calling `XERBLA`.
- The BLAS-3 kernels are naive reference triple-loops, not optimized BLAS.

See `README.md` ("Intentional deviations") for the user-facing summary.

### Upstream license text (verbatim)

```
Copyright (c) 1992-2025 The University of Tennessee and The University
                        of Tennessee Research Foundation.  All rights
                        reserved.
Copyright (c) 2000-2025 The University of California Berkeley. All
                        rights reserved.
Copyright (c) 2006-2025 The University of Colorado Denver.  All rights
                        reserved.

$COPYRIGHT$

Additional copyrights may follow

$HEADER$

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions are
met:

- Redistributions of source code must retain the above copyright
  notice, this list of conditions and the following disclaimer.

- Redistributions in binary form must reproduce the above copyright
  notice, this list of conditions and the following disclaimer listed
  in this license in the documentation and/or other materials
  provided with the distribution.

- Neither the name of the copyright holders nor the names of its
  contributors may be used to endorse or promote products derived from
  this software without specific prior written permission.

The copyright holders provide no reassurances that the source code
provided does not infringe any patent, copyright, or any other
intellectual property rights of third parties.  The copyright holders
disclaim any liability to any recipient for claims brought against
recipient by any third party for infringement of that parties
intellectual property rights.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS
"AS IS" AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT
LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR
A PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT
OWNER OR CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL,
SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT
LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE,
DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY
THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
(INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
```
