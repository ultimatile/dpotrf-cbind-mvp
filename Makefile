# Build the self-contained pure-C Cholesky library and its validation test.
#
# The library (libpocchol.a) links NO Fortran and NO external BLAS. Only the
# test target pulls in cblas (OpenBLAS) and LAPACKE as validation oracles.

CC      ?= clang
CFLAGS  ?= -O2 -std=c11 -Wall -Wextra
INCLUDE := -Iinclude -Isrc

# Homebrew OpenBLAS (cblas) + reference LAPACK (lapacke), test target only.
LAPACK_PREFIX  ?= /opt/homebrew/opt/lapack
OPENBLAS_PREFIX ?= /opt/homebrew/opt/openblas
TEST_INC := -I$(OPENBLAS_PREFIX)/include -I$(LAPACK_PREFIX)/include
TEST_LIB := -L$(LAPACK_PREFIX)/lib -L$(OPENBLAS_PREFIX)/lib -llapacke -lopenblas -lm

LIB_SRC := src/dpotf2.c src/dpotrf.c src/blas3.c
LIB_OBJ := $(LIB_SRC:.c=.o)
LIB     := libpocchol.a

.PHONY: all test clean
all: $(LIB)

$(LIB): $(LIB_OBJ)
	ar rcs $@ $^

%.o: %.c
	$(CC) $(CFLAGS) $(INCLUDE) -c $< -o $@

# Explicit header prerequisites so edits to internal headers trigger rebuilds.
src/dpotf2.o: include/poc_lapack.h src/poc_internal.h
src/dpotrf.o: include/poc_lapack.h src/poc_internal.h src/blas3.h
src/blas3.o:  src/blas3.h

test_dpotrf: test/test_dpotrf.c include/poc_lapack.h src/blas3.h $(LIB)
	$(CC) $(CFLAGS) $(INCLUDE) $(TEST_INC) $< $(LIB) $(TEST_LIB) -o $@

test: test_dpotrf
	./test_dpotrf

clean:
	rm -f $(LIB_OBJ) $(LIB) test_dpotrf
