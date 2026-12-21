# Usage: make run OLD=MMult0 NEW=MMult_8x4_1
# Add SKIP_NEW=1 to reuse existing results for NEW.
# Add SKIP_OLD=0 to regenerate results for OLD.
OLD  ?= MMult_8x4_1
NEW  ?= MMult_OpenBLAS
SKIP_OLD ?= 1
SKIP_NEW ?= 0
OMP_NUM_THREADS ?= 4
OPENBLAS_NUM_THREADS ?= 4
VECLIB_MAXIMUM_THREADS ?= 4
# OLD is passed as NEW when benchmarking it, so this applies to both versions.
BENCH_BLAS_THREADS = $(if $(findstring OpenBLAS_mt,$(NEW)),$(OPENBLAS_NUM_THREADS),1)
# OpenBLAS builds using OpenMP also need OMP_NUM_THREADS set to the BLAS count.
BENCH_THREADS = $(if $(findstring omp,$(NEW)),$(OMP_NUM_THREADS),$(BENCH_BLAS_THREADS))
#
# sample makefile
#

CC         := clang
LINKER     := $(CC)
CFLAGS     := -O2 -Wall -march=armv8-a+fp+simd
LDFLAGS    := -lm
INCLUDE    := ../../sse2neon
CPPFLAGS   := -I$(INCLUDE)

ifneq ($(findstring AppleBLAS,$(NEW)),)
LDFLAGS    += -framework Accelerate
else
CPPFLAGS   += -I/opt/homebrew/opt/openblas/include
LDFLAGS    += -L/opt/homebrew/opt/openblas/lib -lopenblas
endif

ifneq ($(findstring omp,$(NEW)),)
OMP_PREFIX ?= /opt/homebrew/opt/libomp
CPPFLAGS   += -I$(OMP_PREFIX)/include
CFLAGS     += -Xpreprocessor -fopenmp
LDFLAGS    += -L$(OMP_PREFIX)/lib -Wl,-rpath,$(OMP_PREFIX)/lib -lomp
endif

UTIL       := copy_matrix.o \
              compare_matrices.o \
              random_matrix.o \
              dclock.o \
              REF_MMult.o \
              print_matrix.o

TEST_OBJS  := test_MMult.o $(NEW).o 

%.o: %.c
	$(CC) $(CPPFLAGS) $(CFLAGS) -c $< -o $@

all: 
	$(MAKE) clean
	$(MAKE) test_MMult.x

test_MMult.x: $(TEST_OBJS) $(UTIL) parameters.h
	$(LINKER) $(TEST_OBJS) $(UTIL) $(LDFLAGS) \
	        $(BLAS_LIB) -o $(TEST_BIN) $@ 

.PHONY: all run benchmark clean cleanall

benchmark:
	$(MAKE) all
	echo "version = '$(NEW)';" > output_$(NEW).m
	OMP_NUM_THREADS=$(BENCH_THREADS) GOTO_NUM_THREADS=$(BENCH_BLAS_THREADS) OPENBLAS_NUM_THREADS=$(BENCH_BLAS_THREADS) VECLIB_MAXIMUM_THREADS=$(VECLIB_MAXIMUM_THREADS) ./test_MMult.x >> output_$(NEW).m

run:
ifneq ($(SKIP_OLD),1)
	$(MAKE) benchmark NEW=$(OLD)
endif
ifneq ($(SKIP_NEW),1)
	$(MAKE) benchmark
endif
	cp output_$(OLD).m output_old.m
	cp output_$(NEW).m output_new.m

clean:
	rm -f *.o *~ core *.x

cleanall:
	rm -f *.o *~ core *.x output*.m *.eps *.png
