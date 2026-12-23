General Matrix Multiplication (GEMM) is a fundamental operation optimized by [BLAS libraries](https://en.wikipedia.org/wiki/Basic_Linear_Algebra_Subprograms#Level_3). It evaluates the expression
**C** := α **AB** + β **C**, where **A**, **B**, and **C** and matrices with floating-point elements. This repository optimizes a simplified version **C** := **AB** on Apple Silicon, with specific parameters optimized for the M3 processor.


# Forked from How To Optimize Gemm
https://github.com/flame/how-to-optimize-gemm

Wiki: https://github.com/flame/how-to-optimize-gemm/wiki

© Prof. Robert van de Geijn (rvdg@cs.utexas.edu)


# Table of contents

| Filename | Optimization |
| --- | --- |
| `MMult0.c` | Baseline triple-loop GEMM. |
| `MMult1.c` | Factors the dot product into `AddDot` and traverses C by columns. |
| `MMult2.c` | Unrolls the N dimension to compute four output columns per iteration. |
| `MMult_1x4_3.c` | Introduces a 1×4 microkernel made from four dot products. |
| `MMult_1x4_4.c` | Inlines the dot-product work into the 1×4 microkernel. |
| `MMult_1x4_5.c` | Merges four inner loops to compute four dot products concurrently. |
| `MMult_1x4_6.c` | Accumulates in registers and reuses the loaded A element. |
| `MMult_1x4_7.c` | Replaces indexed B access with advancing column pointers. |
| `MMult_1x4_8.c` | Unrolls the K loop by four. |
| `MMult_1x4_9.c` | Uses base-plus-offset addressing in the unrolled K loop. |
| `MMult_4x4_3.c` | Introduces a 4×4 microkernel using sixteen scalar dot products. |
| `MMult_4x4_4.c` | Inlines the sixteen dot products. |
| `MMult_4x4_5.c` | Merges the dot-product loops into a 4×4 outer-product update. |
| `MMult_4x4_6.c` | Keeps the 4×4 accumulators and A values in registers. |
| `MMult_4x4_7.c` | Uses pointers to traverse B's four columns. |
| `MMult_4x4_8.c` | Caches the current B row in registers. |
| `MMult_4x4_9.c` | Rearranges the scalar kernel for vectorization. |
| `MMult_4x4_10.c` | Vectorizes the 4×4 kernel with SSE-to-NEON intrinsics. |
| `MMult_4x4_11.c` | Adds M and K cache blocking. |
| `MMult_4x4_12.c` | Packs A panels into contiguous memory. |
| `MMult_4x4_13.c` | Reuses each packed A panel across output-column blocks. |
| `MMult_4x4_14.c` | Packs B panels into contiguous memory. |
| `MMult_4x4_15.c` | Reuses a static packed-B buffer across M blocks. |
| `MMult_4x4_16.c` | Uses explicit fused multiply-add operations. |
| `MMult_4x4_17.c` | Replaces the compatibility layer with direct NEON and unrolls K by two with independent accumulators. |
| `MMult_4x4_18.c` | Tunes block sizes and reschedules loads and FMAs. |
| `MMult_8x4_1.c` | Expands the microkernel to 8×4 and aligns packed buffers to 64 bytes. |
| `MMult_omp_8x4_1.c` | Divides eight-row-aligned ranges evenly across OpenMP workers, uses 128-row blocks, shares packed B, and requests user-initiated QoS on each worker. |
| `MMult_omp_8x4_2.c` | Moves B packing into `InnerKernel`, with a private 16 KiB buffer per call reused across four-column panels. |
| `MMult_omp_8x4_3.c` | Keeps one OpenMP team across ordered K panels, with shared B packed by one worker and synchronized before reuse. |
| `MMult_omp_8x4_4.c` | Distributes shared B packing across the persistent OpenMP team using four-column panels. |
| `MMult_omp_8x4_5.c` | Allocates aligned B workspace sized to `n × min(k, kc)` per multiplication, removing the fixed 1600-column buffer capacity. |
| `MMult_OpenBLAS.c` | Calls OpenBLAS DGEMM with one thread. |
| `MMult_OpenBLAS_mt.c` | Calls OpenBLAS DGEMM with the thread count selected by the benchmark environment. |
| `MMult_AppleBLAS.c` | Calls Apple's Accelerate DGEMM directly, linked separately from OpenBLAS. |

# Comparisons

Run a comparison from the repository root, passing implementation names without
the `.c` extension:

```sh
make -C src/HowToOptimizeGemm run OLD=MMult0 NEW=MMult_8x4_1
python3 src/HowToOptimizeGemm/PlotAll.py
```

By default, `run` benchmarks `NEW` and compares its output with the existing
`output_<OLD>.m` results file, which must already exist. Omitted arguments default
to `OLD=MMult_8x4_1` and `NEW=MMult_OpenBLAS`.

Add `SKIP_NEW=1` to skip rebuilding and benchmarking `NEW` and reuse its existing
`output_<NEW>.m` file, which must already exist:

```sh
make -C src/HowToOptimizeGemm run OLD=MMult0 NEW=MMult_8x4_1 SKIP_NEW=1
```

By default (`SKIP_NEW=0`), results for `NEW` are regenerated.

`SKIP_OLD=1` is the default and reuses existing results for `OLD`. Set
`SKIP_OLD=0` to rebuild and benchmark `OLD` as well:

```sh
make -C src/HowToOptimizeGemm run OLD=MMult0 NEW=MMult_8x4_1 SKIP_OLD=0
```

The flags are independent: use `SKIP_OLD=1 SKIP_NEW=1` to reuse both results files.

When benchmarking either implementation, names containing lowercase `omp` use
`OMP_NUM_THREADS` (default: 4). For example:

```sh
make -C src/HowToOptimizeGemm run OLD=MMult_8x4_1 NEW=MMult_omp_8x4_1 OMP_NUM_THREADS=4
```

Names containing `OpenBLAS_mt` use `OPENBLAS_NUM_THREADS` (default: 4):

```sh
make -C src/HowToOptimizeGemm run OLD=MMult_omp_8x4_1 NEW=MMult_OpenBLAS_mt OPENBLAS_NUM_THREADS=4
```

For these names, the benchmark also sets `OMP_NUM_THREADS` and `GOTO_NUM_THREADS`
to the same count to support different OpenBLAS threading backends. Other
implementations run with these thread counts set to 1, except the `omp` versions
described above.

`MMult_OpenBLAS` remains single-threaded. Names containing lowercase `omp` also enable
OpenMP compiler and linker flags automatically, using Homebrew's `libomp` at
`/opt/homebrew/opt/libomp`. Override `OMP_PREFIX` if it is installed elsewhere.

To compare against Apple Accelerate:

```sh
make -C src/HowToOptimizeGemm run OLD=MMult_omp_8x4_2 NEW=MMult_AppleBLAS VECLIB_MAXIMUM_THREADS=4
conda run -n sci python src/HowToOptimizeGemm/PlotAll.py --nprocessors 4
```

Names containing `AppleBLAS` link Accelerate instead of OpenBLAS.
`VECLIB_MAXIMUM_THREADS` (default: 4) requests a maximum thread count; Accelerate
chooses how to execute each operation. The dashed plot line estimates NEON
throughput using 16 double-precision FLOPs per cycle per processor at 4.05 GHz.
It is not a whole-chip ceiling: matrix acceleration falls outside that model.
Exceeding the line alone does not establish which instructions ran.
AppleBLAS plots expand to include results above the estimate. Other plots end
at the single-core NEON estimate, or the multi-core estimate if either version
uses OpenMP or multi-threaded OpenBLAS. `--nprocessors` sets the multi-core
count (default: 4); single-threaded comparisons always use one core.

## Single-threaded benchmarks

### Against naive implementation

![MMult0 versus MMult 8×4](figures/compare_MMult0_MMult_8x4_1.png)

### Against OpenBLAS

![MMult 8×4 versus Open BLAS](figures/compare_MMult_8x4_1_MMult_OpenBLAS.png)

## Multi-threaded benchmarks

### Against naive implementation

![MMult0 versus OpenMP MMult 8×4 version 2](figures/compare_MMult0_MMult_omp_8x4_2.png)

### Against multi-threaded OpenBLAS

![OpenMP MMult 8×4 version 4 versus multi-threaded OpenBLAS](figures/compare_MMult_omp_8x4_4_MMult_OpenBLAS_mt.png)

### Against Apple Accelerate

![OpenMP MMult 8×4 version 4 versus Apple Accelerate](figures/compare_MMult_omp_8x4_4_MMult_AppleBLAS.png)

Note that Apple's implementation goes beyond the theoretical peak due to the Apple Matrix Coprocessor and its undocumented AMX instruction set. Notably, AMX includes a 4x4 outer product instruction, which goes beyond any SIMD parallelization afforded by ARM NEON. [More details](https://github.com/corsix/amx).
