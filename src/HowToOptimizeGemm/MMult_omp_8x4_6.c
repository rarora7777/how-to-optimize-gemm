#include <omp.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <sys/qos.h>

/* Create macros so that the matrices are stored in column-major order */

#define A(i, j) a[(j) * lda + (i)]
#define B(i, j) b[(j) * ldb + (i)]
#define C(i, j) c[(j) * ldc + (i)]

/* Block sizes */
#define mc 128
#define kc 512

#define min(i, j) ((i) < (j) ? (i) : (j))

/* Routine for computing C = A * B + C */

void AddDot8x4(int, double *, int, double *, int, double *, int);
void PackMatrixA(int, double *, int, double *);
void PackMatrixB(int, double *, int, double *);
void InnerKernel(int, int, int, double *, int, double *, int, double *, int);

void MY_MMult(int m, int n, int k, double *a, int lda,
              double *b, int ldb,
              double *c, int ldc)
{
  if (m <= 0 || n <= 0 || k <= 0)
    return;

  /* Allocate one shared, aligned B workspace for this multiplication. */
  size_t packed_k = (size_t) min(k, kc);
  if ((size_t) n > SIZE_MAX / sizeof(double) / packed_k)
  {
    fprintf(stderr, "Packed B workspace size overflow\n");
    exit(EXIT_FAILURE);
  }
  double *packedB;
  int error = posix_memalign((void **) &packedB, 64,
                            packed_k * (size_t) n * sizeof(*packedB));
  if (error != 0)
  {
    fprintf(stderr, "Cannot allocate packed B workspace (error %d)\n", error);
    exit(EXIT_FAILURE);
  }

  /* Keep one team alive across the ordered K panels. */
  #pragma omp parallel
  {
    int thread = omp_get_thread_num();
    int nthreads = omp_get_num_threads();
    /* Divide eight-row tiles evenly, then cache-block each thread's range. */
    int row_start = 8 * ((m / 8) * thread / nthreads);
    int row_end = thread == nthreads - 1 ? m
                    : 8 * ((m / 8) * (thread + 1) / nthreads);

    /* Encourage performance-core scheduling once per worker per multiplication. */
    pthread_set_qos_class_self_np(QOS_CLASS_USER_INITIATED, 0);

    for (int p = 0; p < k; p += kc)
    {
      int pb = min(k - p, kc);
      /* Workers pack disjoint B panels; the implicit barrier publishes them. */
      #pragma omp for schedule(static)
      for (int j = 0; j < n; j += 4)
        PackMatrixB(pb, &B(p, j), ldb, &packedB[j * pb]);

      for (int i = row_start; i < row_end; i += mc)
      {
        int ib = min(row_end - i, mc);
        InnerKernel(ib, n, pb, &A(i, p), lda, packedB, pb, &C(i, 0), ldc);
      }

      /* Finish reading B before the next panel overwrites it. The final
       * panel is synchronized by the end of the parallel region instead. */
      if (p + pb < k)
      {
        #pragma omp barrier
      }
    }
  }
  /* All workers have finished using the workspace at the region's end. */
  free(packedB);
}

void InnerKernel(int m, int n, int k, double *a, int lda,
                 double *packedB, int ldb,
                 double *c, int ldc)
{
  int i, j;
  double
      packedA[m * k] __attribute__((aligned(64)));

  for (j = 0; j < n; j += 4)
  { /* Loop over the columns of C, unrolled by 4 */
    for (i = 0; i < m; i += 8)
    { /* Loop over the rows of C */
      /* Update C( i,j ), C( i,j+1 ), C( i,j+2 ), and C( i,j+3 ) in
   one routine (four inner products) */
      if (j == 0)
        PackMatrixA(k, &A(i, 0), lda, &packedA[i * k]);
      // Prefetch the start of the NEXT block of A before calling the microkernel
      // if (i + 4 < m) {
      //     __builtin_prefetch(&packedA[(i + 4) * k], 0, 0);
      // }
      AddDot8x4(k, &packedA[i * k], 8, &packedB[j * k], k, &C(i, j), ldc);
    }
  }
}

void PackMatrixA(int k, double *a, int lda, double *a_to)
{
  int j;

  for (j = 0; j < k; j++)
  { /* loop over columns of A */
    double
        *a_ij_ptr = &A(0, j);

    *a_to = *a_ij_ptr;
    *(a_to + 1) = *(a_ij_ptr + 1);
    *(a_to + 2) = *(a_ij_ptr + 2);
    *(a_to + 3) = *(a_ij_ptr + 3);

    *(a_to + 4) = *(a_ij_ptr + 4);
    *(a_to + 5) = *(a_ij_ptr + 5);
    *(a_to + 6) = *(a_ij_ptr + 6);
    *(a_to + 7) = *(a_ij_ptr + 7);

    a_to += 8;
  }
}

void PackMatrixB(int k, double *b, int ldb, double *b_to)
{
  int i;
  double
      *b_i0_ptr = &B(0, 0),
      *b_i1_ptr = &B(0, 1),
      *b_i2_ptr = &B(0, 2), *b_i3_ptr = &B(0, 3);

  for (i = 0; i < k; i++)
  { /* loop over rows of B */
    *b_to++ = *b_i0_ptr++;
    *b_to++ = *b_i1_ptr++;
    *b_to++ = *b_i2_ptr++;
    *b_to++ = *b_i3_ptr++;
  }
}

// #include "sse2neon.h" // SSE2NEON
#include <arm_neon.h> // ARM NEON intrinsics

typedef union
{
  float64x2_t v;
  double d[2];
} v2df_t;

void AddDot8x4(int k, double *a, int lda, double *b, int ldb, double *c, int ldc)
{
  int p;
  
  // 16 Accumulator registers for the 8x4 tile of C
  v2df_t c_00_c_10, c_01_c_11, c_02_c_12, c_03_c_13;
  v2df_t c_20_c_30, c_21_c_31, c_22_c_32, c_23_c_33;
  v2df_t c_40_c_50, c_41_c_51, c_42_c_52, c_43_c_53;
  v2df_t c_60_c_70, c_61_c_71, c_62_c_72, c_63_c_73;

  // 4 Registers for Matrix A (1 column of 8 doubles)
  v2df_t a_0p_a_1p, a_2p_a_3p, a_4p_a_5p, a_6p_a_7p;

  // 4 Registers for Matrix B (1 row of 4 doubles, duplicated)
  v2df_t b_p0, b_p1, b_p2, b_p3;

  // Initialize accumulators to zero
  c_00_c_10.v = vdupq_n_f64(0.0); c_01_c_11.v = vdupq_n_f64(0.0);
  c_02_c_12.v = vdupq_n_f64(0.0); c_03_c_13.v = vdupq_n_f64(0.0);
  c_20_c_30.v = vdupq_n_f64(0.0); c_21_c_31.v = vdupq_n_f64(0.0);
  c_22_c_32.v = vdupq_n_f64(0.0); c_23_c_33.v = vdupq_n_f64(0.0);
  c_40_c_50.v = vdupq_n_f64(0.0); c_41_c_51.v = vdupq_n_f64(0.0);
  c_42_c_52.v = vdupq_n_f64(0.0); c_43_c_53.v = vdupq_n_f64(0.0);
  c_60_c_70.v = vdupq_n_f64(0.0); c_61_c_71.v = vdupq_n_f64(0.0);
  c_62_c_72.v = vdupq_n_f64(0.0); c_63_c_73.v = vdupq_n_f64(0.0);

  // The K loop
  for (p = 0; p < k; p+=2)
  {
    // Load 8 contiguous elements from packed A
    a_0p_a_1p.v = vld1q_f64(a);
    a_2p_a_3p.v = vld1q_f64(a + 2);
    a_4p_a_5p.v = vld1q_f64(a + 4);
    a_6p_a_7p.v = vld1q_f64(a + 6);

    // Load and duplicate 4 elements from packed B
    b_p0.v = vld1q_dup_f64(b);
    b_p1.v = vld1q_dup_f64(b + 1);
    b_p2.v = vld1q_dup_f64(b + 2);
    b_p3.v = vld1q_dup_f64(b + 3);

    // 32 FMAs to compute the outer product
    c_00_c_10.v = vfmaq_f64(c_00_c_10.v, a_0p_a_1p.v, b_p0.v);
    c_20_c_30.v = vfmaq_f64(c_20_c_30.v, a_2p_a_3p.v, b_p0.v);
    c_40_c_50.v = vfmaq_f64(c_40_c_50.v, a_4p_a_5p.v, b_p0.v);
    c_60_c_70.v = vfmaq_f64(c_60_c_70.v, a_6p_a_7p.v, b_p0.v);

    c_01_c_11.v = vfmaq_f64(c_01_c_11.v, a_0p_a_1p.v, b_p1.v);
    c_21_c_31.v = vfmaq_f64(c_21_c_31.v, a_2p_a_3p.v, b_p1.v);
    c_41_c_51.v = vfmaq_f64(c_41_c_51.v, a_4p_a_5p.v, b_p1.v);
    c_61_c_71.v = vfmaq_f64(c_61_c_71.v, a_6p_a_7p.v, b_p1.v);

    c_02_c_12.v = vfmaq_f64(c_02_c_12.v, a_0p_a_1p.v, b_p2.v);
    c_22_c_32.v = vfmaq_f64(c_22_c_32.v, a_2p_a_3p.v, b_p2.v);
    c_42_c_52.v = vfmaq_f64(c_42_c_52.v, a_4p_a_5p.v, b_p2.v);
    c_62_c_72.v = vfmaq_f64(c_62_c_72.v, a_6p_a_7p.v, b_p2.v);

    c_03_c_13.v = vfmaq_f64(c_03_c_13.v, a_0p_a_1p.v, b_p3.v);
    c_23_c_33.v = vfmaq_f64(c_23_c_33.v, a_2p_a_3p.v, b_p3.v);
    c_43_c_53.v = vfmaq_f64(c_43_c_53.v, a_4p_a_5p.v, b_p3.v);
    c_63_c_73.v = vfmaq_f64(c_63_c_73.v, a_6p_a_7p.v, b_p3.v);

    // Load 8 contiguous elements from packed A
    a_0p_a_1p.v = vld1q_f64(a + 8);
    a_2p_a_3p.v = vld1q_f64(a + 10);
    a_4p_a_5p.v = vld1q_f64(a + 12);
    a_6p_a_7p.v = vld1q_f64(a + 14);

    // Load and duplicate 4 elements from packed B
    b_p0.v = vld1q_dup_f64(b + 4);
    b_p1.v = vld1q_dup_f64(b + 5);
    b_p2.v = vld1q_dup_f64(b + 6);
    b_p3.v = vld1q_dup_f64(b + 7);

    // 32 FMAs to compute the outer product
    c_00_c_10.v = vfmaq_f64(c_00_c_10.v, a_0p_a_1p.v, b_p0.v);
    c_20_c_30.v = vfmaq_f64(c_20_c_30.v, a_2p_a_3p.v, b_p0.v);
    c_40_c_50.v = vfmaq_f64(c_40_c_50.v, a_4p_a_5p.v, b_p0.v);
    c_60_c_70.v = vfmaq_f64(c_60_c_70.v, a_6p_a_7p.v, b_p0.v);

    c_01_c_11.v = vfmaq_f64(c_01_c_11.v, a_0p_a_1p.v, b_p1.v);
    c_21_c_31.v = vfmaq_f64(c_21_c_31.v, a_2p_a_3p.v, b_p1.v);
    c_41_c_51.v = vfmaq_f64(c_41_c_51.v, a_4p_a_5p.v, b_p1.v);
    c_61_c_71.v = vfmaq_f64(c_61_c_71.v, a_6p_a_7p.v, b_p1.v);

    c_02_c_12.v = vfmaq_f64(c_02_c_12.v, a_0p_a_1p.v, b_p2.v);
    c_22_c_32.v = vfmaq_f64(c_22_c_32.v, a_2p_a_3p.v, b_p2.v);
    c_42_c_52.v = vfmaq_f64(c_42_c_52.v, a_4p_a_5p.v, b_p2.v);
    c_62_c_72.v = vfmaq_f64(c_62_c_72.v, a_6p_a_7p.v, b_p2.v);

    c_03_c_13.v = vfmaq_f64(c_03_c_13.v, a_0p_a_1p.v, b_p3.v);
    c_23_c_33.v = vfmaq_f64(c_23_c_33.v, a_2p_a_3p.v, b_p3.v);
    c_43_c_53.v = vfmaq_f64(c_43_c_53.v, a_4p_a_5p.v, b_p3.v);
    c_63_c_73.v = vfmaq_f64(c_63_c_73.v, a_6p_a_7p.v, b_p3.v);


    a += 16; // Advance packed A by 16 (2 * 8)
    b += 8; // Advance packed B by 8 (2 * 4)
  }

  // Write back to C (Rows 0-3)
  vst1q_f64(&C(0, 0), vaddq_f64(vld1q_f64(&C(0, 0)), c_00_c_10.v));
  vst1q_f64(&C(0, 1), vaddq_f64(vld1q_f64(&C(0, 1)), c_01_c_11.v));
  vst1q_f64(&C(0, 2), vaddq_f64(vld1q_f64(&C(0, 2)), c_02_c_12.v));
  vst1q_f64(&C(0, 3), vaddq_f64(vld1q_f64(&C(0, 3)), c_03_c_13.v));
  vst1q_f64(&C(2, 0), vaddq_f64(vld1q_f64(&C(2, 0)), c_20_c_30.v));
  vst1q_f64(&C(2, 1), vaddq_f64(vld1q_f64(&C(2, 1)), c_21_c_31.v));
  vst1q_f64(&C(2, 2), vaddq_f64(vld1q_f64(&C(2, 2)), c_22_c_32.v));
  vst1q_f64(&C(2, 3), vaddq_f64(vld1q_f64(&C(2, 3)), c_23_c_33.v));
  // Write back to C (Rows 4-7)
  vst1q_f64(&C(4, 0), vaddq_f64(vld1q_f64(&C(4, 0)), c_40_c_50.v));
  vst1q_f64(&C(4, 1), vaddq_f64(vld1q_f64(&C(4, 1)), c_41_c_51.v));
  vst1q_f64(&C(4, 2), vaddq_f64(vld1q_f64(&C(4, 2)), c_42_c_52.v));
  vst1q_f64(&C(4, 3), vaddq_f64(vld1q_f64(&C(4, 3)), c_43_c_53.v));
  vst1q_f64(&C(6, 0), vaddq_f64(vld1q_f64(&C(6, 0)), c_60_c_70.v));
  vst1q_f64(&C(6, 1), vaddq_f64(vld1q_f64(&C(6, 1)), c_61_c_71.v));
  vst1q_f64(&C(6, 2), vaddq_f64(vld1q_f64(&C(6, 2)), c_62_c_72.v));
  vst1q_f64(&C(6, 3), vaddq_f64(vld1q_f64(&C(6, 3)), c_63_c_73.v));
}
