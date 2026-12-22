#include <stdio.h>
// #include <malloc.h>
#include <stdlib.h>
#include <stdint.h>

#include "parameters.h"

void REF_MMult(int, int, int, double *, int, double *, int, double *, int );
void MY_MMult(int, int, int, double *, int, double *, int, double *, int );
void copy_matrix(int, int, double *, int, double *, int );
void random_matrix(int, int, double *, int);
double compare_matrices( int, int, double *, int, double *, int );

double dclock(void);

#if NSAMPLES < 1 || NWARMUP < 1
#error "NSAMPLES and NWARMUP must be positive"
#endif

/* Reset C outside timing; inside a batch, reuse A/B/C and accumulate C += A*B. */
static double time_batch(size_t iterations, int m, int n, int k,
                         double *a, int lda, double *b, int ldb,
                         double *c, int ldc, double *cold)
{
  copy_matrix(m, n, cold, ldc, c, ldc);
  double start = dclock();
  for (size_t iteration = 0; iteration < iterations; ++iteration)
    MY_MMult(m, n, k, a, lda, b, ldb, c, ldc);
  return dclock() - start;
}

static int compare_samples(const void *left, const void *right)
{
  double a = *(const double *) left, b = *(const double *) right;
  return (a > b) - (a < b);
}

/* Linear interpolation between adjacent sorted samples, as in NumPy. */
static double percentile(const double *samples, double fraction)
{
  double index = (NSAMPLES - 1) * fraction;
  int lower = (int) index;
  int upper = lower + (lower < NSAMPLES - 1);
  return samples[lower] + (index - lower) * (samples[upper] - samples[lower]);
}

int main()
{
  int 
    p, 
    m, n, k,
    lda, ldb, ldc;

  double
    gflops, 
    diff;

  double 
    *a, *b, *c, *cref, *cold;    
  
  if (WARMUP_SECONDS < 0.0 || BATCH_SECONDS <= 0.0) {
    fprintf(stderr, "Invalid benchmark durations\n");
    return EXIT_FAILURE;
  }
  /* Columns: size, median GFLOPS, correctness error, p25 GFLOPS, p75 GFLOPS. */
  printf( "result_columns = [ 5 ];\nMY_MMult = [\n" );
    
  for ( p=PFIRST; p<=PLAST; p+=PINC ){
    m = ( M == -1 ? p : M );
    n = ( N == -1 ? p : N );
    k = ( K == -1 ? p : K );

    gflops = 2.0 * m * n * k * 1.0e-09;

    lda = ( LDA == -1 ? m : LDA );
    ldb = ( LDB == -1 ? k : LDB );
    ldc = ( LDC == -1 ? m : LDC );

    /* Allocate space for the matrices */
    /* Note: I create an extra column in A to make sure that
       prefetching beyond the matrix does not cause a segfault */
    // a = ( double * ) malloc( lda * (k+1) * sizeof( double ) );  
    // b = ( double * ) malloc( ldb * n * sizeof( double ) );
    // c = ( double * ) malloc( ldc * n * sizeof( double ) );
    // cold = ( double * ) malloc( ldc * n * sizeof( double ) );
    // cref = ( double * ) malloc( ldc * n * sizeof( double ) );

    posix_memalign((void **)&a, 64, lda * (k+1) * sizeof(double));
    posix_memalign((void **)&b, 64, ldb * n * sizeof(double));
    posix_memalign((void **)&c, 64, ldc * n * sizeof(double));
    posix_memalign((void **)&cold, 64, ldc * n * sizeof(double));
    posix_memalign((void **)&cref, 64, ldc * n * sizeof(double));

    /* Generate random matrices A, B, Cold */
    random_matrix( m, k, a, lda );
    random_matrix( k, n, b, ldb );
    random_matrix( m, n, cold, ldc );

    copy_matrix( m, n, cold, ldc, cref, ldc );

    /* Run the reference implementation so the answers can be compared */

    REF_MMult( m, n, k, a, lda, b, ldb, cref, ldc );

    /* Check one multiplication independently of repeated accumulation. */
    copy_matrix( m, n, cold, ldc, c, ldc );
    MY_MMult( m, n, k, a, lda, b, ldb, c, ldc );
    diff = compare_matrices( m, n, c, ldc, cref, ldc );

    /* Warm up after the serial reference, including the worker threads. */
    double warmup_start = dclock();
    for (size_t calls = 0; calls < NWARMUP ||
                              dclock() - warmup_start < WARMUP_SECONDS; ++calls)
      time_batch(1, m, n, k, a, lda, b, ldb, c, ldc, cold);

    size_t iterations = 1;
    while (time_batch(iterations, m, n, k, a, lda, b, ldb, c, ldc, cold)
           < BATCH_SECONDS) {
      if (iterations > SIZE_MAX / 2) {
        fprintf(stderr, "Batch iteration count overflow\n");
        return EXIT_FAILURE;
      }
      iterations *= 2;
    }

    double samples[NSAMPLES];
    for (int sample = 0; sample < NSAMPLES; ++sample) {
      double elapsed = time_batch(iterations, m, n, k, a, lda, b, ldb, c, ldc, cold);
      if (!(elapsed > 0.0)) {
        fprintf(stderr, "Nonpositive batch time\n");
        return EXIT_FAILURE;
      }
      samples[sample] = gflops * (double) iterations / elapsed;
    }
    qsort(samples, NSAMPLES, sizeof(samples[0]), compare_samples);

    printf( "%d %le %le %le %le\n", p, percentile(samples, 0.5), diff,
            percentile(samples, 0.25), percentile(samples, 0.75) );
    fflush( stdout );

    free( a );
    free( b );
    free( c );
    free( cold );
    free( cref );
  }

  printf( "];\n" );

  exit( 0 );
}

