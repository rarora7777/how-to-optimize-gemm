/* 
In the test driver, there is a loop "for ( p=PFIRST; p<= PLAST; p+= PINC )"
The below parameters set this range of values that p takes on 
*/   
#define PFIRST 80
#define PLAST  1600
#define PINC   80

/* 
In the test driver, the m, n, and k dimensions are set to the below 
values.  If the value equals "-1" then that dimension is bound to the
index p, given above.
*/

#define M -1
#define N -1
#define K -1

/* Warm up each size, then report median GFLOPS and the 25th/75th
 * percentiles across NSAMPLES calibrated batches. Durations are seconds.
 */
#define NWARMUP 5
#define WARMUP_SECONDS 0.05
#define BATCH_SECONDS 0.05
#define NSAMPLES 9

/* 
Matrices A, B, and C are stored in two dimensional arrays with
row dimensions that are greater than or equal to the row dimension
of the matrix.  This row dimension of the array is known as the 
"leading dimension" and determines the stride (the number of 
double precision numbers) when one goes from one element in a row
to the next.  Having this number larger than the row dimension of
the matrix tends to adversely affect performance.  LDX equals the
leading dimension of the array that stores matrix X.  If LDX=-1 
then the leading dimension is set to the row dimension of matrix X.
*/

#define LDA 2000
#define LDB 2000
#define LDC 2000
