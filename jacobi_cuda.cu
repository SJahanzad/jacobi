#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <sys/time.h>
#include <time.h>

#define BLOCK_SIZE 128

__global__ void jacobi_init(double *g_odata, int n) {
  // extern __shared__ float sdata[];
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  // printf("%d %d %d %d\n", blockIdx.x, blockDim.x, threadIdx.x, i);
  if (i < n)
    g_odata[i] = 30.0;
}

int main(int argc, char *argv[]) {

  struct timeval startTime, stopTime;

  int m;
  int n;
  double tol; // = 0.0001;
  long totalTime;

  m = 100; 
  n = 100; 
  tol = 0.01; 
/* TODO: uncomment this
  m = atoi(argv[1]);
  n = atoi(argv[2]);
  tol = atof(argv[3]); */

  double t[m + 2][n + 2], tnew[m + 1][n + 1], diff, diffmax;

  const int MAX_SIZE = (m + 2) * (n + 2);

  int size_of_max = MAX_SIZE * sizeof(double);
  double *s_dev;
  cudaMalloc((void **) &s_dev, size_of_max);

  int grid_size = (MAX_SIZE / BLOCK_SIZE);

  // cudaEventRecord(start);
  // jacobi_init<<<grid_size,BLOCK_SIZE,BLOCK_SIZE*sizeof(double)>>>(s_dev, MAX_SIZE);
  // cudaEventRecord(stop);

  for (int z = 0; z < 11; z++) {
    gettimeofday(&startTime, NULL);

    // initialise temperature array
    // for (int i = 0; i < m + 2; i++)
    //   for (int j = 0; j < n + 2; j++)
    //     t[i][j] = 30.0;
    jacobi_init<<<grid_size,BLOCK_SIZE>>>(s_dev, MAX_SIZE);
    cudaDeviceSynchronize();
    cudaMemcpy(t, s_dev, size_of_max, cudaMemcpyDeviceToHost);

    // fix boundary conditions
    for (int i = 1; i <= m; i++) {
      t[i][0] = 10.0;
      t[i][n + 1] = 140.0;
    }
    for (int j = 1; j <= n; j++) {
      t[0][j] = 20.0;
      t[m + 1][j] = 100.0;
    }

    // main loop
    int iter = 0;
    diffmax = 1000000.0;
    while (diffmax > tol) {
      iter++;

      // update temperature for next iteration
      for (int i = 1; i <= m; i++)
        for (int j = 1; j <= n; j++)
          tnew[i][j] =
              (t[i - 1][j] + t[i + 1][j] + t[i][j - 1] + t[i][j + 1]) / 4.0;

      // work out maximum difference between old and new temperatures
      diffmax = 0.0;
      for (int i = 1; i <= m; i++) {
        for (int j = 1; j <= n; j++) {
          diff = fabs(tnew[i][j] - t[i][j]);
          if (diff > diffmax) {
            diffmax = diff;
          }
          // copy new to old temperatures
          t[i][j] = tnew[i][j];
        }
      }
    }
    gettimeofday(&stopTime, NULL);
    totalTime = (stopTime.tv_sec * 1000000 + stopTime.tv_usec) -
                (startTime.tv_sec * 1000000 + startTime.tv_usec);

    printf("%ld\n", totalTime);
  }
  cudaFree(s_dev);
}
