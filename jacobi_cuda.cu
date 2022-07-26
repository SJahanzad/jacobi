%%cu
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <sys/time.h>
#include <time.h>

#define BLOCK_SIZE 128

__global__ void jacobi_init(double *g_odata, int n) {
  // extern __shared__ float sdata[];
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n)
    g_odata[i] = 30.0;
}

__global__ void jacobi_diff(double *arr1, double *arr2, double *out, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) {
    out[i] = arr1[i] - arr2[i];
    // copy new to old temperatures
    arr1[i] = arr2[i];
  }
}

int main(int argc, char *argv[]) {
      printf("here0");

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

  double t[m + 2][n + 2], tnew[m + 1][n + 1], diffmax;
  double diff[m + 1][n + 1]; 

  const int MAX_SIZE = (m + 2) * (n + 2);

  int size_of_max = MAX_SIZE * sizeof(double);
  double *s_dev, *t_cuda, *tnew_cuda;
  cudaMalloc((void **) &s_dev, size_of_max);
  cudaMalloc((void **) &t_cuda, size_of_max);
  cudaMalloc((void **) &tnew_cuda, size_of_max);

  int grid_size = (MAX_SIZE / BLOCK_SIZE);

  // cudaEventRecord(start);
  // jacobi_init<<<grid_size,BLOCK_SIZE,BLOCK_SIZE*sizeof(double)>>>(s_dev, MAX_SIZE);
  // cudaEventRecord(stop);

  for (int z = 0; z < 11; z++) {
    gettimeofday(&startTime, NULL);

    // initialise temperature array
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
    
      cudaMemcpy(t_cuda, t, size_of_max, cudaMemcpyHostToDevice);
      cudaMemcpy(tnew_cuda, tnew, size_of_max, cudaMemcpyHostToDevice);

      jacobi_diff<<<grid_size,BLOCK_SIZE>>>(t_cuda, tnew_cuda, s_dev, MAX_SIZE);
      cudaDeviceSynchronize();
      cudaMemcpy(diff, s_dev, size_of_max, cudaMemcpyDeviceToHost);
      cudaMemcpy(t, t_cuda, size_of_max, cudaMemcpyDeviceToHost);
      // work out maximum difference between old and new temperatures
      diffmax = 0.0;
      double temp;
      for (int i = 1; i <= m; i++) {
        for (int j = 1; j <= n; j++) {
          temp = fabs(diff[i][j]);
          if (temp > diffmax)
            diffmax = temp;
        }
      }
    }
    gettimeofday(&stopTime, NULL);
    totalTime = (stopTime.tv_sec * 1000000 + stopTime.tv_usec) -
                (startTime.tv_sec * 1000000 + startTime.tv_usec);

    printf("%ld\n", totalTime);
  }
  cudaFree(s_dev);
  cudaFree(t_cuda);
  cudaFree(tnew_cuda);
}
