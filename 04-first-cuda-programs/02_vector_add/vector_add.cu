#include<cstdio>
#include<cuda_runtime.h>

// GPU Kernel : each thread adds one pair of elements. Function to add two vectors.
__global__ void vectorAdd(
    float* A,
    float* B,
    float* C,
    int N
) {
    // Calculate this thread's global index.
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    // Prevent out-of-bounds access.
    if (idx < N) {
        C[idx] = A[idx] + B[idx];

    }
}

int main() {

    // Define the input data on the CPU.
    const int N = 4;

    // 1. Create an array in CPU memory.
    float A[N] = {10, 20, 30, 40};
    float B[N] = {1, 2, 3, 4};
    float C[N];

    // Declare pointers for GPU memory.
    float* d_A = nullptr;
    float* d_B = nullptr;
    float* d_C = nullptr;

    // 3. Allocate GPU memory.
    cudaMalloc(&d_A, N * sizeof(float));
    cudaMalloc(&d_B, N * sizeof(float));
    cudaMalloc(&d_C, N * sizeof(float));

    // 4. Copy input arrays from CPU to GPU.
    cudaMemcpy(
        d_A, // Destination pointer in GPU memory
        A, // Source pointer in CPU memory
        N * sizeof(float), // Number of bytes to copy
        cudaMemcpyHostToDevice // Direction of the copy
    );

    cudaMemcpy(
        d_B, // Destination pointer in GPU memory
        B, // Source pointer in CPU memory
        N * sizeof(float), // Number of bytes to copy
        cudaMemcpyHostToDevice // Direction of the copy
    );

    // Configure and Launch the Kernel.
    int threadPerBlock = 4;
    int numberOfBlocks = 1;

    vectorAdd<<<numberOfBlocks, threadPerBlock>>>(
        d_A, d_B, d_C, N
    );

    // Wait for GPU computatuion to finish before accessing on host.
    cudaDeviceSynchronize();
   
    // Copy the result from GPU to CPU.
    cudaMemcpy(
        C, // Destination pointer in CPU memory
        d_C, // Source pointer in GPU memory
        N * sizeof(float), // Number of bytes to copy
        cudaMemcpyDeviceToHost // Direction of the copy
    );

    // Display results on CPU.
    printf("Vector addition results:\n");
    
    for (int i = 0; i < N; i++) {
        printf("%f + %f = %f\n", A[i], B[i], C[i]);
    }
    

    // Release GPU memory.
    cudaFree(d_A);
    cudaFree(d_B);
    cudaFree(d_C);
    // WE set the pointer to nullptr after freeing the memory to avoid dangling pointer issues.
    d_A = nullptr;
    d_B = nullptr;
    d_C = nullptr;

    return 0;
}