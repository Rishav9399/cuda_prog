#include<cstdio>
#include<cstdlib>
#include<cuda_runtime.h>

int main() {

    // 1. Create an array in CPU memory.
    float A[4] = {10, 20, 30, 40};

    // Create a pointer for GPU memory.
    float* d_A = nullptr;

    // 3. Allocate GPU memory.
    cudaMalloc(&d_A, 4 * sizeof(float));

    // 4. Copy data from CPU to GPU.
    cudaMemcpy(
        d_A, // Destination pointer in GPU memory
        A, // Source pointer in CPU memory
        4 * sizeof(float), // Number of bytes to copy
        cudaMemcpyHostToDevice // Direction of the copy
    );

    // 5. We would execute our GPU Kernel here.
    // We bhave not executed it yet.

    // 3. We should copy tyhe computed result back here.
    // We have not yet.

    printf("Data copied to GPU successfully!\n");

    // Release GPU memory.
    cudaFree(d_A);
    // WE set the pointer to nullptr after freeing the memory to avoid dangling pointer issues.
    d_A = nullptr;

    return 0;
}