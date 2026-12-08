#include<cstdio>
#include<cuda_runtime.h>

__global__ void vector_add(
    float* A,
    float* B,
    float* C,
    int N
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    // Check if the thread index is within the bounds of the array.
    if (idx < N) {
        C[idx] = A[idx] + B[idx];
    }
}

int main() {

    // Define the Input data on the CPU.
    const int N = 1000;

    // Host (CPU) arrays.
    float A[N];
    float B[N];
    float C[N];

    // Initialize Input arrays on the CPU.
    for (int i = 0; i < N; i++) {
        A[i] = static_cast<float>(i + 1); // A = [1.0, 2.0, ..., N]
        B[i] = static_cast<float>(i + 1) * 10; // B = [10.0, 20.0, ..., 10*N]
    }

    // Declare pointers for GPU Memory.
    float *d_A = nullptr;
    float *d_B = nullptr;
    float *d_C = nullptr;
    
    // Memory allocation on the GPU.
    cudaMalloc(&d_A, N * sizeof(float));
    cudaMalloc(&d_B, N * sizeof(float));
    cudaMalloc(&d_C, N * sizeof(float));

    // Copy data from Host(CPU) to Device(GPU).
    cudaMemcpy(
        d_A,
        A,
        N * sizeof(float),
        cudaMemcpyHostToDevice
    );

    cudaMemcpy(
        d_B,
        B,
        N * sizeof(float),
        cudaMemcpyHostToDevice
    );

    // Define the number of threads per block and number of blocks here.
    int threadsPerBlock = 256;
    int numberOfBlocks = (N + threadsPerBlock - 1) / threadsPerBlock;

    // Launch the GPU kernel.
    vector_add<<<numberOfBlocks, threadsPerBlock>>>(d_A, d_B, d_C, N);

    // Wait for the GPU to finish before accessing on host.
    cudaDeviceSynchronize();

    // Copy the result from Device (GPU) to Host(CPU).
    cudaMemcpy(
        C,
        d_C,
        N * sizeof(float),
        cudaMemcpyDeviceToHost
    );

    // Display a few results.
    printf("Vector Addition Results:\n");

    for (int i = 0; i < N; i++) {
        printf(
            "%.1f + %.1f = %.1f\n",
            A[i], B[i], C[i]
        );
    }
/*
    printf("\nLast element:\n");
    printf(
        "%.1f + %.1f = %.1f\n",
        A[N - 1], B[N - 1], C[N - 1]
    );
*/
    // Free the GPU allocated memory.
    cudaFree(d_A);
    cudaFree(d_B);
    cudaFree(d_C);

    // Set them to nullptr to avoid dangling pointers.
    d_A = nullptr;
    d_B = nullptr;
    d_C = nullptr;

    return 0;
}