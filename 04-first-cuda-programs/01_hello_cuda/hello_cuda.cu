#include <cstdio>

// Kernel function executed on GPU.
// hello() is a Kernel funtion that is executed on the GPU. It is defined with the __global__ qualifier, which indicates that it can be called from the host (CPU) and will execute on the device (GPU). The function prints "Hello from GPU!" to the console using printf, which is supported in CUDA device code.
__global__ void hello () {
    printf("Hello from GPU!\n");
}

// Main is handled by CPU 
int main () {
    // Launch GPU kernel with 1 block and 1 thread.
    hello<<<1, 1>>>();

    // It makes CPU wait for GPU to finish before exiting the program.
    cudaDeviceSynchronize();

    return 0;
}