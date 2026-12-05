#include<cstdio>

__global__ void hello() {

    // Calculate the global thread index based on block and thread indices

    // blockIdx.x is the index of the block in the grid
    // blockDim.x is the number of threads per block, 
    // threadIdx.x is the index of the thread within its block. 

    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    printf("Block: %d | Thread: %d | Global: %d\n", blockIdx.x, threadIdx.x, idx);
}

int main() {
    hello<<<3, 4>>>();

    cudaDeviceSynchronize();

    return 0;
}