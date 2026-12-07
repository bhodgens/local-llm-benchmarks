// Minimal STREAM-triad + D2D copy probe for the V100 (matches the metric
// QuixiAI/nvdriver reports: 768 MiB Triad, 512 MiB D2D).
#include <cstdio>
#include <cuda_runtime.h>

__global__ void triad(float *a, const float *b, const float *c, float s, size_t n) {
    size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
    size_t stride = (size_t)gridDim.x * blockDim.x;
    for (; i < n; i += stride) a[i] = b[i] + s * c[i];
}

int main() {
    cudaDeviceProp p; cudaGetDeviceProperties(&p, 0);
    printf("GPU: %s  SMs=%d  clock=%.0f MHz  mem=%.0f MHz  bus=%d-bit\n",
           p.name, p.multiProcessorCount, p.clockRate / 1000.0,
           p.memoryClockRate / 1000.0, p.memoryBusWidth);
    size_t bytes = 768ull << 20, n = bytes / sizeof(float);
    float *a, *b, *c;
    cudaMalloc(&a, bytes); cudaMalloc(&b, bytes); cudaMalloc(&c, bytes);
    cudaMemset(b, 1, bytes); cudaMemset(c, 2, bytes);
    int blocks = p.multiProcessorCount * 8, threads = 256;
    for (int i = 0; i < 3; i++) triad<<<blocks, threads>>>(a, b, c, 1.5f, n); // warmup
    cudaDeviceSynchronize();
    cudaEvent_t s, e; cudaEventCreate(&s); cudaEventCreate(&e);
    float best = 1e9f;
    for (int i = 0; i < 5; i++) {
        cudaEventRecord(s);
        triad<<<blocks, threads>>>(a, b, c, 1.5f, n);
        cudaEventRecord(e); cudaEventSynchronize(e);
        float ms; cudaEventElapsedTime(&ms, s, e);
        if (ms < best) best = ms;
    }
    printf("Triad 768MiB: %.1f GB/s (%.3f ms)\n", 3.0 * bytes / (best * 1e6), best);

    size_t cb = 512ull << 20;
    float *d1, *d2; cudaMalloc(&d1, cb); cudaMalloc(&d2, cb); cudaMemset(d1, 3, cb);
    cudaMemcpy(d2, d1, cb, cudaMemcpyDeviceToDevice);
    best = 1e9f;
    for (int i = 0; i < 5; i++) {
        cudaEventRecord(s);
        cudaMemcpy(d2, d1, cb, cudaMemcpyDeviceToDevice);
        cudaEventRecord(e); cudaEventSynchronize(e);
        float ms; cudaEventElapsedTime(&ms, s, e);
        if (ms < best) best = ms;
    }
    printf("D2D copy 512MiB: %.1f GB/s (%.3f ms)\n", 2.0 * cb / (best * 1e6), best);
    return 0;
}
