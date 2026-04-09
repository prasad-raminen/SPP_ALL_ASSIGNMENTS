#ifndef COMMON_H
#define COMMON_H

#include <stdio.h>
#include <stdlib.h>
#include <cuda_runtime.h>

// ---------------------------------------------------------------------------
// Error checking macro
// ---------------------------------------------------------------------------
#define CHECK_CUDA(call)                                                       \
    do {                                                                       \
        cudaError_t err = (call);                                              \
        if (err != cudaSuccess) {                                              \
            fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__,  \
                    cudaGetErrorString(err));                                   \
            exit(EXIT_FAILURE);                                                \
        }                                                                      \
    } while (0)

// ---------------------------------------------------------------------------
// GPU timer using CUDA events
// ---------------------------------------------------------------------------
typedef struct {
    cudaEvent_t start;
    cudaEvent_t stop;
} GpuTimer;

static inline void timer_create(GpuTimer *t) {
    CHECK_CUDA(cudaEventCreate(&t->start));
    CHECK_CUDA(cudaEventCreate(&t->stop));
}

static inline void timer_destroy(GpuTimer *t) {
    CHECK_CUDA(cudaEventDestroy(t->start));
    CHECK_CUDA(cudaEventDestroy(t->stop));
}

static inline void timer_start(GpuTimer *t) {
    CHECK_CUDA(cudaEventRecord(t->start, 0));
}

static inline void timer_stop(GpuTimer *t) {
    CHECK_CUDA(cudaEventRecord(t->stop, 0));
    CHECK_CUDA(cudaEventSynchronize(t->stop));
}

static inline float timer_elapsed_ms(GpuTimer *t) {
    float ms;
    CHECK_CUDA(cudaEventElapsedTime(&ms, t->start, t->stop));
    return ms;
}

// ---------------------------------------------------------------------------
// Random initialization helpers
// ---------------------------------------------------------------------------
static inline void fill_random(float *arr, int n) {
    for (int i = 0; i < n; i++)
        arr[i] = ((float)rand() / RAND_MAX) * 2.0f - 1.0f;  // [-1, 1]
}

static inline void fill_zeros(float *arr, int n) {
    for (int i = 0; i < n; i++)
        arr[i] = 0.0f;
}

#endif // COMMON_H
