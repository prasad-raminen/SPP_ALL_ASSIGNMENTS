#ifndef TIMING_H
#define TIMING_H

#include <time.h>
#include <stdlib.h>
#include <string.h>

/* Allocate 64-byte aligned memory for SIMD operations */
static inline float *alloc_aligned(size_t n) {
    float *ptr = NULL;
    if (posix_memalign((void**)&ptr, 64, n * sizeof(float)) != 0) {
        fprintf(stderr, "Memory allocation failed\n");
        exit(1);
    }
    return ptr;
}

/* Allocate 64-byte aligned memory for integers */
static inline int *alloc_aligned_int(size_t n) {
    int *ptr = NULL;
    if (posix_memalign((void**)&ptr, 64, n * sizeof(int)) != 0) {
        fprintf(stderr, "Memory allocation failed\n");
        exit(1);
    }
    return ptr;
}

/* Initialize array with random values */
static inline void init_random(float *arr, size_t n) {
    for (size_t i = 0; i < n; i++) {
        arr[i] = (float)rand() / RAND_MAX;
    }
}

/* Copy array */
static inline void copy_array(const float *src, float *dst, size_t n) {
    memcpy(dst, src, n * sizeof(float));
}

/* Get current time in seconds */
static inline double get_time(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

/* Benchmark a function and return execution time */
static inline double benchmark_gflops(double (*func)(void), const char *name, size_t flops) {
    const int warmup = 3;
    const int trials = 10;
    double min_time = 1e9;
    
    /* Warmup */
    for (int i = 0; i < warmup; i++) {
        func();
    }
    
    /* Benchmark */
    for (int i = 0; i < trials; i++) {
        double start = get_time();
        func();
        double end = get_time();
        double elapsed = end - start;
        if (elapsed < min_time) {
            min_time = elapsed;
        }
    }
    
    double gflops = (double)flops / min_time / 1e9;
    printf("%-20s: %.6f sec  %.2f GFLOPS\n", name, min_time, gflops);
    
    return min_time;
}

/* Print speedup between two implementations */
static inline void print_speedup(double time1, double time2, const char *name1, const char *name2) {
    double speedup = time1 / time2;
    printf("Speedup (%s vs %s): %.2fx\n", name2, name1, speedup);
}

#endif /* TIMING_H */
