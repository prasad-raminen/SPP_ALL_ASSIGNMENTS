/*
 * Problem 3: AXPY (A*X Plus Y)
 *
 * Implement SIMD-optimized AXPY: Y[i] = a * X[i] + Y[i]
 *
 * This is a fundamental BLAS Level-1 operation used in linear algebra.
 *
 * Your task:
 * 1. Implement axpy_simd() using AVX2 or AVX-512 intrinsics
 * 2. (Bonus) Implement axpy_simd_fma() using FMA instructions
 *
 * Useful intrinsics:
 *
 *   AVX2 (8 floats per vector):
 *     __m256 _mm256_set1_ps(float a)              - Broadcast scalar to 8 lanes
 *     __m256 _mm256_load_ps(float const *mem)     - Load 8 floats
 *     __m256 _mm256_store_ps(float *mem, __m256)  - Store 8 floats
 *     __m256 _mm256_mul_ps(__m256 a, __m256 b)    - Multiply vectors
 *     __m256 _mm256_add_ps(__m256 a, __m256 b)    - Add vectors
 *     __m256 _mm256_fmadd_ps(__m256 a, __m256 b, __m256 c) - a*b + c
 *
 *   AVX-512 (16 floats per vector):
 *     __m512 _mm512_set1_ps(float a)              - Broadcast scalar to 16 lanes
 *     __m512 _mm512_load_ps(float const *mem)     - Load 16 floats
 *     __m512 _mm512_store_ps(float *mem, __m512)  - Store 16 floats
 *     __m512 _mm512_mul_ps(__m512 a, __m512 b)    - Multiply vectors
 *     __m512 _mm512_add_ps(__m512 a, __m512 b)    - Add vectors
 *     __m512 _mm512_fmadd_ps(__m512 a, __m512 b, __m512 c) - a*b + c
 *
 * Compiler flags:
 *   AVX2:    gcc -O3 -mavx2 -mfma -o axpy axpy.c
 *   AVX-512: gcc -O3 -mavx512f -mavx512dq -mfma -o axpy axpy.c
 */

#include <stdio.h>
#include <stdlib.h>
#include <immintrin.h>
#include "../common/timing.h"
#include "../common/verify.h"

#define N (1 << 20)

static float *X, *Y_scalar, *Y_simd, *Y_fma;
static float alpha = 2.5f;

/* =================================================================
 * SCALAR VERSION (Reference - DO NOT MODIFY)
 * ================================================================= */
#pragma GCC optimize("no-tree-vectorize")
void axpy_scalar(float a, const float *X, float *Y, size_t n) {
    for (size_t i = 0; i < n; i++) {
        Y[i] = a * X[i] + Y[i];
    }
}

/* =================================================================
 * SIMD version using AVX2
 * ================================================================= */
void axpy_simd(float a, const float *X, float *Y, size_t n) {
#ifdef __AVX2__
    size_t i = 0;
    __m256 alpha_vec = _mm256_set1_ps(a);  /* Broadcast scalar to all lanes */
    
    /* Process 32 floats at a time (4x unroll) */
    for (i = 0; i + 31 < n; i += 32) {
        __m256 x0 = _mm256_load_ps(&X[i]);
        __m256 y0 = _mm256_load_ps(&Y[i]);
        __m256 result0 = _mm256_add_ps(_mm256_mul_ps(alpha_vec, x0), y0);
        _mm256_store_ps(&Y[i], result0);

        __m256 x1 = _mm256_load_ps(&X[i + 8]);
        __m256 y1 = _mm256_load_ps(&Y[i + 8]);
        __m256 result1 = _mm256_add_ps(_mm256_mul_ps(alpha_vec, x1), y1);
        _mm256_store_ps(&Y[i + 8], result1);

        __m256 x2 = _mm256_load_ps(&X[i + 16]);
        __m256 y2 = _mm256_load_ps(&Y[i + 16]);
        __m256 result2 = _mm256_add_ps(_mm256_mul_ps(alpha_vec, x2), y2);
        _mm256_store_ps(&Y[i + 16], result2);

        __m256 x3 = _mm256_load_ps(&X[i + 24]);
        __m256 y3 = _mm256_load_ps(&Y[i + 24]);
        __m256 result3 = _mm256_add_ps(_mm256_mul_ps(alpha_vec, x3), y3);
        _mm256_store_ps(&Y[i + 24], result3);
    }
    
    /* Handle remaining vectors */
    for (; i + 7 < n; i += 8) {
        __m256 x = _mm256_load_ps(&X[i]);
        __m256 y = _mm256_load_ps(&Y[i]);
        __m256 prod = _mm256_mul_ps(alpha_vec, x);
        __m256 result = _mm256_add_ps(prod, y);
        _mm256_store_ps(&Y[i], result);
    }
    
    /* Handle remainder with scalar code */
    for (; i < n; i++) {
        Y[i] = a * X[i] + Y[i];
    }
#elif defined(__AVX512F__)
    size_t i = 0;
    __m512 alpha_vec = _mm512_set1_ps(a);  /* Broadcast scalar to all lanes */
    
    /* Process 16 floats at a time */
    for (i = 0; i + 15 < n; i += 16) {
        __m512 x = _mm512_load_ps(&X[i]);
        __m512 y = _mm512_load_ps(&Y[i]);
        __m512 prod = _mm512_mul_ps(alpha_vec, x);
        __m512 result = _mm512_add_ps(prod, y);
        _mm512_store_ps(&Y[i], result);
    }
    
    /* Handle remainder with scalar code */
    for (; i < n; i++) {
        Y[i] = a * X[i] + Y[i];
    }
#else
    /* Fallback to scalar version */
    axpy_scalar(a, X, Y, n);
#endif
}

/* =================================================================
 * BONUS: SIMD with FMA
 * ================================================================= */
void axpy_simd_fma(float a, const float *X, float *Y, size_t n) {
#if defined(__AVX2__) && defined(__FMA__)
    size_t i = 0;
    __m256 alpha_vec = _mm256_set1_ps(a);  /* Broadcast scalar to all lanes */
    
    /* Process 32 floats at a time (4x unroll) using FMA */
    for (i = 0; i + 31 < n; i += 32) {
        __m256 x0 = _mm256_load_ps(&X[i]);
        __m256 y0 = _mm256_load_ps(&Y[i]);
        _mm256_store_ps(&Y[i], _mm256_fmadd_ps(alpha_vec, x0, y0));

        __m256 x1 = _mm256_load_ps(&X[i + 8]);
        __m256 y1 = _mm256_load_ps(&Y[i + 8]);
        _mm256_store_ps(&Y[i + 8], _mm256_fmadd_ps(alpha_vec, x1, y1));

        __m256 x2 = _mm256_load_ps(&X[i + 16]);
        __m256 y2 = _mm256_load_ps(&Y[i + 16]);
        _mm256_store_ps(&Y[i + 16], _mm256_fmadd_ps(alpha_vec, x2, y2));

        __m256 x3 = _mm256_load_ps(&X[i + 24]);
        __m256 y3 = _mm256_load_ps(&Y[i + 24]);
        _mm256_store_ps(&Y[i + 24], _mm256_fmadd_ps(alpha_vec, x3, y3));
    }
    
    /* Handle remaining vectors */
    for (; i + 7 < n; i += 8) {
        __m256 x = _mm256_load_ps(&X[i]);
        __m256 y = _mm256_load_ps(&Y[i]);
        __m256 result = _mm256_fmadd_ps(alpha_vec, x, y);
        _mm256_store_ps(&Y[i], result);
    }
    
    /* Handle remainder with scalar code */
    for (; i < n; i++) {
        Y[i] = a * X[i] + Y[i];
    }
#elif defined(__AVX512F__)
    size_t i = 0;
    __m512 alpha_vec = _mm512_set1_ps(a);  /* Broadcast scalar to all lanes */
    
    /* Process 16 floats at a time using FMA */
    for (i = 0; i + 15 < n; i += 16) {
        __m512 x = _mm512_load_ps(&X[i]);
        __m512 y = _mm512_load_ps(&Y[i]);
        __m512 result = _mm512_fmadd_ps(alpha_vec, x, y);  /* a*x + y */
        _mm512_store_ps(&Y[i], result);
    }
    
    /* Handle remainder with scalar code */
    for (; i < n; i++) {
        Y[i] = a * X[i] + Y[i];
    }
#else
    /* Fallback to regular SIMD version */
    axpy_simd(a, X, Y, n);
#endif
}

/* Wrapper functions for benchmarking */
static double bench_scalar(void) {
    copy_array(Y_scalar, Y_simd, N);
    axpy_scalar(alpha, X, Y_simd, N);
    return Y_simd[0];
}

static double bench_simd(void) {
    copy_array(Y_scalar, Y_simd, N);
    axpy_simd(alpha, X, Y_simd, N);
    return Y_simd[0];
}

static double bench_fma(void) {
    copy_array(Y_scalar, Y_fma, N);
    axpy_simd_fma(alpha, X, Y_fma, N);
    return Y_fma[0];
}

int main(int argc, char *argv[]) {
    printf("=== Problem 3: AXPY (Y = a*X + Y) ===\n");
    printf("Array size: %d elements (%.2f MB per array)\n",
           N, (double)N * sizeof(float) / (1024 * 1024));
    printf("Scalar alpha = %.2f\n\n", alpha);

    X = alloc_aligned(N);
    Y_scalar = alloc_aligned(N);
    Y_simd = alloc_aligned(N);
    Y_fma = alloc_aligned(N);

    srand(42);
    init_random(X, N);
    init_random(Y_scalar, N);

    float *Y_ref = alloc_aligned(N);
    copy_array(Y_scalar, Y_ref, N);
    axpy_scalar(alpha, X, Y_ref, N);

    printf("--- Correctness Tests ---\n");

    copy_array(Y_scalar, Y_simd, N);
    axpy_simd(alpha, X, Y_simd, N);
    verify_arrays(Y_ref, Y_simd, N, "axpy_simd");

    copy_array(Y_scalar, Y_fma, N);
    axpy_simd_fma(alpha, X, Y_fma, N);
    verify_arrays(Y_ref, Y_fma, N, "axpy_simd_fma");
    printf("\n");

    printf("--- Performance Benchmarks ---\n");
    size_t flops = 2 * (size_t)N;  /* 1 mul + 1 add per element */
    double t_scalar = benchmark_gflops(bench_scalar, "scalar", flops);
    double t_simd = benchmark_gflops(bench_simd, "SIMD", flops);
    double t_fma = benchmark_gflops(bench_fma, "SIMD+FMA", flops);
    printf("\n");

    printf("--- Speedup Summary ---\n");
    print_speedup(t_scalar, t_simd, "scalar", "SIMD");
    print_speedup(t_scalar, t_fma, "scalar", "SIMD+FMA");

    free(X);
    free(Y_scalar);
    free(Y_simd);
    free(Y_fma);
    free(Y_ref);

    return 0;
}
