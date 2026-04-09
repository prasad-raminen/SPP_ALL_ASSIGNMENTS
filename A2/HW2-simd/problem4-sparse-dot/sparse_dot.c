/*
 * Problem 4: Sparse Vector Dot Product
 *
 * Implement SIMD-optimized sparse dot product using gather operations.
 *
 * Sparse format:
 *   values[]:  Non-zero values (contiguous)
 *   indices[]: Positions in dense vector
 *   nnz:       Number of non-zeros
 *
 * Operation: result = sum(values[i] * dense[indices[i]])
 *
 * This is the core operation in Sparse Matrix-Vector multiply (SpMV).
 *
 * Your task:
 * 1. Implement sparse_dot_simd() using AVX2 or AVX-512 gather intrinsics
 * 2. (Bonus) Implement sparse_dot_simd_fma() with FMA
 *
 * Useful intrinsics:
 *
 *   AVX2 (8 floats per vector):
 *     __m256 _mm256_load_ps(float const *mem)     - Load 8 floats
 *     __m256i _mm256_load_si256(__m256i const *mem) - Load 8 ints
 *     __m256 _mm256_i32gather_ps(float const *base, __m256i idx, int scale)
 *            - Gather 8 floats using indices, scale=4 for float
 *     __m256 _mm256_mul_ps(__m256 a, __m256 b)    - Multiply vectors
 *     __m256 _mm256_add_ps(__m256 a, __m256 b)    - Add vectors
 *     __m256 _mm256_fmadd_ps(__m256 a, __m256 b, __m256 c) - a*b + c
 *     __m256 _mm256_setzero_ps(void)              - Zero vector
 *
 *   AVX-512 (16 floats per vector):
 *     __m512 _mm512_load_ps(float const *mem)     - Load 16 floats
 *     __m512i _mm512_load_si512(void const *mem)  - Load 16 ints
 *     __m512 _mm512_i32gather_ps(__m512i idx, float const *base, int scale)
 *            - Gather 16 floats using indices, scale=4 for float
 *     __m512 _mm512_fmadd_ps(__m512 a, __m512 b, __m512 c) - a*b + c
 *     float _mm512_reduce_add_ps(__m512)          - Reduce to scalar
 *
 * Compiler flags:
 *   AVX2:    gcc -O3 -mavx2 -mfma -o sparse_dot sparse_dot.c
 *   AVX-512: gcc -O3 -mavx512f -mavx512dq -mfma -o sparse_dot sparse_dot.c
 */

#include <stdio.h>
#include <stdlib.h>
#include <immintrin.h>
#include "../common/timing.h"
#include "../common/verify.h"

#define DENSE_SIZE (1 << 20)  /* Size of dense vector */
#define NNZ (1 << 18)         /* Number of non-zeros (25% density) */

static float *dense;
static float *sparse_values;
static int *sparse_indices;

/* =================================================================
 * SCALAR VERSION (Reference - DO NOT MODIFY)
 * ================================================================= */
float sparse_dot_scalar(const float *values, const int *indices,
                        size_t nnz, const float *dense) {
    float sum = 0.0f;
    for (size_t i = 0; i < nnz; i++) {
        sum += values[i] * dense[indices[i]];
    }
    return sum;
}

/* =================================================================
 * SIMD version with gather using AVX2
 * ================================================================= */
float sparse_dot_simd(const float *values, const int *indices,
                      size_t nnz, const float *dense) {
#ifdef __AVX2__
    size_t i = 0;
    __m256 sum_vec = _mm256_setzero_ps();
    
    /* Process 8 elements at a time using gather */
    for (i = 0; i + 7 < nnz; i += 8) {
        /* Load 8 sparse values */
        __m256 vals = _mm256_load_ps(&values[i]);
        
        /* Load 8 indices */
        __m256i idx = _mm256_load_si256((const __m256i*)&indices[i]);
        
        /* Gather 8 floats from dense array using indices */
        __m256 dense_vals = _mm256_i32gather_ps(dense, idx, 4);  /* scale=4 for float */
        
        /* Multiply and accumulate */
        __m256 prod = _mm256_mul_ps(vals, dense_vals);
        sum_vec = _mm256_add_ps(sum_vec, prod);
    }
    
    /* Horizontal reduction: 8 floats -> 1 float */
    __m128 low = _mm256_castps256_ps128(sum_vec);
    __m128 high = _mm256_extractf128_ps(sum_vec, 1);
    __m128 sum128 = _mm_add_ps(low, high);
    
    /* Further reduce 4 floats -> 1 float */
    sum128 = _mm_hadd_ps(sum128, sum128);
    sum128 = _mm_hadd_ps(sum128, sum128);
    float sum = _mm_cvtss_f32(sum128);
    
    /* Handle remainder with scalar code */
    for (; i < nnz; i++) {
        sum += values[i] * dense[indices[i]];
    }
    
    return sum;
#elif defined(__AVX512F__)
    size_t i = 0;
    __m512 sum_vec = _mm512_setzero_ps();
    
    /* Process 16 elements at a time using gather */
    for (i = 0; i + 15 < nnz; i += 16) {
        /* Load 16 sparse values */
        __m512 vals = _mm512_load_ps(&values[i]);
        
        /* Load 16 indices */
        __m512i idx = _mm512_load_si512(&indices[i]);
        
        /* Gather 16 floats from dense array using indices */
        __m512 dense_vals = _mm512_i32gather_ps(idx, dense, 4);  /* scale=4 for float */
        
        /* Multiply and accumulate */
        __m512 prod = _mm512_mul_ps(vals, dense_vals);
        sum_vec = _mm512_add_ps(sum_vec, prod);
    }
    
    /* Horizontal reduction: 16 floats -> 1 float */
    float sum = _mm512_reduce_add_ps(sum_vec);
    
    /* Handle remainder with scalar code */
    for (; i < nnz; i++) {
        sum += values[i] * dense[indices[i]];
    }
    
    return sum;
#else
    /* Fallback to scalar version */
    return sparse_dot_scalar(values, indices, nnz, dense);
#endif
}

/* =================================================================
 * BONUS: SIMD with gather and FMA
 * ================================================================= */
float sparse_dot_simd_fma(const float *values, const int *indices,
                          size_t nnz, const float *dense) {
#if defined(__AVX2__) && defined(__FMA__)
    size_t i = 0;
    __m256 sum_vec = _mm256_setzero_ps();
    
    /* Process 8 elements at a time using gather and FMA */
    for (i = 0; i + 7 < nnz; i += 8) {
        /* Load 8 sparse values */
        __m256 vals = _mm256_load_ps(&values[i]);
        
        /* Load 8 indices */
        __m256i idx = _mm256_load_si256((const __m256i*)&indices[i]);
        
        /* Gather 8 floats from dense array using indices */
        __m256 dense_vals = _mm256_i32gather_ps(dense, idx, 4);  /* scale=4 for float */
        
        /* FMA: vals * dense_vals + sum_vec */
        sum_vec = _mm256_fmadd_ps(vals, dense_vals, sum_vec);
    }
    
    /* Horizontal reduction: 8 floats -> 1 float */
    __m128 low = _mm256_castps256_ps128(sum_vec);
    __m128 high = _mm256_extractf128_ps(sum_vec, 1);
    __m128 sum128 = _mm_add_ps(low, high);
    
    /* Further reduce 4 floats -> 1 float */
    sum128 = _mm_hadd_ps(sum128, sum128);
    sum128 = _mm_hadd_ps(sum128, sum128);
    float sum = _mm_cvtss_f32(sum128);
    
    /* Handle remainder with scalar code */
    for (; i < nnz; i++) {
        sum += values[i] * dense[indices[i]];
    }
    
    return sum;
#elif defined(__AVX512F__)
    size_t i = 0;
    __m512 sum_vec = _mm512_setzero_ps();
    
    /* Process 16 elements at a time using gather and FMA */
    for (i = 0; i + 15 < nnz; i += 16) {
        /* Load 16 sparse values */
        __m512 vals = _mm512_load_ps(&values[i]);
        
        /* Load 16 indices */
        __m512i idx = _mm512_load_si512(&indices[i]);
        
        /* Gather 16 floats from dense array using indices */
        __m512 dense_vals = _mm512_i32gather_ps(idx, dense, 4);  /* scale=4 for float */
        
        /* FMA: vals * dense_vals + sum_vec */
        sum_vec = _mm512_fmadd_ps(vals, dense_vals, sum_vec);
    }
    
    /* Horizontal reduction: 16 floats -> 1 float */
    float sum = _mm512_reduce_add_ps(sum_vec);
    
    /* Handle remainder with scalar code */
    for (; i < nnz; i++) {
        sum += values[i] * dense[indices[i]];
    }
    
    return sum;
#else
    /* Fallback to regular SIMD version */
    return sparse_dot_simd(values, indices, nnz, dense);
#endif
}

/* Wrapper functions for benchmarking */
static float result_scalar, result_simd, result_fma;

static double bench_scalar(void) {
    result_scalar = sparse_dot_scalar(sparse_values, sparse_indices, NNZ, dense);
    return result_scalar;
}

static double bench_simd(void) {
    result_simd = sparse_dot_simd(sparse_values, sparse_indices, NNZ, dense);
    return result_simd;
}

static double bench_fma(void) {
    result_fma = sparse_dot_simd_fma(sparse_values, sparse_indices, NNZ, dense);
    return result_fma;
}

int main(int argc, char *argv[]) {
    printf("=== Problem 4: Sparse Vector Dot Product ===\n");
    printf("Dense vector size: %d elements (%.2f MB)\n",
           DENSE_SIZE, (double)DENSE_SIZE * sizeof(float) / (1024 * 1024));
    printf("Sparse non-zeros:  %d elements (%.1f%% density)\n\n",
           NNZ, 100.0 * NNZ / DENSE_SIZE);

    dense = alloc_aligned(DENSE_SIZE);
    sparse_values = alloc_aligned(NNZ);
    sparse_indices = alloc_aligned_int(NNZ);

    srand(42);
    init_random(dense, DENSE_SIZE);
    init_random(sparse_values, NNZ);

    for (size_t i = 0; i < NNZ; i++) {
        sparse_indices[i] = rand() % DENSE_SIZE;
    }

    result_scalar = sparse_dot_scalar(sparse_values, sparse_indices, NNZ, dense);

    printf("--- Correctness Tests ---\n");
    result_simd = sparse_dot_simd(sparse_values, sparse_indices, NNZ, dense);
    verify_scalar(result_scalar, result_simd, "sparse_dot_simd");

    result_fma = sparse_dot_simd_fma(sparse_values, sparse_indices, NNZ, dense);
    verify_scalar(result_scalar, result_fma, "sparse_dot_simd_fma");
    printf("\n");

    printf("--- Performance Benchmarks ---\n");
    size_t flops = 2 * (size_t)NNZ;  /* 1 mul + 1 add per element */
    double t_scalar = benchmark_gflops(bench_scalar, "scalar", flops);
    double t_simd = benchmark_gflops(bench_simd, "SIMD+gather", flops);
    double t_fma = benchmark_gflops(bench_fma, "SIMD+gather+FMA", flops);
    printf("\n");

    printf("--- Speedup Summary ---\n");
    print_speedup(t_scalar, t_simd, "scalar", "SIMD+gather");
    print_speedup(t_scalar, t_fma, "scalar", "SIMD+gather+FMA");

    printf("\n--- Notes ---\n");
    printf("Gather has higher latency than contiguous loads.\n");
    printf("Speedup depends on cache behavior and index distribution.\n");

    free(dense);
    free(sparse_values);
    free(sparse_indices);

    return 0;
}
