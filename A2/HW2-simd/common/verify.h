#ifndef VERIFY_H
#define VERIFY_H

#include <stdio.h>
#include <math.h>
#define TOLERANCE 1e-3f

/* Verify two arrays are equal within tolerance */
static inline int verify_arrays(const float *expected, const float *actual, size_t n, const char *name) {
    int errors = 0;
    for (size_t i = 0; i < n; i++) {
        float diff = fabsf(expected[i] - actual[i]);
        float rel_err = (fabsf(expected[i]) > 1e-10f) ? diff / fabsf(expected[i]) : diff;
        
        if (rel_err > TOLERANCE) {
            if (errors < 5) {
                printf("  ERROR at index %zu: expected %.6f, got %.6f (rel_err=%.2e)\n",
                       i, expected[i], actual[i], rel_err);
            }
            errors++;
        }
    }
    
    if (errors == 0) {
        printf("PASS: %s\n", name);
        return 1;
    } else {
        printf("FAIL: %s (%d errors)\n", name, errors);
        return 0;
    }
}

/* Verify two scalar values are equal within tolerance */
static inline int verify_scalar(float expected, float actual, const char *name) {
    float diff = fabsf(expected - actual);
    float rel_err = (fabsf(expected) > 1e-10f) ? diff / fabsf(expected) : diff;
    
    if (rel_err > TOLERANCE) {
        printf("FAIL: %s (expected %.6f, got %.6f, rel_err=%.2e)\n",
               name, expected, actual, rel_err);
        return 0;
    } else {
        printf("PASS: %s (result=%.6f)\n", name, actual);
        return 1;
    }
}

#endif /* VERIFY_H */
