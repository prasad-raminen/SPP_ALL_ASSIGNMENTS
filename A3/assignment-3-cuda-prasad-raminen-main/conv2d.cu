#include "common.h"
#include <math.h>
#include <string.h>

// Block dimensions for kernel launch
#define BX 16
#define BY 16

// ---------------------------------------------------------------------------
// CPU reference implementation (for verification)
// ---------------------------------------------------------------------------
void conv2d_cpu(const float *input_padded, const float *filter,
                const float *bias, float *output,
                int C_in, int H_padded, int W_padded,
                int C_out, int K, int stride,
                int H_out, int W_out) {
    for (int oc = 0; oc < C_out; oc++) {
        for (int oh = 0; oh < H_out; oh++) {
            for (int ow = 0; ow < W_out; ow++) {
                float sum = bias ? bias[oc] : 0.0f;
                for (int ic = 0; ic < C_in; ic++) {
                    for (int kh = 0; kh < K; kh++) {
                        for (int kw = 0; kw < K; kw++) {
                            int ih = oh * stride + kh;
                            int iw = ow * stride + kw;
                            sum += input_padded[ic * H_padded * W_padded +
                                                ih * W_padded + iw] *
                                   filter[oc * (C_in * K * K) +
                                          ic * (K * K) + kh * K + kw];
                        }
                    }
                }
                output[oc * H_out * W_out + oh * W_out + ow] = sum;
            }
        }
    }
}

// ===========================================================================
// TODO: Implement the CUDA convolution kernel
//
// Each thread computes ONE output element out[oc][oh][ow].
//   - oc = blockIdx.z
//   - oh = blockIdx.y * blockDim.y + threadIdx.y
//   - ow = blockIdx.x * blockDim.x + threadIdx.x
//
// The input has already been zero-padded on the host side, so you do NOT
// need to handle padding in the kernel. The padded input has dimensions
// (C_in, H_padded, W_padded) where H_padded = H + 2*pad, W_padded = W + 2*pad.
//
// For the output element (oc, oh, ow), accumulate:
//   sum += input_padded[ic][oh*stride + kh][ow*stride + kw] * filter[oc][ic][kh][kw]
// over all ic in [0, C_in), kh in [0, K), kw in [0, K).
//
// Don't forget the bounds check: the grid may be larger than the output, so
// make sure oh < H_out and ow < W_out before computing/writing.
// ===========================================================================
__global__ void conv2d_kernel(const float *__restrict__ input_padded, const float *__restrict__ filter,
                              const float *__restrict__ bias, float *__restrict__ output,
                              int C_in, int H_padded, int W_padded,
                              int C_out, int K, int stride,
                              int H_out, int W_out) {
    // Each thread computes ONE output element: out[oc][oh][ow]
    int oc = blockIdx.z;
    int oh = blockIdx.y * blockDim.y + threadIdx.y;
    int ow = blockIdx.x * blockDim.x + threadIdx.x;

    // Bounds check: grid may be larger than the output
    if (oh >= H_out || ow >= W_out) return;

    // Initialize accumulator with bias
    float sum = bias ? bias[oc] : 0.0f;

    // Accumulate over all input channels and kernel positions
    for (int ic = 0; ic < C_in; ic++) {
        for (int kh = 0; kh < K; kh++) {
            for (int kw = 0; kw < K; kw++) {
                int ih = oh * stride + kh;
                int iw = ow * stride + kw;
                // input_padded layout: [ic][ih][iw]
                float in_val = input_padded[ic * H_padded * W_padded +
                                            ih * W_padded + iw];
                // filter layout: [oc][ic][kh][kw]
                float flt_val = filter[oc * (C_in * K * K) +
                                       ic * (K * K) +
                                       kh * K + kw];
                sum += in_val * flt_val;
            }
        }
    }

    // Write result: output layout: [oc][oh][ow]
    output[oc * H_out * W_out + oh * W_out + ow] = sum;
}

// ---------------------------------------------------------------------------
// Main: argument parsing, memory management, kernel launch, verification
// ---------------------------------------------------------------------------
int main(int argc, char **argv) {
    // Test cases from real CNN architectures
    typedef struct { const char *name; int C_in, H, W, C_out, K, stride, pad; } TestCase;
    TestCase tests[] = {
        {"AlexNet Conv1",  3,   224, 224, 64,  11, 4, 2},
        {"ResNet Conv2",   64,  56,  56,  64,  3,  1, 1},
        {"VGG Conv3",      128, 56,  56,  256, 3,  1, 1},
    };
    int num_tests = sizeof(tests) / sizeof(tests[0]);

    srand(42);

    for (int t = 0; t < num_tests; t++) {
        TestCase tc = tests[t];
        int C_in = tc.C_in, H = tc.H, W = tc.W;
        int C_out = tc.C_out, K = tc.K, stride = tc.stride, pad = tc.pad;
        int H_padded = H + 2 * pad;
        int W_padded = W + 2 * pad;
        int H_out = (H + 2 * pad - K) / stride + 1;
        int W_out = (W + 2 * pad - K) / stride + 1;

        printf("\n=== %s: C_in=%d, H=%d, W=%d, C_out=%d, K=%d, stride=%d, pad=%d ===\n",
               tc.name, C_in, H, W, C_out, K, stride, pad);
        printf("Output size: %d x %d x %d\n", C_out, H_out, W_out);

        // Host allocations
        int input_size      = C_in * H * W;
        int input_pad_size  = C_in * H_padded * W_padded;
        int filter_size     = C_out * C_in * K * K;
        int bias_size       = C_out;
        int output_size     = C_out * H_out * W_out;

        float *h_input      = (float *)malloc(input_size * sizeof(float));
        float *h_input_pad  = (float *)calloc(input_pad_size, sizeof(float));
        float *h_filter     = (float *)malloc(filter_size * sizeof(float));
        float *h_bias       = (float *)malloc(bias_size * sizeof(float));
        float *h_output     = (float *)malloc(output_size * sizeof(float));
        float *h_output_ref = (float *)malloc(output_size * sizeof(float));

        fill_random(h_input, input_size);
        fill_random(h_filter, filter_size);
        fill_random(h_bias, bias_size);

        // Pre-pad the input on the host: copy input into center of padded array
        for (int ic = 0; ic < C_in; ic++) {
            for (int ih = 0; ih < H; ih++) {
                memcpy(&h_input_pad[ic * H_padded * W_padded +
                                    (ih + pad) * W_padded + pad],
                       &h_input[ic * H * W + ih * W],
                       W * sizeof(float));
            }
        }

        // CPU reference
        conv2d_cpu(h_input_pad, h_filter, h_bias, h_output_ref,
                   C_in, H_padded, W_padded, C_out, K, stride, H_out, W_out);

        // Device allocations
        float *d_input_pad, *d_filter, *d_bias, *d_output;
        CHECK_CUDA(cudaMalloc(&d_input_pad, input_pad_size * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_filter, filter_size * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_bias, bias_size * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_output, output_size * sizeof(float)));

        // Host-to-device copies
        CHECK_CUDA(cudaMemcpy(d_input_pad, h_input_pad,
                              input_pad_size * sizeof(float),
                              cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_filter, h_filter,
                              filter_size * sizeof(float),
                              cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_bias, h_bias,
                              bias_size * sizeof(float),
                              cudaMemcpyHostToDevice));

        // Kernel launch configuration
        dim3 block(BX, BY, 1);
        dim3 grid((W_out + BX - 1) / BX,
                  (H_out + BY - 1) / BY,
                  C_out);

        // Warmup run
        conv2d_kernel<<<grid, block>>>(d_input_pad, d_filter, d_bias, d_output,
                                       C_in, H_padded, W_padded,
                                       C_out, K, stride, H_out, W_out);
        CHECK_CUDA(cudaDeviceSynchronize());

        // Timed runs
        GpuTimer timer;
        timer_create(&timer);
        int num_runs = 10;
        float total_ms = 0.0f;

        for (int r = 0; r < num_runs; r++) {
            timer_start(&timer);
            conv2d_kernel<<<grid, block>>>(d_input_pad, d_filter, d_bias,
                                           d_output,
                                           C_in, H_padded, W_padded,
                                           C_out, K, stride, H_out, W_out);
            timer_stop(&timer);
            total_ms += timer_elapsed_ms(&timer);
        }

        float avg_ms = total_ms / num_runs;
        double flops = 2.0 * C_out * H_out * W_out * C_in * K * K;
        double gflops = flops / (avg_ms * 1e6);

        printf("Kernel time: %.3f ms (avg of %d runs)\n", avg_ms, num_runs);
        printf("GFLOPS: %.2f\n", gflops);

        timer_destroy(&timer);

        // Device-to-host copy
        CHECK_CUDA(cudaMemcpy(h_output, d_output,
                              output_size * sizeof(float),
                              cudaMemcpyDeviceToHost));

        // Verification
        float max_err = 0.0f;
        for (int i = 0; i < output_size; i++) {
            float err = fabsf(h_output[i] - h_output_ref[i]);
            if (err > max_err) max_err = err;
        }
        printf("Verification: %s (max error = %.2e)\n",
               max_err < 1e-3 ? "PASS" : "FAIL", max_err);

        // Cleanup
        free(h_input); free(h_input_pad); free(h_filter);
        free(h_bias); free(h_output); free(h_output_ref);
        CHECK_CUDA(cudaFree(d_input_pad));
        CHECK_CUDA(cudaFree(d_filter));
        CHECK_CUDA(cudaFree(d_bias));
        CHECK_CUDA(cudaFree(d_output));
    }

    return 0;
}
