/*
Copyright 2026 Hongpei Li

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

        http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
*/

#include "device/cuda/checks.h"
#include "pdhcg_psd_cone.h"

#include <cuda_runtime.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>

static int test_batched_projection(void)
{
    const double sqrt_two = 1.41421356237309504880;
    const int order[] = {2, 2, 3};
    const int start[] = {0, 3, 6};
    double host[] = {
        1.0,
        2.0 * sqrt_two,
        1.0,
        2.0,
        -sqrt_two,
        2.0,
        1.0,
        2.0 * sqrt_two,
        3.0 * sqrt_two,
        4.0,
        6.0 * sqrt_two,
        9.0,
        -3.0,
    };
    const double expected[] = {
        1.5,
        1.5 * sqrt_two,
        1.5,
        2.0,
        -sqrt_two,
        2.0,
        1.0,
        2.0 * sqrt_two,
        3.0 * sqrt_two,
        4.0,
        6.0 * sqrt_two,
        9.0,
        -3.0,
    };
    double *device = NULL;
    cudaMalloc(&device, sizeof(host));
    cudaMemcpy(device, host, sizeof(host), cudaMemcpyHostToDevice);

    psd_projection_runtime_t *runtime = create_psd_projection_runtime(start, order, 3, 0);
    project_psd_cones(runtime, device, NULL, NULL, NULL);
    cudaMemcpy(host, device, sizeof(host), cudaMemcpyDeviceToHost);

    int passed = 1;
    for (int slot = 0; slot < 13; ++slot)
        if (!isfinite(host[slot]) || fabs(host[slot] - expected[slot]) > 1e-10)
            passed = 0;

    free_psd_projection_runtime(runtime);
    cudaFree(device);
    return passed;
}

static int test_large_diagonal_projection(void)
{
    const int order = 33;
    const int packed_length = order * (order + 1) / 2;
    double *host = (double *)calloc((size_t)packed_length, sizeof(double));
    double *device = NULL;
    if (!host)
        return 0;

    int slot = 0;
    for (int col = 0; col < order; ++col)
    {
        for (int row = col; row < order; ++row)
        {
            if (row == col)
                host[slot] = col % 2 == 0 ? -(double)(col + 1) : (double)(col + 1);
            ++slot;
        }
    }

    cudaMalloc(&device, (size_t)packed_length * sizeof(double));
    cudaMemcpy(device, host, (size_t)packed_length * sizeof(double), cudaMemcpyHostToDevice);
    const int start = 0;
    psd_projection_runtime_t *runtime = create_psd_projection_runtime(&start, &order, 1, 0);
    project_psd_cones(runtime, device, NULL, NULL, NULL);
    cudaMemcpy(host, device, (size_t)packed_length * sizeof(double), cudaMemcpyDeviceToHost);

    int passed = 1;
    slot = 0;
    for (int col = 0; col < order; ++col)
    {
        for (int row = col; row < order; ++row)
        {
            double expected = row == col && col % 2 == 1 ? (double)(col + 1) : 0.0;
            if (!isfinite(host[slot]) || fabs(host[slot] - expected) > 1e-9 * (1.0 + expected))
                passed = 0;
            ++slot;
        }
    }

    free_psd_projection_runtime(runtime);
    cudaFree(device);
    free(host);
    return passed;
}

static double spectral_value(int index, int block, int input)
{
    return (double)((index + block + input) % 5 - 2);
}

static void make_spectral_input(double *input,
                                double *expected,
                                double *tolerance,
                                int length,
                                const int *starts,
                                const int *orders,
                                int count,
                                int version)
{
    for (int slot = 0; slot < length; ++slot)
    {
        input[slot] = expected[slot] = -987.25 - slot % 7;
        tolerance[slot] = 0.0;
    }
    for (int block = 0; block < count; ++block)
    {
        int n = orders[block];
        double norm_v_squared = (double)n * (n + 1) * (2 * n + 1) / 6.0;
        double weighted = 0.0, positive_weighted = 0.0, norm_squared = 0.0;
        double scale = ldexp(1.0, 20 * (block % 3 - 1));
        for (int i = 0; i < n; ++i)
        {
            double lambda = spectral_value(i, block, version);
            double weight = (double)(i + 1) * (i + 1) / norm_v_squared;
            weighted += weight * lambda;
            positive_weighted += weight * fmax(lambda, 0.0);
            norm_squared += lambda * lambda;
        }
        /* H = I - 2 vv^T/(v^T v), v_i = i+1: both H diag(lambda) H
           and its exact PSD projection are available without an eigensolver. */
        int slot = starts[block];
        for (int col = 0; col < n; ++col)
            for (int row = col; row < n; ++row, ++slot)
            {
                double a = spectral_value(row, block, version);
                double b = spectral_value(col, block, version);
                double factor = (double)(row + 1) * (col + 1) / norm_v_squared;
                double packing = row == col ? 1.0 : sqrt(2.0);
                input[slot] = scale * packing *
                    ((row == col ? a : 0.0) + factor * (4.0 * weighted - 2.0 * (a + b)));
                a = fmax(a, 0.0);
                b = fmax(b, 0.0);
                expected[slot] = scale * packing *
                    ((row == col ? a : 0.0) + factor * (4.0 * positive_weighted - 2.0 * (a + b)));
                tolerance[slot] = 1e-10 * scale * fmax(1.0, sqrt(norm_squared));
            }
    }
}

static int test_spectral_batch(const char *name, const int *pattern, int pattern_length, int count)
{
    int *orders = (int *)malloc((size_t)count * sizeof(int));
    int *starts = (int *)malloc((size_t)count * sizeof(int));
    int length = 3;
    for (int block = count - 1; block >= 0; --block)
    {
        orders[block] = pattern[block % pattern_length];
        starts[block] = length;
        length += orders[block] * (orders[block] + 1) / 2 + 1 + block % 3;
    }
    length += 5;
    size_t bytes = (size_t)length * sizeof(double);
    double *input = (double *)malloc(bytes);
    double *expected = (double *)malloc(bytes);
    double *tolerance = (double *)malloc(bytes);
    double *output = (double *)malloc(bytes);
    double *source = NULL, *vector = NULL, *observed = NULL;
    CUDA_CHECK(cudaMalloc(&source, bytes));
    CUDA_CHECK(cudaMalloc(&vector, bytes));
    CUDA_CHECK(cudaMalloc(&observed, bytes));
    cudaStream_t stream = NULL;
    CUDA_CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    psd_projection_runtime_t *runtime = create_psd_projection_runtime(starts, orders, count, 0);
    int passed = 1;
    /* Reuse one runtime across default/nondefault/default streams and check
       idempotence on the nondefault stream. Copies test both stream dependencies. */
    for (int pass = 0; pass < 3; ++pass)
    {
        make_spectral_input(input, expected, tolerance, length, starts, orders, count, pass);
        cudaStream_t execution_stream = pass == 1 ? stream : NULL;
        CUDA_CHECK(cudaMemcpyAsync(source, input, bytes, cudaMemcpyHostToDevice, execution_stream));
        CUDA_CHECK(cudaMemcpyAsync(vector, source, bytes, cudaMemcpyDeviceToDevice, execution_stream));
        CUDA_CHECK(cudaMemcpyAsync(observed, source, bytes, cudaMemcpyDeviceToDevice, execution_stream));
        bool reflect = pass != 1;
        project_psd_cones(runtime, vector, reflect ? observed : NULL, reflect ? source : NULL, execution_stream);
        if (pass == 1)
            project_psd_cones(runtime, vector, NULL, NULL, execution_stream);
        CUDA_CHECK(cudaMemcpyAsync(output, vector, bytes, cudaMemcpyDeviceToHost, execution_stream));
        CUDA_CHECK(cudaStreamSynchronize(execution_stream));
        for (int slot = 0; slot < length; ++slot)
            if (!isfinite(output[slot]) || fabs(output[slot] - expected[slot]) > tolerance[slot])
            {
                fprintf(stderr, "%s pass=%d slot=%d: %.17g, expected %.17g, tolerance %.3g\n",
                        name, pass, slot, output[slot], expected[slot], tolerance[slot]);
                passed = 0;
                break;
            }
        if (reflect)
            for (int block = 0; block < count; ++block)
                for (int slot = starts[block]; slot < starts[block] + orders[block] * (orders[block] + 1) / 2; ++slot)
                    expected[slot] = 2.0 * expected[slot] - input[slot];
        CUDA_CHECK(cudaMemcpyAsync(output, observed, bytes, cudaMemcpyDeviceToHost, execution_stream));
        CUDA_CHECK(cudaStreamSynchronize(execution_stream));
        for (int slot = 0; slot < length; ++slot)
            if (!isfinite(output[slot]) || fabs(output[slot] - (reflect ? expected[slot] : input[slot])) > 2.0 * tolerance[slot])
            {
                fprintf(stderr, "%s reflection pass=%d slot=%d: %.17g, expected %.17g\n",
                        name, pass, slot, output[slot], reflect ? expected[slot] : input[slot]);
                passed = 0;
                break;
            }
        CUDA_CHECK(cudaMemcpyAsync(output, source, bytes, cudaMemcpyDeviceToHost, execution_stream));
        CUDA_CHECK(cudaStreamSynchronize(execution_stream));
        for (int slot = 0; slot < length; ++slot)
            if (output[slot] != input[slot])
                passed = 0;
    }
    free_psd_projection_runtime(runtime);
    CUDA_CHECK(cudaStreamDestroy(stream));
    CUDA_CHECK(cudaFree(observed));
    CUDA_CHECK(cudaFree(vector));
    CUDA_CHECK(cudaFree(source));
    free(output);
    free(tolerance);
    free(expected);
    free(input);
    free(starts);
    free(orders);
    printf("PSD known-spectrum %s: %s\n", name, passed ? "PASS" : "FAIL");
    return passed;
}

int main(void)
{
    int batched = test_batched_projection();
    int large = test_large_diagonal_projection();
    printf("PSD batched spectral projection:  %s\n", batched ? "PASS" : "FAIL");
    printf("PSD order-33 spectral projection: %s\n", large ? "PASS" : "FAIL");
    int passed = batched && large;
    const int orders[] = {2, 8, 16, 32};
    const int counts[] = {1025, 1025, 65, 257};
    for (int i = 0; i < 4; ++i)
    {
        char name[64];
        snprintf(name, sizeof(name), "order-%d batch-%d", orders[i], counts[i]);
        passed &= test_spectral_batch(name, &orders[i], 1, counts[i]);
    }
    const int mixed[] = {2, 3, 4, 8, 16, 32};
    const int mixed_packed[] = {2, 3, 4, 8};
    const int mixed_large[] = {2, 8, 33, 64};
    passed &= test_spectral_batch("mixed small orders", mixed, 6, 385);
    passed &= test_spectral_batch("mixed packed buckets", mixed_packed, 4, 4101);
    passed &= test_spectral_batch("mixed small and large orders", mixed_large, 4, 12);
    return passed ? 0 : 1;
}
