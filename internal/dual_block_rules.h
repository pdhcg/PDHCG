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

#pragma once

#include <math.h>
#include <stdlib.h>

/* What the devices share of the exact dual block (docs/algorithm.md). */

#define DUAL_BLOCK_RELAXATION 1.8
#define DUAL_BLOCK_CLAMPED_STEP 0.003 /* step of a variable at its bound, relative to a free one */
#define DUAL_BLOCK_CURVATURE_FLOOR 0.01
#define DUAL_BLOCK_FIRST_UPDATE 20
#define DUAL_BLOCK_UPDATE_GROWTH 1.2
#define DUAL_BLOCK_MAX_STEP_CHANGE 5.0
#define DUAL_BLOCK_DIAGONAL_SHIFT 1e-10

/* scale = 1 / H_ii, with diag(R'MR) in scale on entry. A nearly flat variable would get a huge step, so H_ii is bounded
   below by a multiple of |A_i|^2, in the units given by tr(H) / |A|_F^2. */
static inline void dual_block_scales(int n, const double *diagonal, const double *column_norms, double *scale)
{
    double trace = 0.0, norm_A = 0.0;
    for (int i = 0; i < n; ++i)
    {
        trace += scale[i] + diagonal[i];
        norm_A += column_norms[i];
    }
    double least = DUAL_BLOCK_CURVATURE_FLOOR * (trace > 0.0 && norm_A > 0.0 ? trace / norm_A : 1.0);
    for (int i = 0; i < n; ++i)
    {
        double curvature = fmax(scale[i] + diagonal[i], least * column_norms[i]);
        scale[i] = curvature > 0.0 ? 1.0 / curvature : 1.0;
    }
}

static inline int dual_block_compare(const void *a, const void *b)
{
    double x = *(const double *)a, y = *(const double *)b;
    return (x > y) - (x < y);
}

/* 1 / median(scale * D) over the curved variables; 0 without any. */
static inline double dual_block_curvature_tau(int n, const double *diagonal, const double *scale)
{
    double *curvature = (double *)malloc(((size_t)n + 1) * sizeof(double));
    double typical = 0.0;
    int count = 0;
    if (!curvature)
        return 0.0;
    for (int i = 0; i < n; ++i)
        if (diagonal[i] > 0.0)
            curvature[count++] = scale[i] * diagonal[i];
    if (count > 0)
    {
        qsort(curvature, (size_t)count, sizeof(double), dual_block_compare);
        typical = curvature[count / 2];
    }
    free(curvature);
    return typical > 0.0 ? 1.0 / typical : 0.0;
}

/* Balances the primal and dual motion |dx|_{T^-1} and |K'dv|_T of a step, both without tau. */
static inline double dual_block_next_tau(double tau, double primal, double dual)
{
    double ratio = primal / dual / tau;
    if (!(ratio > 0.0) || !isfinite(ratio))
        return tau;
    return tau * sqrt(fmax(1.0 / DUAL_BLOCK_MAX_STEP_CHANGE, fmin(ratio, DUAL_BLOCK_MAX_STEP_CHANGE)));
}
