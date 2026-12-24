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

#include "cone_kernel_ops.h"
#include "utils.h"

#include <float.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>

static int check_known_projection(cone_type_t type, cone_proj_method_t method, int n,
                                  const double *input, const double *scaling, const double *q,
                                  const double *expected, const char *fixed, double alpha,
                                  double warm_start, double tolerance)
{
    const cone_kernel_ops_t *ops = type == CONE_POWER ? &pdhcg_power_cone_kernel_ops :
        type == CONE_EXPONENTIAL ? &pdhcg_exp_cone_kernel_ops :
        type == CONE_STANDARD_SOC ? &pdhcg_soc_cone_kernel_ops : &pdhcg_rsoc_cone_kernel_ops;
    if (!(q ? ops->project_diag_q[method] != NULL : ops->project[method] != NULL))
        return 1;

    const size_t count = (size_t)5 * n + PDHCG_CONE_WORKSPACE_STRIDE + 2;
    double *host = safe_calloc(count, sizeof(double));
    double scale = 0.0, input_scale = 0.0;
    for (int i = 0; i < n; ++i)
    {
        host[n + i] = scaling[i];
        host[2 * n + i] = q ? q[i] : 0.0;
        scale = fmax(scale, fabs(expected[i]));
        input_scale = fmax(input_scale, fabs(input[i]));
    }
    if (scale == 0.0)
        scale = input_scale;
    for (int i = 0; i < n; ++i)
        host[3 * n + i] = 0.25 * (i + 1) * fmax(scale, DBL_MIN) * scaling[i];
    host[5 * n] = warm_start;
    host[count - 2] = 0.7;
    host[count - 1] = alpha;

    double *device = NULL;
    int *indices = NULL;
    char *device_fixed = NULL;
    int index_data[2] = {0, n - 2};
    DEVICE_CHECK(pdhcg_device_allocate((void **)&device, count * sizeof(double)));
    DEVICE_CHECK(pdhcg_device_allocate((void **)&indices, sizeof(index_data)));
    DEVICE_CHECK(pdhcg_device_copy(device, host, count * sizeof(double), PDHCG_COPY_HOST_TO_DEVICE));
    DEVICE_CHECK(pdhcg_device_copy(indices, index_data, sizeof(index_data), PDHCG_COPY_HOST_TO_DEVICE));
    if (fixed)
    {
        DEVICE_CHECK(pdhcg_device_allocate((void **)&device_fixed, (size_t)n));
        DEVICE_CHECK(pdhcg_device_copy(device_fixed, fixed, (size_t)n, PDHCG_COPY_HOST_TO_DEVICE));
    }
    int pass = 1;
    /* Reuse the multiplier for the same input. The second call is projection-only. */
    for (int repeat = 0; repeat < 2; ++repeat)
    {
        for (int i = 0; i < n; ++i)
        {
            host[i] = input[i] * scaling[i];
            host[4 * n + i] = repeat ? -DBL_MAX : NAN;
        }
        DEVICE_CHECK(pdhcg_device_copy(device, host, (size_t)n * sizeof(double), PDHCG_COPY_HOST_TO_DEVICE));
        DEVICE_CHECK(pdhcg_device_copy(device + 4 * n, host + 4 * n,
                                       (size_t)n * sizeof(double), PDHCG_COPY_HOST_TO_DEVICE));
        if (q)
            ops->project_diag_q[method](device, repeat ? NULL : device + 4 * n,
                                        repeat ? NULL : device + 3 * n, device + n, device + 2 * n,
                                        device + count - 2, device + 5 * n, indices, indices + 1,
                                        device + count - 1, device_fixed, 1, NULL);
        else
            ops->project[method](device, repeat ? NULL : device + 4 * n,
                                 repeat ? NULL : device + 3 * n, device + n, device + 5 * n, indices, indices + 1,
                                 device + count - 1, device_fixed, 1, NULL);
        DEVICE_CHECK(pdhcg_device_synchronize());
        DEVICE_CHECK(pdhcg_device_copy(host, device, count * sizeof(double), PDHCG_COPY_DEVICE_TO_HOST));
        for (int i = 0; i < n; ++i)
        {
            double actual = host[i] / scaling[i];
            double reflected = host[4 * n + i] / scaling[i];
            double current = 0.25 * (i + 1) * fmax(scale, DBL_MIN) * scaling[i];
            double expected_reflection = 2.0 * expected[i] - current / scaling[i];
            double coordinate_scale = expected[i] != 0.0 ? fabs(expected[i]) : scale;
            double reflection_tolerance = 2.0 * tolerance * coordinate_scale +
                8.0 * DBL_EPSILON * (2.0 * fabs(expected[i]) + fabs(current / scaling[i]));
            if (!isfinite(actual) || fabs(actual - expected[i]) > tolerance * coordinate_scale ||
                (fixed && fixed[i] && host[i] != input[i] * scaling[i]) ||
                host[3 * n + i] != current ||
                (repeat == 0 && (!isfinite(reflected) ||
                 fabs(reflected - expected_reflection) > reflection_tolerance)) ||
                (repeat != 0 && host[4 * n + i] != -DBL_MAX))
            {
                fprintf(stderr, "projection KKT: type=%d method=%d diag=%d scale=%g alpha=%g "
                        "repeat=%d coordinate=%d actual=%.17g expected=%.17g "
                        "current=%.17g expected_current=%.17g reflection=%.17g expected_reflection=%.17g\n",
                        type, method, q != NULL, scale, alpha, repeat, i, actual, expected[i],
                        host[3 * n + i], current, reflected, expected_reflection);
                pass = 0;
                break;
            }
        }
    }
    DEVICE_CHECK(pdhcg_device_free(device_fixed));
    DEVICE_CHECK(pdhcg_device_free(indices));
    DEVICE_CHECK(pdhcg_device_free(device));
    free(host);
    return pass;
}

static int check_projection(cone_type_t type, cone_proj_method_t method, bool diagonal,
                            double magnitude, double multiplier, double alpha)
{
    const int n = type == CONE_POWER || type == CONE_EXPONENTIAL ? 3 : 7;
    double expected[7] = {0.0}, normal[7] = {0.0}, input[7], scaling[7], q[7];
    const double tau = 0.7;
    if (type == CONE_POWER)
    {
        expected[0] = 1.2;
        expected[1] = 0.8;
        double boundary = exp(alpha * log(expected[0]) + (1.0 - alpha) * log(expected[1]));
        expected[2] = multiplier > 1.0 ? -boundary : boundary;
        normal[0] = -alpha * boundary / expected[0];
        normal[1] = -(1.0 - alpha) * boundary / expected[1];
        normal[2] = copysign(1.0, expected[2]);
    }
    else if (type == CONE_EXPONENTIAL)
    {
        double ratio = 4.0 * alpha - 2.0;
        expected[0] = ratio;
        expected[1] = 1.0;
        expected[2] = exp(ratio);
        normal[0] = expected[2];
        normal[1] = expected[2] * (1.0 - ratio);
        normal[2] = -1.0;
    }
    else
    {
        int length = type == CONE_STANDARD_SOC ? n - 1 : n - 2;
        double sum = 0.0;
        for (int i = 0; i < length; ++i)
        {
            expected[i] = (i % 2 ? -1.0 : 1.0) * (i + 1);
            sum += expected[i] * expected[i];
        }
        double factor = sqrt((type == CONE_STANDARD_SOC ? 1.0 : 2.0) / sum);
        for (int i = 0; i < length; ++i)
        {
            expected[i] *= factor;
            normal[i] = expected[i];
        }
        expected[n - 1] = 1.0;
        normal[n - 1] = -1.0;
        if (type == CONE_ROTATED_SOC)
        {
            expected[n - 2] = 1.0;
            normal[n - 2] = -1.0;
        }
    }

    for (int i = 0; i < n; ++i)
    {
        scaling[i] = exp2(0.5 * (i % 7 - 3));
        q[i] = diagonal ? 0.2 * (i % 5 + 1) : 0.0;
        /* At multiplier=1 the scalar input is exactly zero, the singular
           multiplier separating the positive and negative scalar branches. */
        if ((type == CONE_STANDARD_SOC || type == CONE_ROTATED_SOC) && multiplier == 1.0 &&
            i >= n - (type == CONE_STANDARD_SOC ? 1 : 2))
        {
            scaling[i] = 1.0;
            q[i] = 0.0;
        }
        double metric = scaling[i] * scaling[i] * (1.0 + tau * q[i]);
        /* M(r-p) is a positive outward normal at p, so p is the exact
           weighted projection. This oracle does not solve a root equation. */
        input[i] = magnitude * (expected[i] + multiplier * normal[i] / metric);
        expected[i] *= magnitude;
    }
    return check_known_projection(type, method, n, input, scaling, diagonal ? q : NULL,
                                   expected, NULL, alpha, 0.2, 2e-9);
}

static int check_exponential_boundaries(double magnitude)
{
    const double scaling[] = {1.0, 1.0, 1.0}, q[] = {0.3, 0.3, 0.3};
    double input[] = {0.0, magnitude, 0.0};
    /* For (0,1,0), r=-W(2)/2 and p=(r,1,exp(r))/(1+r*r+exp(2*r)).
       These constants were evaluated at 65-digit precision independently. */
    double expected[] = {-0.26510758620682622308 * magnitude,
                         0.62187632048041473711 * magnitude,
                         0.40603464167697002281 * magnitude};
    int pass = 1;
    for (int diagonal = 0; diagonal < 2; ++diagonal)
    {
        pass &= check_known_projection(CONE_EXPONENTIAL, PROJ_METHOD_THREAD, 3, input, scaling,
                                        diagonal ? q : NULL, expected, NULL, 0.0, 0.2, 2e-9);
    }
    /* With y fixed, (1,1,0)-(0,1,1) is an outward section normal. */
    const char fixed[] = {0, 1, 0};
    input[0] = magnitude;
    expected[0] = 0.0;
    expected[1] = expected[2] = magnitude;
    for (int diagonal = 0; diagonal < 2; ++diagonal)
        pass &= check_known_projection(CONE_EXPONENTIAL, PROJ_METHOD_THREAD, 3, input, scaling,
                                        diagonal ? q : NULL, expected, fixed, 0.0, 0.2, 2e-9);
    /* (1/2,(1-log(2))/2,-1/4) lies on the polar boundary. Nonexpansiveness
       bounds the projection of nearby inputs by their perturbation. Include
       a point farther outside the polar cone than the roundoff tolerance. */
    input[0] = 0.5 * magnitude;
    input[1] = 0.15342640972002733 * magnitude;
    expected[0] = expected[1] = expected[2] = 0.0;
    const double z[] = {nextafter(-0.25, -INFINITY), -0.25, nextafter(-0.25, INFINITY),
                        -0.25 * (1.0 - 1e-12)};
    for (int side = 0; side < 4; ++side)
        for (int diagonal = 0; diagonal < 2; ++diagonal)
        {
            input[2] = z[side] * magnitude;
            pass &= check_known_projection(CONE_EXPONENTIAL, PROJ_METHOD_THREAD, 3, input, scaling,
                                            diagonal ? q : NULL, expected, NULL, 0.0, 0.2,
                                            side == 3 ? 6e-13 : 64.0 * DBL_EPSILON);
        }
    return pass;
}

static int check_exponential_fixed_sections(void)
{
    const double scaling[] = {1.0, 1.0, 1.0}, uniform_q[] = {0.3, 0.3, 0.3};
    const char fixed_y[] = {0, 1, 0}, fixed_x[] = {1, 0, 0};
    const double input[] = {-40.0, 1.0, 0.0};
    /* The exact minimizer satisfies x+exp(2*x)=-40. Its correction to x
       is below one ulp, while the positive z=exp(x) must not be discarded. */
    const double expected[] = {-40.0, 1.0, exp(-40.0)};
    const double warm[] = {0.0, 0.2, exp(-40.0)};
    int pass = 1;
    for (int diagonal = 0; diagonal < 2; ++diagonal)
        for (int start = 0; start < 3; ++start)
            pass &= check_known_projection(CONE_EXPONENTIAL, PROJ_METHOD_THREAD, 3, input, scaling,
                                            diagonal ? uniform_q : NULL, expected, fixed_y, 0.0, warm[start], 2e-9);

    const double magnitudes[] = {1.0, 1e-30}, q[] = {0.2, 0.4, 1.1};
    for (int scale = 0; scale < 2; ++scale)
        for (int diagonal = 0; diagonal < 2; ++diagonal)
        {
            double point[] = {0.0, magnitudes[scale], 0.0};
            double wy = diagonal ? 1.0 + 0.7 * q[1] : 1.0;
            double wz = diagonal ? 1.0 + 0.7 * q[2] : 1.0;
            /* At fixed x=0 the section is 0<=y<=z, so weighted isotonic
               projection gives y=z=wy*m/(wy+wz), at every magnitude. */
            double projection[] = {0.0, wy * magnitudes[scale] / (wy + wz),
                                        wy * magnitudes[scale] / (wy + wz)};
            pass &= check_known_projection(CONE_EXPONENTIAL, PROJ_METHOD_THREAD, 3, point, scaling,
                                            diagonal ? q : NULL, projection, fixed_x, 0.0, 0.2, 2e-9);
        }
    const double origin[] = {0.0, 0.0, 0.0};
    for (int reverse = 0; reverse < 2; ++reverse)
        for (int diagonal = 0; diagonal < 2; ++diagonal)
        {
            double point[] = {0.0, reverse ? 0x1p54 : 1.0, reverse ? -1.0 : -0x1p54};
            double weights[] = {1.0, reverse ? 1.0 : 0x1p27, reverse ? 0x1p27 : 1.0};
            /* wy*y+wz*z cancels exactly in either weight order. A small
               coefficient must survive even when the other rounds to 1.
               Powers of two keep the cancellation exact with CUDA FMA too. */
            pass &= check_known_projection(CONE_EXPONENTIAL, PROJ_METHOD_THREAD, 3, point, weights,
                                            diagonal ? uniform_q : NULL, origin, fixed_x, 0.0, 0.2, 1e-15 / 0x1p54);
        }
    return pass;
}

static int check_soc_section(cone_type_t type, cone_proj_method_t method, double magnitude)
{
    const double scaling[] = {1.0, 1.0, 1.0, 1.0}, q[] = {0.3, 0.3, 0.3, 0.3};
    const char fixed[] = {1, 0, 0, 0};
    const double input[] = {0.0, magnitude, 0.1 * magnitude, 0.1 * magnitude};
    /* Symmetry gives s=t; in coordinates (v,sqrt(2)*s) this is the
       ordinary two-dimensional SOC projection, with u fixed separately at 0. */
    const double factor = type == CONE_ROTATED_SOC ? sqrt(2.0) : 1.0;
    const double v = 0.5 * (1.0 + 0.1 * factor);
    const double expected[] = {0.0, v * magnitude, v / factor * magnitude, v / factor * magnitude};
    int n = type == CONE_ROTATED_SOC ? 4 : 3;
    int pass = 1;
    for (int diagonal = 0; diagonal < 2; ++diagonal)
        pass &= check_known_projection(type, method, n, input, scaling, diagonal ? q : NULL,
                                        expected, fixed, 0.0, 0.2, 2e-9);
    return pass;
}

/* With its last entries fixed the section is a ball; equal weights only shorten v = (2, 3, 6) from 7 to the radius 3.5. */
static int check_ball_section(cone_type_t type, cone_proj_method_t method, double magnitude)
{
    const double scaling[] = {2.0, 2.0, 2.0, 1.0, 4.0}, q[] = {0.3, 0.3, 0.3, 5.0, 7.0};
    const char fixed[] = {0, 0, 0, 1, 1};
    const double s = type == CONE_ROTATED_SOC ? 3.5 * magnitude : 0.0;
    const double t = type == CONE_ROTATED_SOC ? 1.75 * magnitude : 3.5 * magnitude;
    const double input[] = {2.0 * magnitude, 3.0 * magnitude, 6.0 * magnitude, s, t};
    const double expected[] = {magnitude, 1.5 * magnitude, 3.0 * magnitude, s, t};
    int pass = 1;
    for (int diagonal = 0; diagonal < 2; ++diagonal)
        for (int inside = 0; inside < 2; ++inside)
            pass &= check_known_projection(type, method, 5, inside ? expected : input, scaling, diagonal ? q : NULL,
                                            expected, fixed, 0.0, 0.2, 1e-12);
    return pass;
}

static int check_near_pole_section(cone_type_t type, cone_proj_method_t method, double magnitude)
{
    const double scaling[] = {1.0, 1.0, 1.0, 1.0}, q[] = {0.3, 0.3, 0.3, 0.3};
    const char fixed[] = {1, 0, 0, 0};
    const double factor = type == CONE_ROTATED_SOC ? sqrt(2.0) : 1.0;
    int n = type == CONE_ROTATED_SOC ? 4 : 3;
    int pass = 1;
    for (int diagonal = 0; diagonal < 2; ++diagonal)
        for (int sign = -1; sign <= 1; sign += 2)
        {
            double metric = diagonal ? 1.0 + 0.7 * q[0] : 1.0;
            double warm = metric * (1.0 - sign * 2e-14);
            double z = 0.501 * (1.0 - warm / metric);
            double projected = 0.5 * (1.0 + z) * magnitude;
            double input[] = {0.0, magnitude, z * magnitude / factor, z * magnitude / factor};
            double expected[] = {0.0, projected, projected / factor, projected / factor};
            /* The remaining two-dimensional SOC has an exact closed form.
               Near the pole a rounded Newton step can leave the multiplier
               unchanged while division by metric-lambda loses 0.1% in z. */
            pass &= check_known_projection(type, method, n, input, scaling, diagonal ? q : NULL,
                                            expected, fixed, 0.0, warm, 2e-10);
        }
    if (type == CONE_ROTATED_SOC)
    {
        const char fixed_endpoint[] = {1, 0, 1, 0};
        const double input[] = {0.0, 1e12 * magnitude, 1e-12 * magnitude, -1e12 * magnitude};
        const double expected[] = {0.0, 1e-12 * magnitude, 1e-12 * magnitude, 0.5e-12 * magnitude};
        /* With s fixed, t=||v||^2/(2s). The stationarity formula for t
           subtracts two values near 1e12 and loses the entire endpoint. */
        for (int diagonal = 0; diagonal < 2; ++diagonal)
        {
            double metric = diagonal ? 1.0 + 0.7 * q[0] : 1.0;
            pass &= check_known_projection(type, method, n, input, scaling, diagonal ? q : NULL,
                                            expected, fixed_endpoint, 0.0, metric * 1e24, 2e-10);
        }
    }
    return pass;
}

int main(void)
{
    const cone_type_t types[] = {CONE_STANDARD_SOC, CONE_ROTATED_SOC, CONE_POWER, CONE_EXPONENTIAL};
    const cone_proj_method_t methods[] = {PROJ_METHOD_THREAD, PROJ_METHOD_WARP,
                                          PROJ_METHOD_BLOCK, PROJ_METHOD_GRID_WEIGHTED};
    const double magnitudes[] = {1e-6, 1.0, 1e6};
    const double multipliers[] = {0.1, 1.0, 16.0};
    const double alphas[] = {0.01, 0.3, 0.5, 0.9, 0.99};
    int pass = check_exponential_fixed_sections();
    for (int type = 0; type < 4; ++type)
        for (int method = 0; method < 4; ++method)
            for (int diagonal = 0; diagonal < 2; ++diagonal)
                for (int scale = 0; scale < 3; ++scale)
                    for (int multiplier = 0; multiplier < 3; ++multiplier)
                        for (int a = 0; a < (types[type] == CONE_POWER || types[type] == CONE_EXPONENTIAL ? 5 : 1); ++a)
                            pass &= check_projection(types[type], methods[method], diagonal != 0,
                                                      magnitudes[scale], multipliers[multiplier], alphas[a]);
    const double section_scales[] = {1e-16, 1.0, 1e6};
    for (int scale = 0; scale < 3; ++scale)
    {
        pass &= check_exponential_boundaries(magnitudes[scale]);
        for (int method = 0; method < 4; ++method)
            for (int type = 0; type < 2; ++type)
            {
                pass &= check_soc_section(types[type], methods[method], section_scales[scale]);
                pass &= check_ball_section(types[type], methods[method], section_scales[scale]);
                pass &= check_near_pole_section(types[type], methods[method], magnitudes[scale]);
            }
    }
    printf("weighted cone projection KKT (%s): %s\n", pdhcg_device_name(), pass ? "PASS" : "FAIL");
    return pass ? EXIT_SUCCESS : EXIT_FAILURE;
}
