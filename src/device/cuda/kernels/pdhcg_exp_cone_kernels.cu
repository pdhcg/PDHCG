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

#include "../checks.h"
#include "cone_kernel_ops.h"
#include "cone_projection_utils.h"
#include "pdhcg_exp_cone_kernels.h"
#include "utils.h"

#include <cuda_runtime.h>
#include <float.h>
#include <math.h>

__device__ static inline double exp_cone_root(double rho, const double *input, const double *scaling,
                                   double *derivative, double *projection)
{
    /* Project onto the ray (d1*rho, d2, d3*exp(rho)), rescaled to avoid
       exponential overflow. The ray coefficient is well-defined at rho = 0. */
    double e = exp(-fabs(rho));
    double v[3], first[3], second[3];
    if (rho >= 0.0)
    {
        v[0] = scaling[0] * rho * e;
        v[1] = scaling[1] * e;
        v[2] = scaling[2];
        first[0] = scaling[0] * (1.0 - rho) * e;
        first[1] = -v[1];
        first[2] = 0.0;
        second[0] = scaling[0] * (rho - 2.0) * e;
        second[1] = v[1];
        second[2] = 0.0;
    }
    else
    {
        v[0] = scaling[0] * rho;
        v[1] = scaling[1];
        v[2] = scaling[2] * e;
        first[0] = scaling[0];
        first[1] = 0.0;
        first[2] = v[2];
        second[0] = second[1] = 0.0;
        second[2] = v[2];
    }
    double scale = fmax(fabs(v[0]), fmax(v[1], v[2]));
    double dot = 0.0, norm2 = 0.0;
    for (int i = 0; i < 3; ++i)
    {
        v[i] /= scale;
        first[i] /= scale;
        second[i] /= scale;
        dot = fma(input[i], v[i], dot);
        norm2 = fma(v[i], v[i], norm2);
    }
    double coefficient = dot / norm2;
    if (coefficient < 0.0)
        coefficient = 0.0;
    for (int i = 0; i < 3; ++i)
        projection[i] = coefficient * v[i];
    /* Pairwise expansion of N' D - N <v,v'> avoids cancellation of the
       diagonal terms when the coordinate weights differ greatly. */
    double residual = 0.0;
    *derivative = 0.0;
    for (int i = 0; i < 2; ++i)
        for (int j = i + 1; j < 3; ++j)
        {
            double a = fma(input[i], v[j], -input[j] * v[i]);
            double b = fma(first[i], v[j], -first[j] * v[i]);
            double da = fma(input[i], first[j], -input[j] * first[i]);
            double db = fma(second[i], v[j], -second[j] * v[i]);
            residual = fma(a, b, residual);
            *derivative = fma(da, b, fma(a, db, *derivative));
        }
    return residual;
}

__device__ static inline void project_exp_cone_point(
    double r1, double r2, double r3, double d1, double d2, double d3, double *xo, double *yo, double *zo)
{
    const double E_CONST = 2.718281828459045;
    double rr1 = r1 / d1, rr2 = r2 / d2, rr3 = r3 / d3;

    if (rr2 > 0.0)
    {
        double ratio = rr1 / rr2;
        if (ratio < 700.0 && rr2 * exp(ratio) <= rr3)
        {
            *xo = r1;
            *yo = r2;
            *zo = r3;
            return;
        }
    }
    else if (rr2 == 0.0 && rr1 <= 0.0 && rr3 >= 0.0)
    {
        *xo = r1;
        *yo = r2;
        *zo = r3;
        return;
    }

    if (r1 > 0.0)
    {
        double ratio = (d2 * r2) / (d1 * r1);
        if (ratio < 700.0)
        {
            double lhs = d1 * r1 * exp(ratio);
            double rhs = E_CONST * d3 * r3;
            /* Allow roundoff at the polar boundary before entering Newton. */
            double tolerance = 8.0 * DBL_EPSILON * fmax(fabs(lhs), fabs(rhs));
            if (isfinite(lhs) && isfinite(rhs) && lhs + rhs <= tolerance)
            {
                *xo = 0.0;
                *yo = 0.0;
                *zo = 0.0;
                return;
            }
        }
    }
    else if (r1 == 0.0 && r2 <= 0.0 && r3 <= 0.0)
    {
        *xo = 0.0;
        *yo = 0.0;
        *zo = 0.0;
        return;
    }

    if (rr1 <= 0.0 && rr2 <= 0.0)
    {
        *xo = r1;
        *yo = 0.0;
        *zo = (rr3 < 0.0) ? 0.0 : r3;
        return;
    }

    double scale = fmax(fabs(r1), fmax(fabs(r2), fabs(r3)));
    double dmax = fmax(d1, fmax(d2, d3));
    const double input[] = {r1 / scale, r2 / scale, r3 / scale};
    const double scaling[] = {d1 / dmax, d2 / dmax, d3 / dmax};
    if (!(scaling[0] > 0.0 && scaling[1] > 0.0 && scaling[2] > 0.0))
    {
        *xo = *yo = *zo = NAN;
        return;
    }
    /* Start in the component with a positive ray coefficient and outward
       normal. For r2 <= 0, the stationary point lies to the right of 1-d2*r2/(d1*r1). */
    double rho = 0.0;
    if (r1 > 0.0 && r3 < 0.0)
        rho = log(d1) + log(r1) - log(d3) - log(-r3);
    else if (r2 > 0.0)
    {
        if (r1 < 0.0)
            rho = (r1 / r2) * (d2 / d1);
        if (r3 < 0.0)
        {
            double bound = log(d2) + log(r2) - log(d3) - log(-r3) - 1.0;
            if (rho > bound)
                rho = bound;
        }
        else if (r3 > 0.0)
        {
            double bound = log(r3) + log(d2) - log(r2) - log(d3);
            if (rho < bound)
                rho = bound;
        }
    }
    else
        rho = 1.0 - (d2 / d1) * (r2 / r1);
    if (rho < -DBL_MAX)
        rho = -DBL_MAX;
    else if (rho > DBL_MAX)
        rho = DBL_MAX;

    double derivative, projection[3];
    double f = exp_cone_root(rho, input, scaling, &derivative, projection);
    if (!isfinite(f))
    {
        *xo = *yo = *zo = NAN;
        return;
    }
    /* F is positive to the left of the physical root and negative to its
       right. Leaving the positive-coefficient/outward-normal component also brackets it. */
    double lo = rho, hi = rho;
    double direction = f > 0.0 ? 1.0 : -1.0;
    double step = direction * fmax(1.0, 0.125 * fabs(rho));
    for (int iteration = 0; iteration < 1024 && f != 0.0; ++iteration)
    {
        double next = fmax(-DBL_MAX, fmin(rho + step, DBL_MAX));
        if (next == rho)
            break;
        double trial[3], df;
        double value = exp_cone_root(next, input, scaling, &df, trial);
        if (!(trial[1] > 0.0) || (r2 > 0.0 && trial[2] < input[2]) || direction * value <= 0.0)
        {
            lo = fmin(rho, next);
            hi = fmax(rho, next);
            break;
        }
        rho = next;
        f = value;
        step *= 2.0;
    }
    if (!(lo < hi) && f != 0.0)
    {
        /* Unrepresentable data must not turn a failed root search into a projection. */
        *xo = *yo = *zo = NAN;
        return;
    }
    if (lo < hi)
    {
        rho = 0.5 * lo + 0.5 * hi;
        /* Limit Newton to 16 attempts; bisection guarantees the remaining progress. */
        for (int iteration = 0; iteration < 80; ++iteration)
        {
            f = exp_cone_root(rho, input, scaling, &derivative, projection);
            if (!(projection[1] > 0.0) || (r2 > 0.0 && projection[2] < input[2]))
                f = direction > 0.0 ? -INFINITY : INFINITY;
            if (f == 0.0)
                break;
            if (f > 0.0)
                lo = rho;
            else
                hi = rho;
            double next = rho - f / derivative;
            if (isfinite(f) && isfinite(derivative) && derivative < 0.0 && next == rho)
                break;
            double midpoint = 0.5 * lo + 0.5 * hi;
            if (midpoint == lo || midpoint == hi || iteration == 79)
                break;
            rho = iteration < 16 && derivative < 0.0 && isfinite(next) && next > lo && next < hi
                ? next : midpoint;
        }
    }
    *xo = scale * projection[0];
    *yo = scale * projection[1];
    *zo = scale * projection[2];
}

/* y-fixed cross-section of D K_exp: weighted 1D Newton-bisection on u = exp((rz/d_r)/y_eff). */
__device__ static inline void project_2d_exp_persp(
    double rz0, double ry, double rt0, double d_r, double d_y, double d_t, double *warm_start, double *rzo, double *rto)
{
    if (d_r <= 0.0 || d_y <= 0.0 || d_t <= 0.0)
    {
        *rzo = rz0;
        *rto = rt0;
        return;
    }
    double y_eff = ry / d_y;
    if (y_eff <= 0.0)
    {
        *rzo = (rz0 < 0.0) ? rz0 : 0.0;
        *rto = (rt0 > 0.0) ? rt0 : 0.0;
        return;
    }

    double arg = (rz0 / d_r) / y_eff;
    if (arg < 700.0)
    {
        double rhs = y_eff * d_t * exp(arg);
        if (rhs <= rt0)
        {
            *rzo = rz0;
            *rto = rt0;
            return;
        }
    }

    double a = d_t * d_t * y_eff;
    double b = d_t * rt0;
    double c = d_r * d_r * y_eff;
    double e = d_r * rz0;

    double u = *warm_start;
    double u_lo = 1e-30;
    double u_hi = 1.0;
    for (int g = 0; g < 200; ++g)
    {
        double lu = log(u_hi);
        double f_hi = a * u_hi * u_hi - b * u_hi + c * lu - e;
        if (isfinite(f_hi) && f_hi > 0.0)
            break;
        u_hi *= 4.0;
        if (u_hi > 1e150)
            break;
    }
    for (int g = 0; g < 200; ++g)
    {
        double lu = log(u_lo);
        double f_lo = a * u_lo * u_lo - b * u_lo + c * lu - e;
        if (isfinite(f_lo) && f_lo < 0.0)
            break;
        u_lo *= 0.25;
        if (u_lo < 1e-300)
            break;
    }
    if (u_lo >= u_hi)
    {
        *rzo = rz0;
        *rto = rt0;
        return;
    }

    if (!(u > u_lo && u < u_hi) || !isfinite(u))
        u = exp(0.5 * (log(u_lo) + log(u_hi)));

    for (int it = 0; it < 80; ++it)
    {
        double lu = log(u);
        double quadratic = a * u * u;
        double linear = b * u;
        double logarithmic = c * lu;
        double f = quadratic - linear + logarithmic - e;
        double residual_scale = fmax(fabs(quadratic), fmax(fabs(linear), fmax(fabs(logarithmic), fabs(e))));
        if (isfinite(f) && fabs(f) <= 16.0 * DBL_EPSILON * residual_scale)
            break;
        double df = 2.0 * a * u - b + c / u;
        if (f > 0.0)
            u_hi = u;
        else
            u_lo = u;
        double u_new;
        if (df > 1e-300 && isfinite(df) && isfinite(f))
        {
            u_new = u - f / df;
            if (u_new == u)
                break;
            if (!isfinite(u_new) || u_new <= u_lo || u_new >= u_hi)
                u_new = exp(0.5 * (log(u_lo) + log(u_hi)));
        }
        else
        {
            u_new = exp(0.5 * (log(u_lo) + log(u_hi)));
        }
        if (u_new <= u_lo || u_new >= u_hi)
            break;
        u = u_new;
    }
    *warm_start = u;
    *rzo = d_r * y_eff * log(u);
    *rto = d_t * y_eff * u;
}

__device__ static inline double exp_cone_boundary(double x, double y)
{
    if (!(y > 0.0))
        return x <= 0.0 ? 0.0 : INFINITY;
    double exponent = x / y;
    double log_value = log(y) + exponent;
    if (log_value >= log(DBL_MAX))
        return INFINITY;
    if (log_value <= log(DBL_MIN))
        return 0.0;
    return exp(log_value);
}

__device__ static inline bool exp_cone_contains_point(double x, double y, double z)
{
    if (y > 0.0 && z > 0.0)
    {
        double lhs = log(y) + x / y;
        double rhs = log(z);
        double tolerance = 64.0 * DBL_EPSILON * (1.0 + fabs(lhs) + fabs(rhs));
        return lhs <= rhs + tolerance;
    }
    return y == 0.0 && x <= 0.0 && z >= 0.0;
}

__device__ static inline double
exp_fixed_x_objective(double y, double x, double input_y, double input_z, double weight_y, double weight_z)
{
    double z = exp_cone_boundary(x, y);
    if (!isfinite(z))
        return INFINITY;
    double dy = y - input_y;
    double dz = z - input_z;
    return weight_y * dy * dy + weight_z * dz * dz;
}

__device__ static inline double
exp_fixed_z_objective(double y, double z, double input_x, double input_y, double weight_x, double weight_y)
{
    double x = y > 0.0 ? y * (log(z) - log(y)) : 0.0;
    double dx = x - input_x;
    double dy = y - input_y;
    return weight_x * dx * dx + weight_y * dy * dy;
}

__device__ static inline double exp_xz_log_violation(double y, double x, double z)
{
    if (!(y > 0.0) || !(z > 0.0))
        return x <= 0.0 ? -INFINITY : INFINITY;
    return log(y) + x / y - log(z);
}

__device__ static inline void project_exp_cone_section(double *point,
                                                       const double *rescaling,
                                                       const double *q_diag,
                                                       double tau,
                                                       double *warm_start,
                                                       int start,
                                                       const char *is_fixed)
{
    bool fixed_x = is_fixed[start + 0] != 0;
    bool fixed_y = is_fixed[start + 1] != 0;
    bool fixed_z = is_fixed[start + 2] != 0;
    double input_x = point[start + 0] / rescaling[start + 0];
    double input_y = point[start + 1] / rescaling[start + 1];
    double input_z = point[start + 2] / rescaling[start + 2];

    if (exp_cone_contains_point(input_x, input_y, input_z) || (fixed_x && fixed_y && fixed_z))
        return;

    double weight_x = cone_section_weight(rescaling, q_diag, tau, start + 0);
    double weight_y = cone_section_weight(rescaling, q_diag, tau, start + 1);
    double weight_z = cone_section_weight(rescaling, q_diag, tau, start + 2);
    double output_x = input_x;
    double output_y = input_y;
    double output_z = input_z;

    if (fixed_x && fixed_y)
    {
        output_z = fmax(input_z, exp_cone_boundary(input_x, input_y));
    }
    else if (fixed_y && fixed_z)
    {
        if (input_y == 0.0)
            output_x = fmin(input_x, 0.0);
        else
            output_x = fmin(input_x, input_y * (log(input_z) - log(input_y)));
    }
    else if (fixed_x && fixed_z)
    {
        if (input_z == 0.0)
        {
            output_y = 0.0;
        }
        else if (input_x > 0.0)
        {
            double center = input_x;
            double left = fmax(DBL_MIN, input_x / 1024.0);
            while (exp_xz_log_violation(left, input_x, input_z) <= 0.0 && left > DBL_MIN)
                left *= 0.5;
            double lo = left;
            double hi = center;
            for (int iteration = 0; iteration < 100; ++iteration)
            {
                double mid = 0.5 * lo + 0.5 * hi;
                if (mid == lo || mid == hi)
                    break;
                if (exp_xz_log_violation(mid, input_x, input_z) > 0.0)
                    lo = mid;
                else
                    hi = mid;
            }
            double lower = 0.5 * (lo + hi);

            lo = center;
            hi = fmax(2.0 * center, input_z);
            while (exp_xz_log_violation(hi, input_x, input_z) < 0.0 && hi < DBL_MAX / 4.0)
                hi *= 2.0;
            for (int iteration = 0; iteration < 100; ++iteration)
            {
                double mid = 0.5 * lo + 0.5 * hi;
                if (mid == lo || mid == hi)
                    break;
                if (exp_xz_log_violation(mid, input_x, input_z) <= 0.0)
                    lo = mid;
                else
                    hi = mid;
            }
            double upper = 0.5 * (lo + hi);
            output_y = fmin(fmax(input_y, lower), upper);
        }
        else
        {
            double lo = 0.0;
            double hi = fmax(1.0, fmax(input_z, fabs(input_x)));
            while (exp_xz_log_violation(hi, input_x, input_z) < 0.0 && hi < DBL_MAX / 4.0)
                hi *= 2.0;
            for (int iteration = 0; iteration < 100; ++iteration)
            {
                double mid = 0.5 * lo + 0.5 * hi;
                if (mid == lo || mid == hi)
                    break;
                if (exp_xz_log_violation(mid, input_x, input_z) <= 0.0)
                    lo = mid;
                else
                    hi = mid;
            }
            output_y = fmin(fmax(input_y, 0.0), 0.5 * (lo + hi));
        }
    }
    else if (fixed_y)
    {
        if (!(input_y > 0.0))
        {
            output_x = fmin(input_x, 0.0);
            output_z = fmax(input_z, 0.0);
        }
        else
        {
            double effective_x = sqrt(weight_x);
            double effective_y = sqrt(weight_y);
            double effective_z = sqrt(weight_z);
            double scaled_x;
            double scaled_z;
            project_2d_exp_persp(effective_x * input_x,
                                 effective_y * input_y,
                                 effective_z * input_z,
                                 effective_x,
                                 effective_y,
                                 effective_z,
                                 warm_start,
                                 &scaled_x,
                                 &scaled_z);
            output_x = scaled_x / effective_x;
            output_z = scaled_z / effective_z;
        }
    }
    else if (fixed_x && input_x == 0.0)
    {
        /* This section is the weighted projection onto 0 <= y <= z. */
        if (input_y <= 0.0)
        {
            output_y = 0.0;
            output_z = fmax(input_z, 0.0);
        }
        else
        {
            double weight_scale = fmax(weight_y, weight_z);
            double wy = weight_y / weight_scale;
            double wz = weight_z / weight_scale;
            double sum = wy + wz;
            output_y = output_z = fmax(0.0, (wy / sum) * input_y + (wz / sum) * input_z);
        }
    }
    else if (fixed_x)
    {
        double scale = 1.0 + fabs(input_x) + fabs(input_y) + fabs(input_z);
        double lo = input_x > 0.0 ? fmax(DBL_MIN, input_x / 700.0) : 0.0;
        double hi = scale;
        double previous = exp_fixed_x_objective(0.5 * hi, input_x, input_y, input_z, weight_y, weight_z);
        double current = exp_fixed_x_objective(hi, input_x, input_y, input_z, weight_y, weight_z);
        for (int expansion = 0; expansion < 80 && current < previous && hi < DBL_MAX / 4.0; ++expansion)
        {
            previous = current;
            hi *= 2.0;
            current = exp_fixed_x_objective(hi, input_x, input_y, input_z, weight_y, weight_z);
        }
        const double ratio = 0.6180339887498948482;
        double a = lo;
        double b = hi;
        double c = b - ratio * (b - a);
        double d = a + ratio * (b - a);
        double fc = exp_fixed_x_objective(c, input_x, input_y, input_z, weight_y, weight_z);
        double fd = exp_fixed_x_objective(d, input_x, input_y, input_z, weight_y, weight_z);
        for (int iteration = 0; iteration < 100; ++iteration)
        {
            if (fc <= fd)
            {
                b = d;
                d = c;
                fd = fc;
                c = b - ratio * (b - a);
                fc = exp_fixed_x_objective(c, input_x, input_y, input_z, weight_y, weight_z);
            }
            else
            {
                a = c;
                c = d;
                fc = fd;
                d = a + ratio * (b - a);
                fd = exp_fixed_x_objective(d, input_x, input_y, input_z, weight_y, weight_z);
            }
        }
        output_y = 0.5 * (a + b);
        output_z = exp_cone_boundary(input_x, output_y);
        if (input_x <= 0.0)
        {
            double closure_z = fmax(input_z, 0.0);
            double closure_objective =
                weight_y * input_y * input_y + weight_z * (closure_z - input_z) * (closure_z - input_z);
            double smooth_objective = exp_fixed_x_objective(output_y, input_x, input_y, input_z, weight_y, weight_z);
            if (closure_objective <= smooth_objective)
            {
                output_y = 0.0;
                output_z = closure_z;
            }
        }
    }
    else if (fixed_z)
    {
        if (input_z == 0.0)
        {
            output_x = fmin(input_x, 0.0);
            output_y = 0.0;
        }
        else
        {
            double scale = 1.0 + fabs(input_x) + fabs(input_y) + input_z;
            double lo = 0.0;
            double hi = scale;
            double previous = exp_fixed_z_objective(0.5 * hi, input_z, input_x, input_y, weight_x, weight_y);
            double current = exp_fixed_z_objective(hi, input_z, input_x, input_y, weight_x, weight_y);
            for (int expansion = 0; expansion < 80 && current < previous && hi < DBL_MAX / 4.0; ++expansion)
            {
                previous = current;
                hi *= 2.0;
                current = exp_fixed_z_objective(hi, input_z, input_x, input_y, weight_x, weight_y);
            }
            const double ratio = 0.6180339887498948482;
            double a = lo;
            double b = hi;
            double c = b - ratio * (b - a);
            double d = a + ratio * (b - a);
            double fc = exp_fixed_z_objective(c, input_z, input_x, input_y, weight_x, weight_y);
            double fd = exp_fixed_z_objective(d, input_z, input_x, input_y, weight_x, weight_y);
            for (int iteration = 0; iteration < 100; ++iteration)
            {
                if (fc <= fd)
                {
                    b = d;
                    d = c;
                    fd = fc;
                    c = b - ratio * (b - a);
                    fc = exp_fixed_z_objective(c, input_z, input_x, input_y, weight_x, weight_y);
                }
                else
                {
                    a = c;
                    c = d;
                    fc = fd;
                    d = a + ratio * (b - a);
                    fd = exp_fixed_z_objective(d, input_z, input_x, input_y, weight_x, weight_y);
                }
            }
            output_y = 0.5 * (a + b);
            output_x = output_y > 0.0 ? output_y * (log(input_z) - log(output_y)) : 0.0;
            double closure_x = fmin(input_x, 0.0);
            double closure_objective =
                weight_x * (closure_x - input_x) * (closure_x - input_x) + weight_y * input_y * input_y;
            double smooth_objective = exp_fixed_z_objective(output_y, input_z, input_x, input_y, weight_x, weight_y);
            if (closure_objective <= smooth_objective)
            {
                output_x = closure_x;
                output_y = 0.0;
            }
        }
    }

    if (!fixed_x)
        point[start + 0] = output_x * rescaling[start + 0];
    if (!fixed_y)
        point[start + 1] = output_y * rescaling[start + 1];
    if (!fixed_z)
        point[start + 2] = output_z * rescaling[start + 2];
}

__global__ void project_exp_cone_kernel(double *__restrict__ primal_solution,
                                        double *__restrict__ reflected_primal,
                                        const double *__restrict__ current_primal,
                                        const double *__restrict__ variable_rescaling,
                                        double *__restrict__ warm_start,
                                        const int *__restrict__ start_idx,
                                        const int *__restrict__ v_dim,
                                        const char *__restrict__ is_fixed,
                                        int num_blocks)
{
    (void)v_dim;
    int blk = blockIdx.x * blockDim.x + threadIdx.x;
    if (blk >= num_blocks)
        return;

    int s_idx = start_idx[blk];
    double r1 = primal_solution[s_idx + 0];
    double r2 = primal_solution[s_idx + 1];
    double r3 = primal_solution[s_idx + 2];

    double d1 = variable_rescaling[s_idx + 0];
    double d2 = variable_rescaling[s_idx + 1];
    double d3 = variable_rescaling[s_idx + 2];

    if (cone_section_has_fixed(is_fixed, s_idx, 3))
    {
        project_exp_cone_section(primal_solution, variable_rescaling, NULL, 0.0, warm_start + blk, s_idx, is_fixed);
    }
    else
    {
        double xo, yo, zo;
        project_exp_cone_point(r1, r2, r3, d1, d2, d3, &xo, &yo, &zo);

        primal_solution[s_idx + 0] = xo;
        primal_solution[s_idx + 1] = yo;
        primal_solution[s_idx + 2] = zo;
    }
    if (reflected_primal)
        for (int slot = 0; slot < 3; ++slot)
        {
            int index = s_idx + slot;
            reflected_primal[index] = 2.0 * primal_solution[index] - current_primal[index];
        }
}

__global__ void compute_cone_dual_residual_exp_kernel(double *__restrict__ dual_residual,
                                                      double *__restrict__ complementarity_residual,
                                                      const double *__restrict__ objective_vector,
                                                      const double *__restrict__ dual_product,
                                                      const double *__restrict__ variable_rescaling,
                                                      const double *__restrict__ primal_solution,
                                                      double *__restrict__ warm_start,
                                                      const int *__restrict__ start_idx,
                                                      const int *__restrict__ v_dim,
                                                      const char *__restrict__ is_fixed,
                                                      int num_blocks)
{
    (void)v_dim;
    int blk = blockIdx.x * blockDim.x + threadIdx.x;
    if (blk >= num_blocks)
        return;

    int s_idx = start_idx[blk];
    double r1 = objective_vector[s_idx + 0] - dual_product[s_idx + 0];
    double r2 = objective_vector[s_idx + 1] - dual_product[s_idx + 1];
    double r3 = objective_vector[s_idx + 2] - dual_product[s_idx + 2];

    if (cone_section_has_fixed(is_fixed, s_idx, 3))
    {
        const double residual[3] = {r1, r2, r3};
        for (int slot = 0; slot < 3; ++slot)
        {
            int index = s_idx + slot;
            dual_residual[index] = is_fixed[index] ? primal_solution[index] : primal_solution[index] - residual[slot];
        }
        project_exp_cone_section(dual_residual, variable_rescaling, NULL, 0.0, warm_start + blk, s_idx, is_fixed);
        for (int slot = 0; slot < 3; ++slot)
        {
            int index = s_idx + slot;
            dual_residual[index] =
                is_fixed[index] ? 0.0 : (primal_solution[index] - dual_residual[index]) * variable_rescaling[index];
        }
        complementarity_residual[blk] = 0.0;
        return;
    }

    double d1 = 1.0 / variable_rescaling[s_idx + 0];
    double d2 = 1.0 / variable_rescaling[s_idx + 1];
    double d3 = 1.0 / variable_rescaling[s_idx + 2];

    /* Moreau: dist(r, K_exp^*) = ||-proj_{K_exp}(-r)|| with inverse-scaled d. */
    double xo, yo, zo;
    project_exp_cone_point(-r1, -r2, -r3, d1, d2, d3, &xo, &yo, &zo);

    dual_residual[s_idx + 0] = -xo * variable_rescaling[s_idx + 0];
    dual_residual[s_idx + 1] = -yo * variable_rescaling[s_idx + 1];
    dual_residual[s_idx + 2] = -zo * variable_rescaling[s_idx + 2];
}

__global__ void project_exp_cone_diag_q_kernel(double *__restrict__ pdhg_primal,
                                               double *__restrict__ reflected_primal,
                                               const double *__restrict__ current_primal,
                                               const double *__restrict__ variable_rescaling,
                                               const double *__restrict__ Q_diag,
                                               const double *primal_step_size,
                                               double *__restrict__ warm_start,
                                               const int *__restrict__ start_idx,
                                               const int *__restrict__ v_dim,
                                               const char *__restrict__ is_fixed,
                                               int num_blocks)
{
    const double tau = *primal_step_size;
    (void)v_dim;
    int blk = blockIdx.x * blockDim.x + threadIdx.x;
    if (blk >= num_blocks)
        return;

    int s_idx = start_idx[blk];

    if (cone_section_has_fixed(is_fixed, s_idx, 3))
    {
        project_exp_cone_section(pdhg_primal, variable_rescaling, Q_diag, tau, warm_start + blk, s_idx, is_fixed);
        if (reflected_primal)
            for (int slot = 0; slot < 3; ++slot)
            {
                int index = s_idx + slot;
                reflected_primal[index] = 2.0 * pdhg_primal[index] - current_primal[index];
            }
        return;
    }

    double r1 = pdhg_primal[s_idx + 0];
    double r2 = pdhg_primal[s_idx + 1];
    double r3 = pdhg_primal[s_idx + 2];

    double d1 = variable_rescaling[s_idx + 0];
    double d2 = variable_rescaling[s_idx + 1];
    double d3 = variable_rescaling[s_idx + 2];

    double w1 = 1.0 + tau * Q_diag[s_idx + 0];
    double w2 = 1.0 + tau * Q_diag[s_idx + 1];
    double w3 = 1.0 + tau * Q_diag[s_idx + 2];

    /* Clamp guards against negative drift in Q_diag invalidating sqrt(w_i). */
    if (!(w1 > 0.0))
        w1 = 1.0;
    if (!(w2 > 0.0))
        w2 = 1.0;
    if (!(w3 > 0.0))
        w3 = 1.0;

    double sw1 = sqrt(w1);
    double sw2 = sqrt(w2);
    double sw3 = sqrt(w3);

    double e1 = sw1 * d1;
    double e2 = sw2 * d2;
    double e3 = sw3 * d3;

    double u1 = sw1 * r1;
    double u2 = sw2 * r2;
    double u3 = sw3 * r3;
    double y1_out, y2_out, y3_out;
    project_exp_cone_point(u1, u2, u3, e1, e2, e3, &y1_out, &y2_out, &y3_out);
    double x1 = y1_out / sw1;
    double x2 = y2_out / sw2;
    double x3 = y3_out / sw3;

    pdhg_primal[s_idx + 0] = x1;
    pdhg_primal[s_idx + 1] = x2;
    pdhg_primal[s_idx + 2] = x3;

    if (reflected_primal)
    {
        reflected_primal[s_idx + 0] = 2.0 * x1 - current_primal[s_idx + 0];
        reflected_primal[s_idx + 1] = 2.0 * x2 - current_primal[s_idx + 1];
        reflected_primal[s_idx + 2] = 2.0 * x3 - current_primal[s_idx + 2];
    }
}

static void launch_exp_thread_proj(
    double *p, double *rp, const double *cp, const double *vr, double *ws,
    const int *si, const int *vd, const double *pa, const char *isf, int n, void *stream)
{
    (void)pa;
    int t = THREADS_PER_BLOCK;
    int b = (n + t - 1) / t;
    project_exp_cone_kernel<<<b, t, 0, (cudaStream_t)stream>>>(p, rp, cp, vr, ws, si, vd, isf, n);
}
static void launch_exp_thread_dual(double *dr,
                                   double *cr,
                                   const double *obj,
                                   const double *dp,
                                   const double *vr,
                                   const double *ps,
                                   double *ws,
                                   const int *si,
                                   const int *vd,
                                   const double *pa,
                                   const char *isf,
                                   int n)
{
    (void)pa;
    int t = THREADS_PER_BLOCK;
    int b = (n + t - 1) / t;
    compute_cone_dual_residual_exp_kernel<<<b, t>>>(dr, cr, obj, dp, vr, ps, ws, si, vd, isf, n);
}
static void launch_exp_thread_proj_diag_q(double *pp,
                                          double *rp,
                                          const double *cp,
                                          const double *vr,
                                          const double *qd,
                                          const double *primal_step_size,
                                          double *ws,
                                          const int *si,
                                          const int *vd,
                                          const double *pa,
                                          const char *isf,
                                          int n,
                                          void *stream)
{
    (void)pa;
    int t = THREADS_PER_BLOCK;
    int b = (n + t - 1) / t;
    project_exp_cone_diag_q_kernel<<<b, t, 0, (cudaStream_t)stream>>>(
        pp, rp, cp, vr, qd, primal_step_size, ws, si, vd, isf, n);
}

extern const cone_kernel_ops_t pdhcg_exp_cone_kernel_ops = {
    {
        launch_exp_thread_proj,
        NULL,
        NULL,
        NULL,
        NULL,
    },
    {
        launch_exp_thread_proj_diag_q,
        NULL,
        NULL,
        NULL,
        NULL,
    },
    {
        launch_exp_thread_dual,
        NULL,
        NULL,
        NULL,
        NULL,
    },
};
