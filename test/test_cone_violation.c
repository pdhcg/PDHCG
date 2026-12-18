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

#include "cone_utils.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>

static int failures;

static void check(int condition, const char *message)
{
    if (!condition)
    {
        fprintf(stderr, "FAIL: %s\n", message);
        ++failures;
    }
}

static void check_near(double actual, double expected, const char *message)
{
    check(fabs(actual - expected) <= 1e-12 * (1.0 + fabs(expected)), message);
}

static double uniform(void)
{
    return 2.0 * rand() / RAND_MAX - 1.0;
}

static void check_known_points(void)
{
    double soc[] = {3, 4, 0, 5}, rsoc[] = {2, 1, 2}, face[] = {0, 1, 2}, exp_point[] = {-1, 1, exp(-2.0)};
    double power[] = {0.5, 1.5, 1};
    check(dual_cone_violation(CONE_STANDARD_SOC, soc, 2, 0) == 0, "SOC boundary point is in K*");
    check(dual_cone_violation(CONE_ROTATED_SOC, rsoc, 1, 0) <= 1e-15, "RSOC boundary point is in K*");
    check(dual_cone_violation(CONE_EXPONENTIAL, face, 1, 0) == 0, "EXP* face a = 0 is in K*");
    check(dual_cone_violation(CONE_EXPONENTIAL, exp_point, 1, 0) == 0, "EXP* boundary point is in K*");
    check(dual_cone_violation(CONE_POWER, power, 1, 0.5) == 0, "POWER* interior point is in K*");

    double soc_out[] = {0, 1, 0}, rsoc_out[] = {1, 0, 0}, power_out[] = {-1, 1, 0};
    check_near(dual_cone_violation(CONE_STANDARD_SOC, soc_out, 1, 0), 1.0, "SOC repair raises z by one");
    check_near(dual_cone_violation(CONE_ROTATED_SOC, rsoc_out, 1, 0), sqrt(0.5), "RSOC repair shifts s, t");
    check_near(dual_cone_violation(CONE_POWER, power_out, 1, 0.5), 1.0, "POWER* repair clips x at zero");

    /* GitHub issue #20: an inexact projection produced this dual ray. */
    double b = 0.17435906544393281, issue[] = {-1, b, 0};
    check_near(dual_cone_violation(CONE_EXPONENTIAL, issue, 1, 0), exp(-b - 1.0), "issue #20 ray is outside EXP*");

    /* The same point measured against K, not K*: the dual flag matters. */
    check_near(cone_violation(CONE_EXPONENTIAL, issue, 1, 0), b * exp(-1.0 / b), "issue #20 ray is nearer EXP");
    double exp_primal[] = {1, 1, exp(1.0)}, exp_primal_face[] = {-1, 0, 2}, exp_out[] = {1, 0, 0};
    double power_primal[] = {1, 4, 2}, power_dual_only[] = {0.5, 0.5, 1};
    check(cone_violation(CONE_EXPONENTIAL, exp_primal, 1, 0) == 0, "EXP boundary point is in K");
    check(cone_violation(CONE_EXPONENTIAL, exp_primal_face, 1, 0) == 0, "EXP face y = 0 is in K");
    check_near(cone_violation(CONE_EXPONENTIAL, exp_out, 1, 0), 1.0, "EXP repair moves x onto the face");
    check(cone_violation(CONE_POWER, power_primal, 1, 0.5) == 0, "POWER boundary point is in K");
    check(dual_cone_violation(CONE_POWER, power_dual_only, 1, 0.5) == 0, "POWER* holds a point K does not");
    check_near(cone_violation(CONE_POWER, power_dual_only, 1, 0.5), 0.5, "POWER repair clips |z|");

    double nan_point[] = {NAN, 0, 1};
    check(isinf(dual_cone_violation(CONE_EXPONENTIAL, nan_point, 1, 0)), "non-finite input is a violation");
    check(isnan(dual_cone_violation(CONE_PSD, soc, 2, 0)) && isnan(cone_violation(CONE_PSD, soc, 2, 0)),
          "PSD has no closed-form check");
}

/* Random members of K and K* have zero violation; both measures are positively
   homogeneous, and agree on the self-dual second-order cones. */
static void check_random_points(void)
{
    srand(20);
    for (int trial = 0; trial < 1000; ++trial)
    {
        double v[4] = {uniform(), uniform(), uniform(), uniform()}, slack = fabs(uniform());
        double soc[] = {v[0], v[1], v[2], hypot(hypot(v[0], v[1]), v[2]) + slack};
        double s = fabs(v[2]) + 1e-3, rsoc[] = {v[0], v[1], s, (v[0] * v[0] + v[1] * v[1]) / (2.0 * s) + slack};
        double a = -fabs(v[0]) - 0.1, exp_point[] = {a, v[1], -a * exp(v[1] / a - 1.0) + slack};
        double alpha = 0.1 + 0.8 * fabs(v[3]), x = fabs(v[0]) + 1e-3, y = fabs(v[1]) + 1e-3;
        double bound = pow(x / alpha, alpha) * pow(y / (1.0 - alpha), 1.0 - alpha);
        double power[] = {x, y, copysign(bound * (1.0 - slack / 2.0), v[2])};
        check(dual_cone_violation(CONE_STANDARD_SOC, soc, 2, 0) == 0, "random SOC member");
        check(dual_cone_violation(CONE_ROTATED_SOC, rsoc, 2, 0) <= 1e-15, "random RSOC member");
        check(dual_cone_violation(CONE_EXPONENTIAL, exp_point, 1, 0) == 0, "random EXP* member");
        check(dual_cone_violation(CONE_POWER, power, 1, alpha) <= 1e-15, "random POWER* member");

        double ey = fabs(v[1]) + 0.1, exp_primal[] = {v[0], ey, ey * exp(v[0] / ey) + slack};
        double primal_bound = pow(x, alpha) * pow(y, 1.0 - alpha);
        double power_primal[] = {x, y, copysign(primal_bound * (1.0 - slack / 2.0), v[2])};
        check(cone_violation(CONE_EXPONENTIAL, exp_primal, 1, 0) == 0, "random EXP member");
        check(cone_violation(CONE_POWER, power_primal, 1, alpha) <= 1e-15, "random POWER member");

        double point[] = {uniform(), uniform(), uniform(), uniform()}, scaled[4], lambda = 1e3 * fabs(v[3]) + 1e-3;
        for (int i = 0; i < 4; ++i)
            scaled[i] = lambda * point[i];
        const cone_type_t types[] = {CONE_STANDARD_SOC, CONE_ROTATED_SOC, CONE_EXPONENTIAL, CONE_POWER};
        for (int t = 0; t < 4; ++t)
        {
            int v_dim = t < 2 ? 2 : 1;
            check_near(dual_cone_violation(types[t], scaled, v_dim, alpha),
                       lambda * dual_cone_violation(types[t], point, v_dim, alpha),
                       "dual violation is positively homogeneous");
            check_near(cone_violation(types[t], scaled, v_dim, alpha),
                       lambda * cone_violation(types[t], point, v_dim, alpha),
                       "violation is positively homogeneous");
            if (t < 2)
                check(cone_violation(types[t], point, v_dim, 0) == dual_cone_violation(types[t], point, v_dim, 0),
                      "second-order cones are self-dual");
        }
    }
}

int main(void)
{
    check_known_points();
    check_random_points();
    printf("cone violation: %s\n", failures ? "FAIL" : "PASS");
    return failures ? EXIT_FAILURE : EXIT_SUCCESS;
}
