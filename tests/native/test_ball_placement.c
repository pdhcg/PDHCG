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

#include "ball_placement.h"
#include "pdhcg.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int failures;

static void check(int condition, const char *message)
{
    if (!condition)
    {
        fprintf(stderr, "FAIL: %s\n", message);
        ++failures;
    }
}

static void
check_values(const double *actual, const double *expected, int length, double tolerance, const char *message)
{
    for (int i = 0; i < length; ++i)
        if (!(fabs(actual[i] - expected[i]) <= tolerance))
        {
            fprintf(stderr, "FAIL: %s: entry %d is %g instead of %g\n", message, i, actual[i], expected[i]);
            ++failures;
        }
}

/* Variables 0 to 8: x0 has bounds, x3 to x5 form a cone, (x1, x2) and (x7, x6) lie in balls. The third cone has two
   coefficients, the fourth holds x1 again and the last one x0; these three stay on the rows. */
static void check_layout(void)
{
    enum
    {
        N = 9,
        LINEAR = 2,
        AFFINE = 20
    };
    const double c[N] = {0, 1, 2, 3, 4, 5, 6, 7, 8};
    const double lower[N] = {0, -INFINITY, -INFINITY, -INFINITY, -INFINITY, -INFINITY, -INFINITY, -INFINITY, -INFINITY};
    const double A_values[LINEAR * N] = {1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 2, 0, 0, 0, 0, 0, 3, 0};
    const double row_lower[LINEAR] = {-1, -2}, row_upper[LINEAR] = {1, 2};
    double Q_values[N * N] = {0}, F_values[AFFINE * N] = {0}, g[AFFINE] = {0};
    for (int j = 0; j < N; ++j)
        Q_values[j * N + j] = j + 1;
    Q_values[1 * N + 7] = Q_values[7 * N + 1] = 0.5;

    F_values[0 * N + 1] = 2; /* (2 x1, -2 x2, 4, 2) in RSOC */
    F_values[1 * N + 2] = -2;
    g[2] = 4;
    g[3] = 2;
    F_values[4 * N + 6] = 1; /* (x6, 2 x8, 3) in SOC */
    F_values[5 * N + 8] = 2;
    g[6] = 3;
    F_values[7 * N + 7] = 1; /* (x7, 3, x6, 5) in SOC */
    g[8] = 3;
    F_values[9 * N + 6] = 1;
    g[10] = 5;
    F_values[11 * N + 1] = 1; /* (x1, 1, 1) in RSOC */
    g[12] = g[13] = 1;
    F_values[14 * N + 0] = 1; /* (x0, 0, 1) in SOC */
    g[16] = 1;
    F_values[17 * N + 8] = 1; /* (x8, 1, 9) in the exponential cone */
    g[18] = 1;
    g[19] = 9;

    const cone_spec_t affine[] = {{.type = CONE_ROTATED_SOC, .start_idx = 0, .v_dim = 2},
                                  {.type = CONE_STANDARD_SOC, .start_idx = 4, .v_dim = 1},
                                  {.type = CONE_STANDARD_SOC, .start_idx = 7, .v_dim = 2},
                                  {.type = CONE_ROTATED_SOC, .start_idx = 11, .v_dim = 1},
                                  {.type = CONE_STANDARD_SOC, .start_idx = 14, .v_dim = 1},
                                  {.type = CONE_EXPONENTIAL, .start_idx = 17, .v_dim = 1}};
    const cone_spec_t variable = {.type = CONE_STANDARD_SOC, .start_idx = 3, .v_dim = 1};
    matrix_desc_t Q = {.m = N, .n = N, .fmt = matrix_dense, .data.dense.A = Q_values};
    matrix_desc_t A = {.m = LINEAR, .n = N, .fmt = matrix_dense, .data.dense.A = A_values};
    matrix_desc_t F = {.m = AFFINE, .n = N, .fmt = matrix_dense, .data.dense.A = F_values};
    qp_problem_t *problem = create_qp_problem(
        c, &Q, NULL, NULL, &A, row_lower, row_upper, lower, NULL, NULL, 1, &variable, &F, g, 6, affine);
    check(problem != NULL, "create the problem");
    if (!problem)
        return;
    double x[N], y[LINEAR + AFFINE];
    for (int j = 0; j < N; ++j)
        x[j] = 0.1 * j;
    for (int row = 0; row < LINEAR + AFFINE; ++row)
        y[row] = 100 + row;
    set_start_values(problem, x, y);

    ball_placement_t *placement = place_balls_on_variables(problem);
    check(placement != NULL, "two balls are placed");
    if (placement)
    {
        const qp_problem_t *placed = placement->problem;
        /* x0 x3 x4 x5 x8, x1 x2 with their constants, x7 3 x6 5 */
        const double objective[] = {0, 3, 4, 5, 8, 1, 2, 0, 0, 7, 0, 6, 0};
        const double start[] = {0, 0.3, 0.4, 0.5, 0.8, 0.1, 0.2, 2, 1, 0.7, 3, 0.6, 5};
        const char fixed[] = {0, 0, 0, 0, 0, 0, 0, 1, 1, 0, 1, 0, 1};
        check(placed->num_variables == 13 && placed->num_constraints == LINEAR + AFFINE - 8, "dimensions");
        check_values(placed->objective_vector, objective, 13, 0, "objective");
        check_values(placed->primal_start, start, 13, 1e-15, "primal start with the constants");
        check(memcmp(placed->cones.is_fixed, fixed, 13) == 0, "the constants are fixed");
        check(placed->cones.num_cones == 3 && placed->cones.start_idx[0] == 1 && placed->cones.start_idx[1] == 5 &&
                  placed->cones.start_idx[2] == 9 && placed->cones.type[1] == CONE_ROTATED_SOC &&
                  placed->cones.v_dim[2] == 2,
              "cones of the variables");
        const int starts[] = {2, 5, 8, 11};
        check(placed->affine_cones.num_cones == 4, "cones that stay on the rows");
        for (int cone = 0; cone < 4 && placed->affine_cones.num_cones == 4; ++cone)
            check(placed->affine_cones.start_idx[cone] == starts[cone], "their rows");
        check(placed->affine_cones.type[3] == CONE_EXPONENTIAL, "their types");
        const double dual[] = {100, 101, 106, 107, 108, 113, 114, 115, 116, 117, 118, 119, 120, 121};
        check_values(placed->dual_start, dual, 14, 0, "dual start");
        const CsrComponent *matrix = placed->constraint_matrix;
        check(matrix->row_ptr[2] == 11 && matrix->col_ind[9] == 5 && matrix->val[9] == 2 && matrix->col_ind[10] == 9 &&
                  matrix->val[10] == 3,
              "the second row in the new columns");
        const CsrComponent *H = placed->objective_sparse_matrix;
        check(H->row_ptr[13] == N + 2 && H->row_ptr[6] - H->row_ptr[5] == 2 && H->col_ind[H->row_ptr[5] + 1] == 9 &&
                  H->val[H->row_ptr[5]] == 2 && H->val[H->row_ptr[5] + 1] == 0.5,
              "the quadratic term in the new columns");

        /* Back: x at the boundary of both balls, |(2 x1, 2 x2)| = 4 and |(x7, 3, x6)| = 5. */
        pdhcg_result_t result = {.num_variables = 13, .num_constraints = 14};
        const double solution[] = {0, 3, 4, 5, 8, 1.2, 1.6, 2, 1, 2.4, 3, 3.2, 5};
        const double cost[] = {-1, -3, -4, -5, 0, -1.2, -1.6, 0, 0, -4.8, 0, -6.4, 0};
        result.primal_solution = memcpy(malloc(sizeof(solution)), solution, sizeof(solution));
        result.reduced_cost = memcpy(malloc(sizeof(cost)), cost, sizeof(cost));
        result.dual_solution = memcpy(malloc(sizeof(dual)), dual, sizeof(dual));
        restore_placed_balls(&result, problem, placement);
        const double x_back[] = {0, 1.2, 1.6, 3, 4, 5, 3.2, 2.4, 8}, cost_back[] = {-1, 0, 0, -3, -4, -5, 0, 0, 0};
        check(result.num_variables == N && result.num_constraints == LINEAR + AFFINE, "original dimensions");
        check_values(result.primal_solution, x_back, N, 1e-15, "primal solution");
        check_values(result.reduced_cost, cost_back, N, 1e-15, "reduced costs of free variables are 0");
        const double y_back[] = {100,  101, -0.6, 0.8, 0.5, 1,   106, 107, 108, -4.8, -6,
                                 -6.4, 10,  113,  114, 115, 116, 117, 118, 119, 120,  121};
        check_values(result.dual_solution, y_back, LINEAR + AFFINE, 1e-14, "dual solution");
        free(result.primal_solution);
        free(result.reduced_cost);
        free(result.dual_solution);
    }
    ball_placement_free(placement);
    qp_problem_free(problem);
}

/* min -x0 - x1 with x in a disk around 0, as an affine cone */
static void check_solve(cone_type_t type, const double *F_values, const double *g, int v_dim, double radius)
{
    const double c[] = {-1, -1};
    const cone_spec_t cone = {.type = type, .start_idx = 0, .v_dim = v_dim};
    matrix_desc_t F = {.m = v_dim + 2, .n = 2, .fmt = matrix_dense, .data.dense.A = F_values};
    qp_problem_t *problem =
        create_qp_problem(c, NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL, 0, NULL, &F, g, 1, &cone);
    pdhg_parameters_t params;
    set_default_parameters(&params);
    params.verbose = 0;
    params.termination_criteria.eps_optimal_relative = 1e-9;
    params.termination_criteria.eps_feasible_relative = 1e-9;
    params.termination_criteria.iteration_limit = 10000;
    pdhcg_result_t *result = solve_qp_problem(problem, &params);
    check(result && result->termination_reason == TERMINATION_REASON_OPTIMAL, "the disk is solved");
    if (result && result->termination_reason == TERMINATION_REASON_OPTIMAL)
    {
        const double expected[] = {radius * sqrt(0.5), radius * sqrt(0.5)};
        check_values(result->primal_solution, expected, 2, 1e-7 * (1 + radius), "point of the disk");
        const double *y = result->dual_solution;
        double product = 0;
        for (int row = 0; row < v_dim + 2; ++row)
            product += y[row] * (g[row] + F_values[2 * row] * expected[0] + F_values[2 * row + 1] * expected[1]);
        check(fabs(product) <= 1e-6 * (1 + radius), "complementarity");
        for (int j = 0; j < 2; ++j)
        {
            double gradient = c[j];
            for (int row = 0; row < v_dim + 2; ++row)
                gradient -= F_values[2 * row + j] * y[row];
            check(fabs(gradient) <= 1e-6 && result->reduced_cost[j] == 0, "stationarity");
        }
        double norm2 = 0;
        for (int row = 0; row < v_dim; ++row)
            norm2 += y[row] * y[row];
        const double s = y[v_dim], t = y[v_dim + 1];
        const double slack = type == CONE_ROTATED_SOC ? 2 * s * t - norm2 : t * t - norm2 - s * s;
        check(t > 0 && fabs(slack) <= 1e-6 * t * t, "the multiplier lies in the dual cone");
    }
    pdhcg_result_free(result);
    qp_problem_free(problem);
}

int main(void)
{
    check_layout();
    const double plain[] = {1, 0, 0, 1, 0, 0}, unit[] = {0, 0, 1}, wide[] = {0, 0, 1e6};
    check_solve(CONE_STANDARD_SOC, plain, unit, 1, 1);
    check_solve(CONE_STANDARD_SOC, plain, wide, 1, 1e6);
    const double rotated[] = {3, 0, 0, -3, 0, 0, 0, 0}, uneven[] = {0, 0, 100, 0.5};
    check_solve(CONE_ROTATED_SOC, rotated, uneven, 2, 10.0 / 3);
    const double constant[] = {0, 1, 0, 0, 1, 0, 0, 0}, shifted[] = {0, 3, 0, 5};
    check_solve(CONE_STANDARD_SOC, constant, shifted, 2, 4);
    printf("balls on the variables: %s\n", failures ? "FAIL" : "PASS");
    return failures ? EXIT_FAILURE : EXIT_SUCCESS;
}
