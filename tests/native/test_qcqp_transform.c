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

#include "pdhcg.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int failures;

static void check(int condition, const char *name, const char *message)
{
    if (!condition)
    {
        fprintf(stderr, "FAIL: %s: %s\n", name, message);
        ++failures;
    }
}

static void *copy(const void *source, size_t bytes)
{
    return memcpy(malloc(bytes), source, bytes);
}

/* Row 0 gets the entries (rows[k], cols[k], values[k]), k < 2. */
static void add_quadratic_row(qp_problem_t *problem, const int *rows, const int *cols, const double *values)
{
    const int offsets[] = {0, 2};
    problem->num_quadratic_constraints = 1;
    problem->quadratic_constraint_row_indices = calloc(1, sizeof(int));
    problem->quadratic_constraint_offsets = copy(offsets, sizeof(offsets));
    problem->quadratic_constraint_rows = copy(rows, 2 * sizeof(int));
    problem->quadratic_constraint_cols = copy(cols, 2 * sizeof(int));
    problem->quadratic_constraint_values = copy(values, 2 * sizeof(double));
}

/* min -x0 - x1 subject to sign * (a x0 + x0^2 + q x1^2) <= sign, x0 - x1 <= 5 and, with a cone, |x1| <= 1/4 */
static void check_solution(cone_type_t type, int sign, double a, double q, int with_cone)
{
    char name[96];
    snprintf(name, sizeof(name), "type %d, sign %d, linear part %g, q %g, cone %d", (int)type, sign, a, q, with_cone);
    const double c[] = {-1, -1}, A_values[] = {sign * a, 0, 1, -1}, F_values[] = {0, 1, 0, 0, 0, 0};
    const double lower[] = {sign > 0 ? -INFINITY : -1, -INFINITY}, upper[] = {sign > 0 ? 1 : INFINITY, 5};
    const double offset[] = {0, 0, 0.25}, squares[] = {sign, q * sign};
    const int diagonal[] = {0, 1};
    matrix_desc_t A = {.m = 2, .n = 2, .fmt = matrix_dense, .data.dense.A = A_values};
    matrix_desc_t F = {.m = 3, .n = 2, .fmt = matrix_dense, .data.dense.A = F_values};
    cone_spec_t cone = {.type = CONE_STANDARD_SOC, .start_idx = 0, .v_dim = 1};
    qp_problem_t *problem = create_qp_problem(c,
                                              NULL,
                                              NULL,
                                              NULL,
                                              &A,
                                              lower,
                                              upper,
                                              NULL,
                                              NULL,
                                              NULL,
                                              0,
                                              NULL,
                                              with_cone ? &F : NULL,
                                              with_cone ? offset : NULL,
                                              with_cone,
                                              with_cone ? &cone : NULL);
    add_quadratic_row(problem, diagonal, diagonal, squares);

    pdhg_parameters_t params;
    set_default_parameters(&params);
    params.verbose = 0;
    params.default_cone_type = type;
    params.termination_criteria.eps_optimal_relative = 1e-9;
    params.termination_criteria.eps_feasible_relative = 1e-9;
    params.termination_criteria.iteration_limit = 100000;
    pdhcg_result_t *result = solve_qp_problem(problem, &params);
    check(result && result->termination_reason == TERMINATION_REASON_OPTIMAL, name, "solved");
    if (result && result->termination_reason == TERMINATION_REASON_OPTIMAL)
    {
        check(
            result->num_variables == 2 && result->num_constraints == (with_cone ? 5 : 2), name, "original dimensions");
        const double *x = result->primal_solution, *y = result->dual_solution;
        check(fabs(a * x[0] + x[0] * x[0] + q * x[1] * x[1] - 1) < 1e-7, name, "the quadratic row is active");
        check(!with_cone || fabs(x[1] - 0.25) < 1e-7, name, "the affine cone is active");
        check(sign * y[0] < -0.1 && fabs(y[1]) < 1e-7, name, "signs of the multipliers");
        const double gradient[] = {-1 - sign * y[0] * (a + 2 * x[0]) - y[1],
                                   -1 - sign * y[0] * 2 * q * x[1] + y[1] - (with_cone ? y[2] : 0)};
        check(fabs(gradient[0]) < 1e-6 && fabs(gradient[1]) < 1e-6, name, "stationarity in the original problem");

        set_start_values(problem, x, y);
        params.termination_criteria.eps_optimal_relative = 1e-7;
        params.termination_criteria.eps_feasible_relative = 1e-7;
        params.termination_criteria.iteration_limit = 0;
        pdhcg_result_t *again = solve_qp_problem(problem, &params);
        check(again && again->termination_reason == TERMINATION_REASON_OPTIMAL,
              name,
              "the solution is a complete warm start");
        pdhcg_result_free(again);
    }
    pdhcg_result_free(result);
    qp_problem_free(problem);
}

/* min -x0 - x1 subject to size * (x0^2 + x1^2) <= size * side, for sizes that are far apart */
static void check_disk(double size, double side)
{
    char name[64];
    snprintf(name, sizeof(name), "size %g, side %g", size, side);
    const double c[] = {-1, -1}, A_values[] = {0, 0}, squares[] = {size, size}, lower = -INFINITY, upper = size * side;
    const int diagonal[] = {0, 1};
    matrix_desc_t A = {.m = 1, .n = 2, .fmt = matrix_dense, .data.dense.A = A_values};
    qp_problem_t *problem =
        create_qp_problem(c, NULL, NULL, NULL, &A, &lower, &upper, NULL, NULL, NULL, 0, NULL, NULL, NULL, 0, NULL);
    add_quadratic_row(problem, diagonal, diagonal, squares);
    pdhg_parameters_t params;
    set_default_parameters(&params);
    params.verbose = 0;
    params.termination_criteria.eps_optimal_relative = 1e-8;
    params.termination_criteria.eps_feasible_relative = 1e-8;
    params.termination_criteria.iteration_limit = 5000;
    pdhcg_result_t *result = solve_qp_problem(problem, &params);
    const double expected = sqrt(side / 2);
    check(result && result->termination_reason == TERMINATION_REASON_OPTIMAL &&
              fabs(result->primal_solution[0] - expected) <= 1e-6 * (1 + expected) &&
              fabs(result->primal_solution[1] - expected) <= 1e-6 * (1 + expected),
          name,
          "solved");
    pdhcg_result_free(result);
    qp_problem_free(problem);
}

static void check_rejected(const char *name, double lower, double upper, int second_column, double second_value)
{
    const double c[] = {-1, -1}, A_values[] = {0, 0}, values[] = {1, second_value};
    const int rows[] = {0, 1}, cols[] = {0, second_column};
    matrix_desc_t A = {.m = 1, .n = 2, .fmt = matrix_dense, .data.dense.A = A_values};
    qp_problem_t *problem =
        create_qp_problem(c, NULL, NULL, NULL, &A, &lower, &upper, NULL, NULL, NULL, 0, NULL, NULL, NULL, 0, NULL);
    add_quadratic_row(problem, rows, cols, values);
    qp_problem_t *transformed = qcqp_to_socp_qp(problem, CONE_ROTATED_SOC);
    check(transformed == NULL, name, "rejected");
    qp_problem_free(transformed);
    qp_problem_free(problem);
}

int main(void)
{
    const cone_type_t types[] = {CONE_ROTATED_SOC, CONE_STANDARD_SOC};
    for (int type = 0; type < 2; ++type)
        for (int sign = -1; sign < 2; sign += 2)
            for (int variant = 0; variant < 8; ++variant)
                check_solution(types[type], sign, variant & 1, 1 + (variant >> 1 & 1), variant >> 2);
    check_disk(1, 0);
    check_disk(1, 1e6);
    check_disk(1e6, 1e-6);
    check_disk(1e-8, 1);
    check_rejected("mixed signs", -INFINITY, 1, 1, -1);
    check_rejected("not diagonal", -INFINITY, 1, 0, 1);
    check_rejected("two sides", -1, 1, 1, 1);
    check_rejected("nonconvex side", -1, INFINITY, 1, 1);
    printf("quadratic rows as affine cones: %s\n", failures ? "FAIL" : "PASS");
    return failures ? EXIT_FAILURE : EXIT_SUCCESS;
}
