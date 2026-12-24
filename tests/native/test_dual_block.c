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
#include "pdhg_core_op.h"
#include "solver_state.h"

#include <math.h>
#include <stdio.h>
#include <string.h>

enum
{
    VARIABLES = 80,
    RANK = 5,
    ROWS = 7
};

typedef enum
{
    IDENTITY,
    DIAGONAL,
    DENSE,
    SEMIDEFINITE,
    INDEFINITE
} middle_t;

static int failures = 0;

static void check(bool condition, const char *name)
{
    if (!condition)
    {
        fprintf(stderr, "dual block: %s\n", name);
        ++failures;
    }
}

static double uniform(unsigned int *seed)
{
    return 2.0 * rand_r(seed) / RAND_MAX - 1.0;
}

/* min 1/2 x'(D + R'MR)x + c'x with free, bounded and fixed variables, D = 0 on some of them, and every kind of row,
   the last one a multiple of the first. A positive flat scales the columns of R where D = 0. */
static qp_problem_t *make_problem(middle_t middle, double off_diagonal, double flat)
{
    unsigned int seed = 7;
    static double r[RANK * VARIABLES], a[ROWS * VARIABLES], q[VARIABLES * VARIABLES], m[RANK * RANK];
    double c[VARIABLES], lower[VARIABLES], upper[VARIABLES], row_lower[ROWS], row_upper[ROWS];
    memset(q, 0, sizeof(q));
    memset(m, 0, sizeof(m));
    for (int j = 0; j < RANK * VARIABLES; ++j)
        r[j] = uniform(&seed);
    for (int j = 0; j < ROWS * VARIABLES; ++j)
        a[j] = fabs(uniform(&seed)) < 0.5 ? 0.0 : uniform(&seed);
    for (int i = 0; i < VARIABLES; ++i)
    {
        double point = uniform(&seed);
        q[i * VARIABLES + i] = i % 6 == 0 ? 0.0 : 0.02 * (1 + i % 10);
        for (int j = 0; j < RANK && i % 6 == 0 && flat > 0.0; ++j)
            r[j * VARIABLES + i] *= flat;
        c[i] = uniform(&seed);
        lower[i] = i % 3 == 0 || i % 6 == 0 ? point - 1.0 : -INFINITY;
        upper[i] = i % 4 == 0 || i % 6 == 0 ? point + 0.5 : INFINITY;
        if (i == 9)
            lower[i] = upper[i] = point;
    }
    q[1] = q[VARIABLES] = off_diagonal;
    for (int j = 0; j < VARIABLES; ++j)
        a[(ROWS - 1) * VARIABLES + j] = 2.0 * a[j];
    for (int k = 0; k < ROWS; ++k)
    {
        bool equality = k < 2 || k == ROWS - 1;
        row_lower[k] = equality ? (k == 1 ? 0.3 : 0.0) : k == 4 ? -INFINITY : -0.2;
        row_upper[k] = equality ? row_lower[k] : k == 3 ? INFINITY : 0.1;
    }
    for (int i = 0; i < RANK; ++i)
        for (int j = 0; j < RANK; ++j)
        {
            if (middle == DIAGONAL)
                m[i * RANK + j] = i == j ? 0.5 * i : 0.0;
            else if (middle != IDENTITY)
                m[i * RANK + j] = (i == j ? (middle == SEMIDEFINITE ? 0.0 : 1.0) : 0.0) +
                    (middle == INDEFINITE ? -1.0 : 1.0) * (1.0 + i) * (1.0 + j) * 0.1;
        }

    matrix_desc_t Q = {.m = VARIABLES, .n = VARIABLES, .fmt = matrix_dense};
    matrix_desc_t R = {.m = RANK, .n = VARIABLES, .fmt = matrix_dense};
    matrix_desc_t M = {.m = RANK, .n = RANK, .fmt = matrix_dense};
    matrix_desc_t A = {.m = ROWS, .n = VARIABLES, .fmt = matrix_dense};
    Q.data.dense.A = q;
    R.data.dense.A = r;
    M.data.dense.A = m;
    A.data.dense.A = a;
    return create_qp_problem(c,
                             &Q,
                             &R,
                             middle == IDENTITY ? NULL : &M,
                             &A,
                             row_lower,
                             row_upper,
                             lower,
                             upper,
                             NULL,
                             0,
                             NULL,
                             NULL,
                             NULL,
                             0,
                             NULL);
}

static pdhcg_result_t *solve(qp_problem_t *problem, bool exact)
{
    pdhg_parameters_t params;
    set_default_parameters(&params);
    params.verbose = 0;
    params.exact_dual_block = exact;
    params.termination_criteria.eps_optimal_relative = 1e-8;
    params.termination_criteria.eps_feasible_relative = 1e-8;
    params.termination_criteria.time_sec_limit = 20.0;
    return solve_qp_problem(problem, &params);
}

static void check_solution(middle_t middle, double flat, const char *name)
{
    qp_problem_t *problem = make_problem(middle, 0.0, flat);
    pdhcg_result_t *exact = solve(problem, true), *split = solve(problem, false);
    bool solved = exact && split && exact->termination_reason == TERMINATION_REASON_OPTIMAL &&
        split->termination_reason == TERMINATION_REASON_OPTIMAL;
    check(solved, name);
    if (solved)
    {
        check(fabs(exact->primal_objective_value - split->primal_objective_value) <
                  1e-6 * (1.0 + fabs(split->primal_objective_value)),
              name);
        double difference = 0.0;
        for (int i = 0; i < VARIABLES; ++i)
            difference = fmax(difference, fabs(exact->primal_solution[i] - split->primal_solution[i]));
        check(difference < 1e-3 || flat > 0.0, name);
        check(exact->dual_solution[3] >= 0.0 && exact->dual_solution[4] <= 0.0, "signs of one-sided multipliers");
        check(exact->total_count <= 1000, "iteration count of the exact block");
    }
    pdhcg_result_free(exact);
    pdhcg_result_free(split);
    qp_problem_free(problem);
}

static void check_mode(middle_t middle, double off_diagonal, bool enabled, bool expected, const char *name)
{
    pdhg_parameters_t params;
    set_default_parameters(&params);
    params.verbose = 0;
    params.exact_dual_block = enabled;
    qp_problem_t *problem = make_problem(middle, off_diagonal, 0.0);
    qp_problem_t *device_problem = convert_problem_to_device(problem, NULL);
    pdhg_solver_state_t *state = initialize_solver_state(&params, problem, device_problem, NULL);
    free_device_problem(device_problem);
    check((state->inner_solver->mode == INNER_SOLVER_DUAL_BLOCK) == expected, name);
    pdhg_solver_state_free(state);
    qp_problem_free(problem);
}

/* min 1/2 x1^2 - x2 on x >= 0 is unbounded; x1 + x2 = -1 makes it infeasible. */
static void check_certificate(bool infeasible)
{
    static const double r[] = {1.0, 0.0}, a[] = {1.0, 1.0}, c[] = {0.0, -1.0}, lower[] = {0.0, 0.0};
    double row_lower = infeasible ? -1.0 : 0.0, row_upper = infeasible ? -1.0 : INFINITY;
    matrix_desc_t R = {.m = 1, .n = 2, .fmt = matrix_dense}, A = {.m = 1, .n = 2, .fmt = matrix_dense};
    R.data.dense.A = r;
    A.data.dense.A = a;
    qp_problem_t *problem = create_qp_problem(
        c, NULL, &R, NULL, &A, &row_lower, &row_upper, lower, NULL, NULL, 0, NULL, NULL, NULL, 0, NULL);
    pdhcg_result_t *result = solve(problem, true);
    check(result &&
              result->termination_reason ==
                  (infeasible ? TERMINATION_REASON_PRIMAL_INFEASIBLE : TERMINATION_REASON_DUAL_INFEASIBLE),
          infeasible ? "infeasible problem" : "unbounded problem");
    pdhcg_result_free(result);
    qp_problem_free(problem);
}

int main(void)
{
    check_solution(IDENTITY, 0.0, "R'R");
    check_solution(DIAGONAL, 0.0, "diagonal M");
    check_solution(DENSE, 0.0, "dense M");
    check_solution(SEMIDEFINITE, 0.0, "semidefinite M");
    check_solution(IDENTITY, 1e-9, "nearly flat variables");
    check_mode(IDENTITY, 0.0, true, true, "diagonal plus low-rank Q uses the exact block");
    check_mode(IDENTITY, 0.0, false, false, "the parameter disables the exact block");
    check_mode(IDENTITY, 0.01, true, false, "a non-diagonal sparse part keeps the split");
    check_mode(INDEFINITE, 0.0, true, false, "an indefinite M keeps the split");
    check_certificate(true);
    check_certificate(false);
    printf("%s\n", failures == 0 ? "PASS" : "FAIL");
    return failures != 0;
}
