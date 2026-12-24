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
#include "preprocess.h"
#include "solver_state.h"

#include <math.h>
#include <stdio.h>

static int failures = 0;

static void check_close(const char *name, double actual, double expected)
{
    if (!isfinite(actual) || fabs(actual - expected) > 1e-5 * fmax(1.0, fabs(expected)))
    {
        fprintf(stderr, "%s: got %.9g, expected %.9g\n", name, actual, expected);
        ++failures;
    }
}

static qp_problem_t *make_problem(const matrix_desc_t *Q, const matrix_desc_t *R, const matrix_desc_t *D)
{
    static const int a_row[] = {0, 0};
    static const double zero[] = {0.0, 0.0};
    static const double con_lb[] = {-INFINITY};
    static const double con_ub[] = {INFINITY};
    matrix_desc_t A = {.m = 1, .n = 2, .fmt = matrix_csr};
    A.data.csr.row_ptr = a_row;
    return create_qp_problem(zero, Q, R, D, &A, con_lb, con_ub, NULL, NULL, NULL, 0, NULL, NULL, NULL, 0, NULL);
}

static void check_information(const char *name, qp_problem_t *problem, double expected_norm, double expected_minimum)
{
    pdhg_parameters_t params;
    set_default_parameters(&params);
    params.verbose = 0;
    params.l_inf_ruiz_iterations = 0;
    params.curtis_reid_iterations = 0;
    params.has_pock_chambolle_alpha = false;
    params.bound_objective_rescaling = false;
    params.sv_tol = 1e-8;

    qp_problem_t *device_state = convert_problem_to_device(problem, NULL);
    pdhg_solver_state_t *state = initialize_solver_state(&params, problem, device_state, NULL);
    free_device_problem(device_state);

    char norm_name[96];
    char minimum_name[96];
    snprintf(norm_name, sizeof(norm_name), "%s norm", name);
    snprintf(minimum_name, sizeof(minimum_name), "%s minimum eigenvalue", name);
    check_close(norm_name, state->quadratic_objective_term->norm, expected_norm);
    check_close(minimum_name, state->quadratic_objective_term->nonconvexity, expected_minimum);

    pdhg_solver_state_free(state);
    qp_problem_free(problem);
}

static void check_relative(const char *name, double actual, double expected, double tolerance)
{
    if (!isfinite(actual) || fabs(actual - expected) > tolerance * fabs(expected))
    {
        fprintf(stderr, "%s: got %.9g, expected %.9g\n", name, actual, expected);
        ++failures;
    }
}

/* scale * (I + 9/n * ones): eigenvalue 10 * scale along ones, scale elsewhere. */
static void fill_spiked(double *matrix, int n, double scale)
{
    for (int i = 0; i < n; ++i)
        for (int j = 0; j < n; ++j)
            matrix[i * n + j] = scale * ((i == j ? 1.0 : 0.0) + 9.0 / n);
}

/* Power iterations must stop on a relative residual: with an absolute floor, a scaled matrix of norm
   far below one passes the test at the first iterate and its norm is underestimated. */
static void check_small_norm_estimates(void)
{
    enum
    {
        n = 8
    };
    const double q_scale = 1e-4;
    const double a_scale = 1e-3;
    double q_values[n * n];
    double a_values[n * n];
    double zero[n] = {0};
    double con_lb[n];
    double con_ub[n];
    fill_spiked(q_values, n, q_scale);
    fill_spiked(a_values, n, a_scale);
    for (int i = 0; i < n; ++i)
    {
        con_lb[i] = -1.0;
        con_ub[i] = 1.0;
    }
    matrix_desc_t Q = {.m = n, .n = n, .fmt = matrix_dense};
    Q.data.dense.A = q_values;
    matrix_desc_t A = {.m = n, .n = n, .fmt = matrix_dense};
    A.data.dense.A = a_values;
    qp_problem_t *problem =
        create_qp_problem(zero, &Q, NULL, NULL, &A, con_lb, con_ub, NULL, NULL, NULL, 0, NULL, NULL, NULL, 0, NULL);

    pdhg_parameters_t params;
    set_default_parameters(&params);
    params.verbose = 0;
    params.l_inf_ruiz_iterations = 0;
    params.curtis_reid_iterations = 0;
    params.has_pock_chambolle_alpha = false;
    params.bound_objective_rescaling = false;

    qp_problem_t *device_state = convert_problem_to_device(problem, NULL);
    pdhg_solver_state_t *state = initialize_solver_state(&params, problem, device_state, NULL);
    free_device_problem(device_state);
    initialize_step_size_and_primal_weight(state, &params);

    check_relative("small-norm Q norm", state->quadratic_objective_term->norm, 10.0 * q_scale, 1e-3);
    check_relative("small-norm Q minimum eigenvalue", state->quadratic_objective_term->nonconvexity, q_scale, 1e-3);
    if (state->inner_solver->mode != INNER_SOLVER_SPLIT)
    {
        fprintf(stderr, "default non-diagonal Q update is not the split\n");
        ++failures;
    }
    else
        check_relative("small-norm A singular value", state->inner_solver->split->constraint_norm, 10.0 * a_scale, 1e-3);

    pdhg_solver_state_free(state);
    qp_problem_free(problem);
}

/* ||A||^2 = 2 on (x1, x2) and ||Q|| = 25 on (x3, x4), so the joint norm is max(25 delta, 2 / delta), smallest at
   delta = sqrt(2) / 5. The top eigenvector jumps between the blocks during the search. */
static void check_split_step_on_orthogonal_blocks(void)
{
    static const int q_row[] = {0, 0, 0, 2, 4};
    static const int q_col[] = {2, 3, 2, 3};
    static const double q_val[] = {13.0, 12.0, 12.0, 13.0};
    static const int a_row[] = {0, 2};
    static const int a_col[] = {0, 1};
    static const double a_val[] = {1.0, 1.0};
    static const double objective[] = {1.0, 1.0, -1.0, -1.0};
    static const double rhs[] = {1.0};
    static const double lower[] = {0.0, 0.0, 0.0, 0.0};
    matrix_desc_t Q = {.m = 4, .n = 4, .fmt = matrix_csr};
    Q.data.csr.nnz = 4;
    Q.data.csr.row_ptr = q_row;
    Q.data.csr.col_ind = q_col;
    Q.data.csr.vals = q_val;
    matrix_desc_t A = {.m = 1, .n = 4, .fmt = matrix_csr};
    A.data.csr.nnz = 2;
    A.data.csr.row_ptr = a_row;
    A.data.csr.col_ind = a_col;
    A.data.csr.vals = a_val;
    qp_problem_t *problem = create_qp_problem(
        objective, &Q, NULL, NULL, &A, rhs, rhs, lower, NULL, NULL, 0, NULL, NULL, NULL, 0, NULL);

    pdhg_parameters_t params;
    set_default_parameters(&params);
    params.verbose = 0;
    params.l_inf_ruiz_iterations = 0;
    params.curtis_reid_iterations = 0;
    params.has_pock_chambolle_alpha = false;
    params.bound_objective_rescaling = false;
    params.sv_tol = 1e-6;
    qp_problem_t *device_state = convert_problem_to_device(problem, NULL);
    pdhg_solver_state_t *state = initialize_solver_state(&params, problem, device_state, NULL);
    free_device_problem(device_state);
    initialize_step_size_and_primal_weight(state, &params);

    double delta = state->inner_solver->split->delta;
    double joint = fmax(25.0 * delta, 2.0 / delta);
    check_relative("split delta on orthogonal blocks", delta, sqrt(2.0) / 5.0, 0.05);
    check_relative("split step on orthogonal blocks", state->step_size * sqrt(joint), 0.99, 0.01);
    pdhg_solver_state_free(state);
    qp_problem_free(problem);
}

int main(void)
{
    static const int q_full_row[] = {0, 2, 4};
    static const int q_full_col[] = {0, 1, 0, 1};
    static const double q_full_val[] = {2.0, 1.0, 1.0, 2.0};
    matrix_desc_t Q_full = {.m = 2, .n = 2, .fmt = matrix_csr};
    Q_full.data.csr.nnz = 4;
    Q_full.data.csr.row_ptr = q_full_row;
    Q_full.data.csr.col_ind = q_full_col;
    Q_full.data.csr.vals = q_full_val;
    check_information("sparse", make_problem(&Q_full, NULL, NULL), 3.0, 1.0);

    static const int r_row[] = {0, 2};
    static const int r_col[] = {0, 1};
    static const double r_val[] = {1.0, 1.0};
    static const int d_row[] = {0, 1};
    static const int d_col[] = {0};
    static const double d_negative_val[] = {-1.0};
    matrix_desc_t R = {.m = 1, .n = 2, .fmt = matrix_csr};
    R.data.csr.nnz = 2;
    R.data.csr.row_ptr = r_row;
    R.data.csr.col_ind = r_col;
    R.data.csr.vals = r_val;
    matrix_desc_t D_negative = {.m = 1, .n = 1, .fmt = matrix_csr};
    D_negative.data.csr.nnz = 1;
    D_negative.data.csr.row_ptr = d_row;
    D_negative.data.csr.col_ind = d_col;
    D_negative.data.csr.vals = d_negative_val;
    check_information("low-rank", make_problem(NULL, &R, &D_negative), 2.0, -2.0);

    static const int q_diag_row[] = {0, 1, 2};
    static const int q_diag_col[] = {0, 1};
    static const double q_diag_val[] = {3.0, 1.0};
    static const double d_twice_negative_val[] = {-2.0};
    matrix_desc_t Q_diag = {.m = 2, .n = 2, .fmt = matrix_csr};
    Q_diag.data.csr.nnz = 2;
    Q_diag.data.csr.row_ptr = q_diag_row;
    Q_diag.data.csr.col_ind = q_diag_col;
    Q_diag.data.csr.vals = q_diag_val;
    matrix_desc_t D_twice_negative = D_negative;
    D_twice_negative.data.csr.vals = d_twice_negative_val;
    check_information("sparse plus low-rank", make_problem(&Q_diag, &R, &D_twice_negative), sqrt(5.0), -sqrt(5.0));

    check_small_norm_estimates();
    check_split_step_on_orthogonal_blocks();

    printf("%s\n", failures == 0 ? "PASS" : "FAIL");
    return failures == 0 ? 0 : 1;
}
