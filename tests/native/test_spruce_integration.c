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
#include "presolve_wrapper.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define CHECK(condition)                                                                                               \
    do                                                                                                                 \
    {                                                                                                                  \
        if (!(condition))                                                                                              \
        {                                                                                                              \
            fprintf(stderr, "CHECK failed at %s:%d: %s\n", __FILE__, __LINE__, #condition);                            \
            return 1;                                                                                                  \
        }                                                                                                              \
    } while (0)

static CsrComponent *create_csr(int rows, int nnz)
{
    CsrComponent *matrix = (CsrComponent *)calloc(1, sizeof(CsrComponent));
    if (!matrix)
        return NULL;
    matrix->row_ptr = (int *)calloc((size_t)rows + 1, sizeof(int));
    matrix->col_ind = nnz > 0 ? (int *)calloc((size_t)nnz, sizeof(int)) : NULL;
    matrix->val = nnz > 0 ? (double *)calloc((size_t)nnz, sizeof(double)) : NULL;
    if (!matrix->row_ptr || (nnz > 0 && (!matrix->col_ind || !matrix->val)))
    {
        free(matrix->row_ptr);
        free(matrix->col_ind);
        free(matrix->val);
        free(matrix);
        return NULL;
    }
    return matrix;
}

static void free_csr(CsrComponent *matrix)
{
    if (!matrix)
        return;
    free(matrix->row_ptr);
    free(matrix->col_ind);
    free(matrix->val);
    free(matrix);
}

static pdhg_parameters_t quiet_parameters(void)
{
    pdhg_parameters_t parameters;
    memset(&parameters, 0, sizeof(parameters));
    parameters.verbose = 0;
    parameters.termination_criteria.eps_feasible_relative = 1e-8;
    return parameters;
}

static int test_all_fixed_postsolve(void)
{
    qp_problem_t problem;
    pdhg_parameters_t parameters = quiet_parameters();
    pdhcg_presolve_info_t *info;
    pdhcg_result_t *result;
    double lower[] = {0.0, 0.0};
    double upper[] = {1e30, 0.0};
    double objective[] = {1.0, 2.0};
    double row_lower[] = {1.0};
    double row_upper[] = {1.0};
    double row_offset[] = {0.0};

    memset(&problem, 0, sizeof(problem));
    problem.num_variables = 2;
    problem.num_constraints = 1;
    problem.constraint_matrix_num_nonzeros = 2;
    problem.constraint_matrix = create_csr(1, 2);
    CHECK(problem.constraint_matrix != NULL);
    problem.constraint_matrix->row_ptr[1] = 2;
    problem.constraint_matrix->col_ind[0] = 0;
    problem.constraint_matrix->col_ind[1] = 1;
    problem.constraint_matrix->val[0] = 1.0;
    problem.constraint_matrix->val[1] = 1.0;
    problem.variable_lower_bound = lower;
    problem.variable_upper_bound = upper;
    problem.objective_vector = objective;
    problem.constraint_lower_bound = row_lower;
    problem.constraint_upper_bound = row_upper;
    problem.affine_cone_offset = row_offset;

    info = pdhcg_presolve(&problem, &parameters);
    CHECK(info != NULL);
    CHECK(info->presolve_status == PDHCG_PRESOLVE_STATUS_REDUCED);
    if (info->problem_solved_during_presolve)
    {
        result = pdhcg_create_result_from_presolve(info, &problem);
        CHECK(result != NULL);
        CHECK(result->termination_reason == TERMINATION_REASON_OPTIMAL);
        CHECK(fabs(result->primal_objective_value - 1.0) <= 1e-12);
    }
    else
    {
        CHECK(info->reduced_problem != NULL);
        CHECK(info->reduced_problem->num_variables == 1);
        result = (pdhcg_result_t *)calloc(1, sizeof(pdhcg_result_t));
        CHECK(result != NULL);
        result->primal_solution = (double *)calloc((size_t)info->reduced_problem->num_variables, sizeof(double));
        result->dual_solution = (double *)calloc((size_t)info->reduced_problem->num_constraints, sizeof(double));
        result->reduced_cost = (double *)calloc((size_t)info->reduced_problem->num_variables, sizeof(double));
        CHECK(result->primal_solution && result->dual_solution && result->reduced_cost);
        result->primal_solution[0] = 1.0;
        result->dual_solution[0] = 1.0;
        CHECK(pdhcg_postsolve(info, result, &problem));
    }
    CHECK(result->primal_solution != NULL);
    CHECK(fabs(result->primal_solution[0] - 1.0) <= 1e-12);
    CHECK(fabs(result->primal_solution[1]) <= 1e-12);

    free(result->primal_solution);
    free(result->dual_solution);
    free(result->reduced_cost);
    free(result);
    pdhcg_presolve_info_free(info);
    free_csr(problem.constraint_matrix);
    return 0;
}

/* Variable 0 is fixed at 2 and a cone on variables 1 to n - 1 follows, with Q = I to keep it. */
static qp_problem_t *cone_after_fixed_variable(const cone_spec_t *cone, int n)
{
    double q[49] = {0}, lower[7], upper[7];
    for (int i = 0; i < n; ++i)
    {
        q[i * n + i] = 1.0;
        lower[i] = i == 0 ? 2.0 : -INFINITY;
        upper[i] = i == 0 ? 2.0 : INFINITY;
    }
    matrix_desc_t Q = {.m = n, .n = n, .fmt = matrix_dense, .data.dense.A = q};
    return create_qp_problem(NULL, &Q, NULL, NULL, NULL, NULL, NULL, lower, upper, NULL, 1, cone, NULL, NULL, 0, NULL);
}

static int test_cone_layout_and_postsolve(cone_type_t type, int v_dim, int length)
{
    const cone_spec_t cone = {.type = type, .start_idx = 1, .v_dim = v_dim, .power_alpha = 0.37};
    qp_problem_t *problem = cone_after_fixed_variable(&cone, length + 1);
    CHECK(problem != NULL);
    pdhg_parameters_t parameters = quiet_parameters();
    pdhcg_presolve_info_t *info = pdhcg_presolve(problem, &parameters);
    CHECK(info != NULL);
    CHECK(info->presolve_status == PDHCG_PRESOLVE_STATUS_REDUCED);
    CHECK(!info->problem_solved_during_presolve);
    const qp_problem_t *reduced = info->reduced_problem;
    CHECK(reduced != NULL);
    CHECK(reduced->num_variables == length);
    CHECK(reduced->cones.num_cones == 1);
    CHECK(reduced->cones.start_idx[0] == 0);
    CHECK(reduced->cones.v_dim[0] == v_dim);
    CHECK(reduced->cones.type[0] == type);
    if (type == CONE_POWER)
        CHECK(fabs(reduced->cones.power_alpha[0] - 0.37) <= 1e-15);

    /* Every entry returns to its own place. */
    pdhcg_result_t result = {0};
    result.primal_solution = (double *)calloc((size_t)length, sizeof(double));
    result.reduced_cost = (double *)calloc((size_t)length, sizeof(double));
    CHECK(result.primal_solution && result.reduced_cost);
    for (int i = 0; i < length; ++i)
        result.primal_solution[i] = i + 1.0;
    CHECK(pdhcg_postsolve(info, &result, problem));
    CHECK(result.num_variables == length + 1);
    CHECK(fabs(result.primal_solution[0] - 2.0) <= 1e-12);
    for (int i = 0; i < length; ++i)
        CHECK(fabs(result.primal_solution[i + 1] - (i + 1.0)) <= 1e-12);

    free(result.primal_solution);
    free(result.dual_solution);
    free(result.reduced_cost);
    pdhcg_presolve_info_free(info);
    qp_problem_free(problem);
    return 0;
}

/* min y^2 - 2 y with 2 as the middle matrix; the other variable is fixed. */
static int test_diagonal_middle_matrix(void)
{
    const double c[] = {0.0, -2.0}, q[] = {1.0, 0.0, 0.0, 0.0}, r[] = {0.0, 1.0}, middle[] = {2.0};
    const double lower[] = {0.0, 0.0}, upper[] = {0.0, INFINITY};
    matrix_desc_t Q = {.m = 2, .n = 2, .fmt = matrix_dense, .data.dense.A = q};
    matrix_desc_t R = {.m = 1, .n = 2, .fmt = matrix_dense, .data.dense.A = r};
    matrix_desc_t M = {.m = 1, .n = 1, .fmt = matrix_dense, .data.dense.A = middle};
    qp_problem_t *problem =
        create_qp_problem(c, &Q, &R, &M, NULL, NULL, NULL, lower, upper, NULL, 0, NULL, NULL, NULL, 0, NULL);
    CHECK(problem != NULL);
    pdhg_parameters_t parameters = quiet_parameters();
    pdhcg_presolve_info_t *info = pdhcg_presolve(problem, &parameters);
    CHECK(info != NULL);
    CHECK(info->presolve_status == PDHCG_PRESOLVE_STATUS_REDUCED);
    const qp_problem_t *reduced = info->reduced_problem;
    CHECK(reduced != NULL);
    CHECK(reduced->num_variables == 1);
    CHECK(reduced->num_rank_lowrank_obj == 1);
    CHECK(reduced->objective_lowrank_middle_matrix != NULL);
    CHECK(reduced->objective_lowrank_middle_matrix_num_nonzeros == 1);
    CHECK(reduced->objective_lowrank_middle_matrix->col_ind[0] == 0);
    CHECK(fabs(reduced->objective_lowrank_middle_matrix->val[0] - 2.0) <= 1e-12);
    pdhcg_presolve_info_free(info);
    qp_problem_free(problem);
    return 0;
}

static int test_small_psd_solver(int order)
{
    int n = 1 + order * (order + 1) / 2;
    double q[16] = {0}, objective[4] = {0}, lower[4], upper[4];
    double expected[4] = {2.0, 0.0, 0.0, 0.0};
    for (int i = 0; i < n; ++i)
    {
        q[i * n + i] = 1.0;
        lower[i] = -INFINITY;
        upper[i] = INFINITY;
    }
    lower[0] = upper[0] = 2.0;
    objective[1] = 1.0;
    if (order == 2)
    {
        /* Project [-1, 2; 2, 1] onto PSD2; presolve removes the fixed prefix. */
        objective[2] = -2.0 * sqrt(2.0);
        objective[3] = -1.0;
        expected[1] = 0.5 * (sqrt(5.0) - 1.0);
        expected[2] = sqrt(2.0);
        expected[3] = 0.5 * (sqrt(5.0) + 1.0);
    }
    matrix_desc_t Q = {.m = n, .n = n, .fmt = matrix_dense};
    Q.data.dense.A = q;
    cone_spec_t cone = {.type = CONE_PSD, .start_idx = 1, .v_dim = order};
    qp_problem_t *problem = create_qp_problem(
        objective, &Q, NULL, NULL, NULL, NULL, NULL, lower, upper, NULL, 1, &cone, NULL, NULL, 0, NULL);
    CHECK(problem != NULL);
    pdhg_parameters_t parameters;
    set_default_parameters(&parameters);
    parameters.verbose = 0;
    parameters.presolve = true;
    parameters.termination_criteria.eps_optimal_relative = 1e-7;
    parameters.termination_criteria.eps_feasible_relative = 1e-7;
    parameters.termination_criteria.iteration_limit = 20000;
    parameters.termination_criteria.time_sec_limit = 30.0;
    pdhcg_presolve_info_t *info = pdhcg_presolve(problem, &parameters);
    CHECK(info != NULL && info->presolve_status == PDHCG_PRESOLVE_STATUS_REDUCED);
    if (!info->problem_solved_during_presolve)
        CHECK(info->reduced_problem != NULL && info->reduced_problem->num_variables < n);
    pdhcg_presolve_info_free(info);

    pdhcg_result_t *result = solve_qp_problem(problem, &parameters);
    CHECK(result != NULL && result->termination_reason == TERMINATION_REASON_OPTIMAL);
    CHECK(result->num_variables == n);
    for (int i = 0; i < n; ++i)
        CHECK(isfinite(result->primal_solution[i]) && fabs(result->primal_solution[i] - expected[i]) < 2e-5);
    CHECK(problem->cones.num_cones == 1 && problem->cones.type[0] == CONE_PSD && problem->cones.v_dim[0] == order &&
          problem->cones.start_idx[0] == 1);
    CHECK(problem->variable_lower_bound[0] == 2.0 && problem->variable_upper_bound[0] == 2.0);
    pdhcg_result_free(result);
    qp_problem_free(problem);
    return 0;
}

static pdhg_parameters_t presolve_parameters(void)
{
    pdhg_parameters_t parameters;
    set_default_parameters(&parameters);
    parameters.verbose = 0;
    parameters.presolve = true;
    parameters.termination_criteria.eps_optimal_relative = 1e-7;
    parameters.termination_criteria.eps_feasible_relative = 1e-7;
    parameters.termination_criteria.iteration_limit = 20000;
    return parameters;
}

/* min -x0 with x0 - x1 = 0, and x0 + x1 <= -1 or no other row, x >= 0. */
static int test_presolve_status(bool unbounded)
{
    const double c[] = {-1.0, 0.0}, a[] = {1.0, -1.0, 1.0, 1.0}, zero[] = {0.0, 0.0};
    const double lower[] = {0.0, -INFINITY}, upper[] = {0.0, unbounded ? INFINITY : -1.0};
    matrix_desc_t A = {.m = 2, .n = 2, .fmt = matrix_dense, .data.dense.A = a};
    qp_problem_t *problem =
        create_qp_problem(c, NULL, NULL, NULL, &A, lower, upper, zero, NULL, NULL, 0, NULL, NULL, NULL, 0, NULL);
    CHECK(problem != NULL);
    pdhg_parameters_t parameters = presolve_parameters();
    pdhcg_result_t *result = solve_qp_problem(problem, &parameters);
    CHECK(result != NULL);
    CHECK(result->presolve_status ==
          (unbounded ? PDHCG_PRESOLVE_STATUS_DUAL_INFEASIBLE : PDHCG_PRESOLVE_STATUS_PRIMAL_INFEASIBLE));
    CHECK(result->termination_reason ==
          (unbounded ? TERMINATION_REASON_DUAL_INFEASIBLE : TERMINATION_REASON_PRIMAL_INFEASIBLE));
    CHECK(result->total_count == 0);
    CHECK(result->primal_solution != NULL && result->dual_solution != NULL && result->reduced_cost != NULL);
    pdhcg_result_free(result);
    qp_problem_free(problem);
    return 0;
}

/* x0 = x1 + x2 would spread q0 over the pair (1, 2); the empty column 3 can still go. */
static int test_diagonal_q_stays_diagonal(void)
{
    const double q[] = {2, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0}, c[] = {1.0, -3.0, -1.0, 1.0};
    const double a[] = {1.0, -1.0, -1.0, 0.0}, zero[] = {0.0}, x_lower[] = {-INFINITY, 0.0, 0.0, 5.0};
    matrix_desc_t Q = {.m = 4, .n = 4, .fmt = matrix_dense, .data.dense.A = q};
    matrix_desc_t A = {.m = 1, .n = 4, .fmt = matrix_dense, .data.dense.A = a};
    qp_problem_t *problem =
        create_qp_problem(c, &Q, NULL, NULL, &A, zero, zero, x_lower, NULL, NULL, 0, NULL, NULL, NULL, 0, NULL);
    CHECK(problem != NULL);
    pdhg_parameters_t parameters = presolve_parameters();
    pdhcg_presolve_info_t *info = pdhcg_presolve(problem, &parameters);
    CHECK(info != NULL && info->reduced_problem != NULL);
    const qp_problem_t *reduced = info->reduced_problem;
    CHECK(reduced->num_variables == 3 && reduced->objective_sparse_matrix_num_nonzeros == 3);
    for (int i = 0; i < 3; ++i)
        CHECK(reduced->objective_sparse_matrix->col_ind[i] == i);
    pdhcg_presolve_info_free(info);

    /* x1 = 2/3, x2 = 0, x0 = 2/3 */
    pdhcg_result_t *result = solve_qp_problem(problem, &parameters);
    CHECK(result != NULL && result->termination_reason == TERMINATION_REASON_OPTIMAL);
    const double expected[] = {2.0 / 3.0, 2.0 / 3.0, 0.0, 5.0};
    for (int i = 0; i < 4; ++i)
        CHECK(fabs(result->primal_solution[i] - expected[i]) < 1e-5);
    CHECK(result->num_reduced_variables == 3 && result->relative_primal_residual <= 1e-7);
    pdhcg_result_free(result);
    qp_problem_free(problem);
    return 0;
}

/* Projection onto PSD4 with the entries between {0, 2} and {1, 3} at zero: presolve splits the cone into two
   blocks whose entries alternate. */
static int test_interleaved_psd_blocks(void)
{
    enum
    {
        ORDER = 4,
        SIZE = 10
    };
    /* svec by columns: 00 10 20 30 11 21 31 22 32 33 */
    double q[SIZE * SIZE] = {0}, c[SIZE] = {0}, expected[SIZE] = {0}, a[4 * SIZE] = {0};
    const double zero[4] = {0};
    const int coupled[] = {0, 2, 7, 4, 6, 9}, uncoupled[] = {1, 3, 5, 8};
    for (int row = 0; row < 4; ++row)
        a[row * SIZE + uncoupled[row]] = 1.0;
    for (int block = 0; block < 2; ++block)
    {
        /* [-1, 2; 2, 1] and twice that */
        const int *slot = coupled + 3 * block;
        double scale = 1.0 + block;
        c[slot[0]] = scale;
        c[slot[1]] = -2.0 * sqrt(2.0) * scale;
        c[slot[2]] = -scale;
        expected[slot[0]] = 0.5 * (sqrt(5.0) - 1.0) * scale;
        expected[slot[1]] = sqrt(2.0) * scale;
        expected[slot[2]] = 0.5 * (sqrt(5.0) + 1.0) * scale;
        for (int i = 0; i < 3; ++i)
            q[slot[i] * SIZE + slot[i]] = 1.0;
    }
    matrix_desc_t Q = {.m = SIZE, .n = SIZE, .fmt = matrix_dense, .data.dense.A = q};
    matrix_desc_t A = {.m = 4, .n = SIZE, .fmt = matrix_dense, .data.dense.A = a};
    cone_spec_t cone = {.type = CONE_PSD, .start_idx = 0, .v_dim = ORDER};
    qp_problem_t *problem =
        create_qp_problem(c, &Q, NULL, NULL, &A, zero, zero, NULL, NULL, NULL, 1, &cone, NULL, NULL, 0, NULL);
    CHECK(problem != NULL);
    pdhg_parameters_t parameters = presolve_parameters();
    pdhcg_presolve_info_t *info = pdhcg_presolve(problem, &parameters);
    CHECK(info != NULL && info->reduced_problem != NULL);
    CHECK(info->reduced_problem->cones.num_cones == 2 && info->reduced_problem->num_variables == 6);
    pdhcg_presolve_info_free(info);
    pdhcg_result_t *result = solve_qp_problem(problem, &parameters);
    CHECK(result != NULL && result->termination_reason == TERMINATION_REASON_OPTIMAL);
    for (int i = 0; i < SIZE; ++i)
        CHECK(fabs(result->primal_solution[i] - expected[i]) < 2e-5);
    pdhcg_result_free(result);
    qp_problem_free(problem);
    return 0;
}

/* min x3 with |(x0, x1)| <= x2, x0 = 3 fixed, x1 = 4 and x3 = x2, so x2 = 5; variable 4 is fixed by its bounds. */
static int test_fixed_cone_entry(void)
{
    const double c[] = {0.0, 0.0, 0.0, 1.0, 0.0}, a[] = {0, 1, 0, 0, 0, 0, 0, 1, -1, 0};
    const double sides[] = {4.0, 0.0};
    const double lower[] = {-INFINITY, -INFINITY, -INFINITY, -INFINITY, 1.0};
    const double upper[] = {INFINITY, INFINITY, INFINITY, INFINITY, 1.0};
    matrix_desc_t A = {.m = 2, .n = 5, .fmt = matrix_dense, .data.dense.A = a};
    cone_spec_t cone = {.type = CONE_STANDARD_SOC, .start_idx = 0, .v_dim = 1};
    qp_problem_t *problem =
        create_qp_problem(c, NULL, NULL, NULL, &A, sides, sides, lower, upper, NULL, 1, &cone, NULL, NULL, 0, NULL);
    CHECK(problem != NULL && set_cone_fixed(problem, 0, 0, 3.0) == 0);
    pdhg_parameters_t parameters = presolve_parameters();
    pdhcg_result_t *result = solve_qp_problem(problem, &parameters);
    CHECK(result != NULL && result->termination_reason == TERMINATION_REASON_OPTIMAL);
    CHECK(result->presolve_status == PDHCG_PRESOLVE_STATUS_REDUCED);
    const double expected[] = {3.0, 4.0, 5.0, 5.0, 1.0};
    for (int i = 0; i < 5; ++i)
        CHECK(fabs(result->primal_solution[i] - expected[i]) < 1e-5);
    CHECK(fabs(result->primal_solution[0] - 3.0) < 1e-12);
    pdhcg_result_free(result);
    qp_problem_free(problem);
    return 0;
}

/* min 0.5 |x|^2 + c'x with F x + g in a cone, F a shuffled scaling, x[length] fixed and one linear row. Presolve
   must give the same primal and dual solution. */
static int test_affine_cone(cone_type_t type, int v_dim, int length)
{
    enum
    {
        MAX = 7
    };
    int n = length + 1;
    double q[MAX * MAX] = {0}, a[MAX] = {0}, f[MAX * MAX] = {0}, c[MAX], g[MAX], lower[MAX], upper[MAX];
    for (int i = 0; i < n; ++i)
    {
        q[i * n + i] = 1.0;
        c[i] = 1.0 - 0.7 * i;
        lower[i] = i == length ? 2.0 : -INFINITY;
        upper[i] = i == length ? 2.0 : INFINITY;
    }
    for (int i = 0; i < length; ++i)
    {
        f[i * n + (i + 1) % length] = 1.0 + 0.5 * i;
        f[i * n + length] = 0.1;
        g[i] = 0.3 * i - 0.5;
    }
    a[0] = a[length] = 1.0;
    const double side = 2.5;
    matrix_desc_t Q = {.m = n, .n = n, .fmt = matrix_dense, .data.dense.A = q};
    matrix_desc_t A = {.m = 1, .n = n, .fmt = matrix_dense, .data.dense.A = a};
    matrix_desc_t F = {.m = length, .n = n, .fmt = matrix_dense, .data.dense.A = f};
    const cone_spec_t cone = {.type = type, .start_idx = 0, .v_dim = v_dim, .power_alpha = 0.37};
    qp_problem_t *problem =
        create_qp_problem(c, &Q, NULL, NULL, &A, NULL, &side, lower, upper, NULL, 0, NULL, &F, g, 1, &cone);
    CHECK(problem != NULL);
    pdhg_parameters_t parameters = presolve_parameters();
    pdhcg_result_t *with = solve_qp_problem(problem, &parameters);
    parameters.presolve = false;
    pdhcg_result_t *without = solve_qp_problem(problem, &parameters);
    CHECK(with != NULL && with->termination_reason == TERMINATION_REASON_OPTIMAL);
    CHECK(without != NULL && without->termination_reason == TERMINATION_REASON_OPTIMAL);
    CHECK(with->presolve_status == PDHCG_PRESOLVE_STATUS_REDUCED && with->num_reduced_variables < n);
    for (int i = 0; i < n; ++i)
        CHECK(fabs(with->primal_solution[i] - without->primal_solution[i]) < 1e-4);
    for (int i = 0; i < length + 1; ++i)
        CHECK(fabs(with->dual_solution[i] - without->dual_solution[i]) < 1e-3);
    pdhcg_result_free(with);
    pdhcg_result_free(without);
    qp_problem_free(problem);
    return 0;
}

/* The objective, and at `rows` A x or, on affine cones, F x + g. */
static double evaluate(const qp_problem_t *problem, const double *x, double *rows)
{
    const CsrComponent *Q = problem->objective_sparse_matrix, *R = problem->objective_lowrank_matrix;
    const CsrComponent *A = problem->constraint_matrix, *M = problem->objective_lowrank_middle_matrix;
    double value = problem->objective_constant;
    for (int i = 0; i < problem->num_variables; ++i)
    {
        value += problem->objective_vector[i] * x[i];
        for (int k = Q->row_ptr[i]; k < Q->row_ptr[i + 1]; ++k)
            value += 0.5 * x[i] * Q->val[k] * x[Q->col_ind[k]];
    }
    for (int i = 0; i < problem->num_rank_lowrank_obj; ++i)
    {
        double product = 0.0;
        for (int k = R->row_ptr[i]; k < R->row_ptr[i + 1]; ++k)
            product += R->val[k] * x[R->col_ind[k]];
        value += 0.5 * M->val[i] * product * product;
    }
    for (int i = 0; i < problem->num_constraints; ++i)
    {
        rows[i] = problem->affine_cone_offset[i];
        for (int k = A->row_ptr[i]; k < A->row_ptr[i + 1]; ++k)
            rows[i] += A->val[k] * x[A->col_ind[k]];
    }
    return value;
}

/* Bounds of 1e9 against sides of 1 with every kind of term. The problem that presolve returns must have the objective
   and the distances to the sides of the given one. */
static int test_shift_to_bounds(void)
{
    enum
    {
        N = 4,
        LINEAR = 2,
        AFFINE = 3
    };
    const double q[] = {3, 1, 0, 0, 1, 4, -1, 0, 0, -1, 2, 1, 0, 0, 1, 3}, r[] = {1, -2, 1, 1}, middle[] = {0.5};
    const double c[] = {2, -1, 3, 1}, a[] = {1, 1, 1, -1, 2, 3, -1, 1}, sides[] = {1, 0, 1, INFINITY};
    const double f[] = {1, 2, 0, 1, 0, 1, 1, -1, 2, 0, 1, 1}, g[] = {1, -2, 0.5}, constant = 7.0;
    const double lower[] = {1e9, -2e9, 0, -INFINITY}, upper[] = {3e9, -1e9, INFINITY, INFINITY};
    matrix_desc_t Q = {.m = N, .n = N, .fmt = matrix_dense, .data.dense.A = q};
    matrix_desc_t R = {.m = 1, .n = N, .fmt = matrix_dense, .data.dense.A = r};
    matrix_desc_t M = {.m = 1, .n = 1, .fmt = matrix_dense, .data.dense.A = middle};
    matrix_desc_t A = {.m = LINEAR, .n = N, .fmt = matrix_dense, .data.dense.A = a};
    matrix_desc_t F = {.m = AFFINE, .n = N, .fmt = matrix_dense, .data.dense.A = f};
    const cone_spec_t cone = {.type = CONE_STANDARD_SOC, .start_idx = 0, .v_dim = AFFINE - 2};
    qp_problem_t *problem =
        create_qp_problem(c, &Q, &R, &M, &A, sides, sides + 2, lower, upper, &constant, 0, NULL, &F, g, 1, &cone);
    CHECK(problem != NULL);
    pdhg_parameters_t parameters = quiet_parameters();
    pdhcg_presolve_info_t *info = pdhcg_presolve(problem, &parameters);
    CHECK(info != NULL && info->reduced_problem != NULL && info->shift != NULL);
    const qp_problem_t *reduced = info->reduced_problem;
    CHECK(reduced->num_variables == N && reduced->num_constraints == LINEAR + AFFINE);
    CHECK(reduced->variable_lower_bound[0] == 0.0 && reduced->variable_upper_bound[1] == 0.0);

    const double z[] = {3e8, -2e8, 1e8, 7e8};
    double rows[LINEAR + AFFINE], reduced_rows[LINEAR + AFFINE];
    pdhcg_result_t result = {0};
    result.primal_solution = (double *)calloc(N, sizeof(double));
    result.reduced_cost = (double *)calloc(N, sizeof(double));
    result.dual_solution = (double *)calloc(LINEAR + AFFINE, sizeof(double));
    memcpy(result.primal_solution, z, sizeof(z));
    double reduced_value = evaluate(reduced, z, reduced_rows);
    CHECK(pdhcg_postsolve(info, &result, problem));
    double value = evaluate(problem, result.primal_solution, rows);
    CHECK(result.primal_solution[0] == 1.3e9 && result.primal_solution[1] == -1.2e9);
    CHECK(result.primal_solution[2] == 1e8 && result.primal_solution[3] == 7e8);
    CHECK(fabs(value - reduced_value) <= 1e-13 * fabs(value));
    for (int i = 0; i < LINEAR + AFFINE; ++i)
    {
        double side = i < LINEAR ? problem->constraint_lower_bound[i] : 0.0;
        double reduced_side = i < LINEAR ? reduced->constraint_lower_bound[i] : 0.0;
        CHECK(fabs((rows[i] - side) - (reduced_rows[i] - reduced_side)) <= 1e-5);
    }
    free(result.primal_solution);
    free(result.dual_solution);
    free(result.reduced_cost);
    pdhcg_presolve_info_free(info);
    qp_problem_free(problem);
    return 0;
}

/* min |x - target|^2 / (2 unit) with x0 = x1 + x2 and bounds around the solution. With a unit of 1e9 doubles are too
   coarse for a row whose right-hand side is 0. */
static int test_large_solution(double unit, bool shifted)
{
    const double target[] = {5.5, 3.2, 1.5}, expected[] = {157.0 / 30, 52.0 / 15, 53.0 / 30}, a[] = {1, -1, -1};
    const double zero[] = {0.0}, lower[] = {5 * unit, 3 * unit, unit};
    double q[9] = {0}, c[3];
    for (int j = 0; j < 3; ++j)
    {
        q[4 * j] = 1.0 / unit;
        c[j] = -target[j];
    }
    matrix_desc_t Q = {.m = 3, .n = 3, .fmt = matrix_dense, .data.dense.A = q};
    matrix_desc_t A = {.m = 1, .n = 3, .fmt = matrix_dense, .data.dense.A = a};
    qp_problem_t *problem =
        create_qp_problem(c, &Q, NULL, NULL, &A, zero, zero, lower, NULL, NULL, 0, NULL, NULL, NULL, 0, NULL);
    CHECK(problem != NULL);
    pdhg_parameters_t parameters = presolve_parameters();
    parameters.termination_criteria.eps_optimal_relative = 1e-8;
    parameters.termination_criteria.eps_feasible_relative = 1e-8;
    pdhcg_presolve_info_t *info = pdhcg_presolve(problem, &parameters);
    CHECK(info != NULL && (info->shift != NULL) == shifted);
    pdhcg_presolve_info_free(info);
    pdhcg_result_t *result = solve_qp_problem(problem, &parameters);
    CHECK(result != NULL && result->termination_reason == TERMINATION_REASON_OPTIMAL);
    for (int j = 0; j < 3; ++j)
        CHECK(fabs(result->primal_solution[j] / unit - expected[j]) < 1e-7);
    pdhcg_result_free(result);
    qp_problem_free(problem);
    return 0;
}

/* x = 1 and |(x, 0.5)| <= t for a constant t: presolve removes the variable, and constants are left in the cone. */
static int test_constant_cone(double t, termination_reason_t expected)
{
    const double q[] = {1.0}, f[] = {1.0, 0.0, 0.0}, g[] = {0.0, 0.5, t}, one[] = {1.0};
    matrix_desc_t Q = {.m = 1, .n = 1, .fmt = matrix_dense, .data.dense.A = q};
    matrix_desc_t F = {.m = 3, .n = 1, .fmt = matrix_dense, .data.dense.A = f};
    const cone_spec_t cone = {.type = CONE_STANDARD_SOC, .start_idx = 0, .v_dim = 1};
    qp_problem_t *problem =
        create_qp_problem(NULL, &Q, NULL, NULL, NULL, NULL, NULL, one, one, NULL, 0, NULL, &F, g, 1, &cone);
    CHECK(problem != NULL);
    pdhg_parameters_t parameters = presolve_parameters();
    pdhcg_result_t *result = solve_qp_problem(problem, &parameters);
    CHECK(result != NULL && result->termination_reason == expected);
    CHECK(result->num_reduced_variables == 0 && result->num_reduced_constraints == 3);
    CHECK(result->primal_solution != NULL && result->dual_solution != NULL && result->reduced_cost != NULL);
    if (expected == TERMINATION_REASON_OPTIMAL)
        CHECK(result->primal_solution[0] == 1.0 && result->primal_objective_value == 0.5);
    pdhcg_result_free(result);
    qp_problem_free(problem);
    return 0;
}

/* min 0.5 |X|^2 + <C, X> over PSD3 with X00 = 0, which presolve turns into PSD2: X01 and X02 vanish too. Their costs,
   along an eigenvector of the solution, decide whether the PSD3 cone has a multiplier or only its face. */
static int test_cone_face(bool attained)
{
    const double s5 = sqrt(5.0), length = sqrt(4.0 + (1.0 + s5) * (1.0 + s5));
    const double small = 2.0 / length, large = (1.0 + s5) / length, sqrt2 = sqrt(2.0);
    const double c[] = {
        0.0, sqrt2 * (attained ? small : large), sqrt2 * (attained ? -large : small), -2.0, -2.0 * sqrt2, 0.0};
    const double a[] = {1.0, 0.0, 0.0, 0.0, 0.0, 0.0}, zero[] = {0.0};
    double q[36] = {0};
    for (int i = 0; i < 6; ++i)
        q[7 * i] = 1.0;
    matrix_desc_t Q = {.m = 6, .n = 6, .fmt = matrix_dense, .data.dense.A = q};
    matrix_desc_t A = {.m = 1, .n = 6, .fmt = matrix_dense, .data.dense.A = a};
    const cone_spec_t cone = {.type = CONE_PSD, .start_idx = 0, .v_dim = 3};
    qp_problem_t *problem =
        create_qp_problem(c, &Q, NULL, NULL, &A, zero, zero, NULL, NULL, NULL, 1, &cone, NULL, NULL, 0, NULL);
    CHECK(problem != NULL);
    pdhg_parameters_t parameters = presolve_parameters();
    pdhcg_result_t *result = solve_qp_problem(problem, &parameters);
    CHECK(result != NULL && result->termination_reason == TERMINATION_REASON_OPTIMAL);
    CHECK(result->num_reduced_variables == 3);
    CHECK(fabs(result->primal_objective_value + 3.0 + s5) < 1e-5);
    for (int i = 1; i < 6; ++i)
        CHECK(fabs(result->reduced_cost[i] - (result->primal_solution[i] + c[i])) < 1e-5);
    if (attained) /* the least that makes the multiplier positive semidefinite */
        CHECK(fabs(result->reduced_cost[0] - 1.0 / (s5 - 1.0)) < 1e-4);
    pdhcg_result_free(result);
    qp_problem_free(problem);
    return 0;
}

int main(void)
{
    if (!pdhcg_presolve_available())
    {
        printf("Spruce integration is disabled; skipping.\n");
        return 0;
    }
    CHECK(strncmp(pdhcg_presolve_version(), "Spruce ", 7) == 0);
    printf("all-fixed postsolve...\n");
    fflush(stdout);
    if (test_all_fixed_postsolve())
        return 1;
    printf("cone layouts and postsolve...\n");
    fflush(stdout);
    if (test_cone_layout_and_postsolve(CONE_STANDARD_SOC, 2, 4) ||
        test_cone_layout_and_postsolve(CONE_ROTATED_SOC, 2, 4) ||
        test_cone_layout_and_postsolve(CONE_EXPONENTIAL, 1, 3) || test_cone_layout_and_postsolve(CONE_POWER, 1, 3) ||
        test_cone_layout_and_postsolve(CONE_PSD, 3, 6))
        return 1;
    printf("diagonal middle matrix...\n");
    fflush(stdout);
    if (test_diagonal_middle_matrix())
        return 1;
    printf("small PSD solve with presolve and original-coordinate recovery...\n");
    fflush(stdout);
    if (test_small_psd_solver(1) || test_small_psd_solver(2))
        return 1;
    printf("status of infeasible and unbounded problems...\n");
    fflush(stdout);
    if (test_presolve_status(false) || test_presolve_status(true))
        return 1;
    printf("diagonal Q...\n");
    fflush(stdout);
    if (test_diagonal_q_stays_diagonal())
        return 1;
    printf("interleaved PSD blocks...\n");
    fflush(stdout);
    if (test_interleaved_psd_blocks())
        return 1;
    printf("fixed cone entry...\n");
    fflush(stdout);
    if (test_fixed_cone_entry())
        return 1;
    printf("affine cones...\n");
    fflush(stdout);
    if (test_affine_cone(CONE_STANDARD_SOC, 2, 4) || test_affine_cone(CONE_ROTATED_SOC, 2, 4) ||
        test_affine_cone(CONE_EXPONENTIAL, 1, 3) || test_affine_cone(CONE_POWER, 1, 3) ||
        test_affine_cone(CONE_PSD, 3, 6))
        return 1;
    printf("constant cones...\n");
    fflush(stdout);
    if (test_constant_cone(1.2, TERMINATION_REASON_OPTIMAL) ||
        test_constant_cone(1.1, TERMINATION_REASON_PRIMAL_INFEASIBLE))
        return 1;
    printf("face of a cone...\n");
    fflush(stdout);
    if (test_cone_face(true) || test_cone_face(false))
        return 1;
    printf("shift to the bounds...\n");
    fflush(stdout);
    if (test_shift_to_bounds() || test_large_solution(1.0, false) || test_large_solution(1e9, true))
        return 1;
    printf("Spruce integration tests passed.\n");
    return 0;
}
