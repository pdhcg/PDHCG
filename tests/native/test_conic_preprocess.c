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
#include "preprocess.h"
#include "qcqp_transform.h"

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

static void check_value(double actual, double expected, double tolerance, const char *message)
{
    check(actual == expected || (isfinite(actual) && isfinite(expected) &&
          fabs(actual - expected) <= tolerance * (1.0 + fabs(expected))), message);
}

static void check_matrix(const CsrComponent *matrix, int rows, int columns, const double *expected,
                         const int *row_map, const int *column_map)
{
    check(matrix && matrix->row_ptr, "preprocessed CSR storage exists");
    if (!matrix || !matrix->row_ptr)
        return;
    for (int i = 0; i < rows; ++i)
        for (int j = 0; j < columns; ++j)
        {
            double value = 0.0;
            for (int k = matrix->row_ptr[i]; k < matrix->row_ptr[i + 1]; ++k)
                if (matrix->col_ind[k] == j)
                    value += matrix->val[k];
            int old_i = row_map ? row_map[i] : i;
            int old_j = column_map ? column_map[j] : j;
            check_value(value, expected[old_i * columns + old_j], 0.0, "CSR coordinate permutation");
        }
}

static void check_scalar_and_noop(void)
{
    double identity[] = {1, 0, 0, 1}, c[] = {1, 2};
    double lower[] = {-0.3, -2}, upper[] = {1, 2}, offset[] = {0.2, -0.3};
    matrix_desc_t F = {.m = 2, .n = 2, .fmt = matrix_dense, .data.dense.A = identity};
    cone_spec_t variable = {.type = CONE_PSD, .start_idx = 0, .v_dim = 1};
    cone_spec_t affine[] = {{.type = CONE_PSD, .start_idx = 0, .v_dim = 1},
                            {.type = CONE_PSD, .start_idx = 1, .v_dim = 1}};
    qp_problem_t *original = create_qp_problem(c, NULL, NULL, NULL, NULL, NULL, NULL, lower, upper,
                                               NULL, 1, &variable, &F, offset, 2, affine);
    check(original != NULL, "create scalar PSD fixture");
    if (!original)
        return;
    original->constraint_lower_bound[0] = 0.1;
    original->constraint_lower_bound[1] = -0.4;
    original->constraint_upper_bound[0] = 0.8;
    original->constraint_upper_bound[1] = 0.7;
    qp_problem_t snapshot = *original;
    qp_problem_t *working = preprocess_conic_problem(original);
    check(working && working != original, "scalar PSD creates a separate working problem");
    if (working && working != original)
    {
        check(working->cones.num_cones == 0 && working->affine_cones.num_cones == 0,
              "scalar PSD blocks become bounds on both axes");
        check(working->variable_lower_bound[0] == 0 && working->variable_lower_bound[1] == -2 &&
              working->constraint_lower_bound[0] == 0.1 && working->constraint_lower_bound[1] == 0,
              "scalar PSD intersects existing lower bounds");
        check(working->variable_upper_bound[0] == 1 && working->constraint_upper_bound[0] == 0.8 &&
              working->constraint_upper_bound[1] == 0.7, "scalar PSD preserves upper bounds");
        check(working->affine_cone_offset == original->affine_cone_offset &&
              working->affine_cone_offset[0] == 0.2 && working->affine_cone_offset[1] == -0.3,
              "affine bounds still apply to Ax + g");
        check(working->constraint_matrix == original->constraint_matrix &&
              working->objective_sparse_matrix == original->objective_sparse_matrix &&
              working->objective_lowrank_matrix == original->objective_lowrank_matrix,
              "scalar-only preprocessing borrows matrix storage");
        qp_problem_t *again = preprocess_conic_problem(working);
        check(again == working, "already normalized problem returns itself");
        free_preprocessed_conic_problem(again, working);
    }
    free_preprocessed_conic_problem(working, original);
    check(memcmp(&snapshot, original, sizeof(snapshot)) == 0 &&
          original->variable_lower_bound[0] == -0.3 && original->constraint_lower_bound[1] == -0.4 &&
          original->cones.type[0] == CONE_PSD && original->affine_cones.num_cones == 2,
          "freeing the scalar view leaves the user's problem intact");
    qp_problem_free(original);

    original = create_qp_problem(c, &F, NULL, NULL, NULL, NULL, NULL, NULL, NULL,
                                 NULL, 0, NULL, NULL, NULL, 0, NULL);
    check(original != NULL, "create no-op fixture");
    if (!original)
        return;
    working = preprocess_conic_problem(original);
    check(working == original, "ordinary QP preprocessing allocates nothing");
    free_preprocessed_conic_problem(working, original);
    check(original->objective_vector[1] == 2, "no-op release does not free the input");
    qp_problem_free(original);
}

/* x >= 0 from a scalar PSD block and ub < 0 leave no feasible point. */
static void check_empty_scalar_psd_bounds(const pdhg_parameters_t *params)
{
    double c[] = {1}, one[] = {1}, lower[] = {-INFINITY}, upper[] = {-1};
    matrix_desc_t unit = {.m = 1, .n = 1, .fmt = matrix_dense, .data.dense.A = one};
    cone_spec_t scalar = {.type = CONE_PSD, .start_idx = 0, .v_dim = 1};
    qp_problem_t *problem = create_qp_problem(c, &unit, NULL, NULL, NULL, NULL, NULL, lower, upper,
                                              NULL, 1, &scalar, NULL, NULL, 0, NULL);
    check(problem != NULL, "create scalar PSD variable with ub < 0");
    if (!problem)
        return;
    check(preprocess_conic_problem(problem) == NULL, "scalar PSD variable with ub < 0 is rejected");
    pdhcg_result_t *result = solve_qp_problem(problem, params);
    check(result == NULL, "solver reports no point for x >= 0, x <= -1");
    if (result)
        pdhcg_result_free(result);
    problem->variable_upper_bound[0] = 0;
    qp_problem_t *working = preprocess_conic_problem(problem);
    check(working && working != problem && working->variable_lower_bound[0] == 0 &&
              working->variable_upper_bound[0] == 0,
          "scalar PSD variable may still be pinned at zero");
    free_preprocessed_conic_problem(working, problem);
    qp_problem_free(problem);

    problem = create_qp_problem(c, NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL,
                                NULL, 0, NULL, &unit, NULL, 1, &scalar);
    check(problem != NULL, "create affine scalar PSD row");
    if (!problem)
        return;
    problem->constraint_upper_bound[0] = -1;
    check(preprocess_conic_problem(problem) == NULL, "affine scalar PSD row with ub < 0 is rejected");
    qp_problem_free(problem);
}

static void check_permutations(void)
{
    enum { N = 14, M = 8 };
    const int columns[N] = {0, 2, 1, 3, 4, 5, 6, 7, 8, 9, 11, 10, 12, 13};
    const int rows[M] = {0, 1, 3, 2, 4, 5, 6, 7};
    double a[M * N], q[N * N], r[2 * N], d[] = {3, 0.25, 0.25, 2};
    double c[N], lower[N], upper[N], x[N], y[M], offset[M - 1];
    double row_lower = -3, row_upper = 4, constant = 0.7;
    for (int i = 0; i < N; ++i)
    {
        c[i] = i + 0.125;
        lower[i] = -INFINITY;
        upper[i] = INFINITY;
        x[i] = 0.125 * (i + 1);
        for (int j = 0; j < N; ++j)
            q[i * N + j] = i == j ? 20.0 + i : (abs(i - j) == 1 ? 0.25 : 0.0);
        r[i] = i + 1;
        r[N + i] = i % 2 ? -0.5 : 0.5;
    }
    lower[0] = -0.4;
    upper[0] = 3;
    lower[N - 1] = -2;
    upper[N - 1] = 4;
    for (int i = 0; i < M; ++i)
    {
        y[i] = 0.25 * (i + 1);
        if (i > 0)
            offset[i - 1] = 0.125 * i;
        for (int j = 0; j < N; ++j)
            a[i * N + j] = (i + j) % 3 ? 16.0 * (i + 1) + j : 0.0;
    }
    matrix_desc_t A = {.m = 1, .n = N, .fmt = matrix_dense, .data.dense.A = a};
    matrix_desc_t F = {.m = M - 1, .n = N, .fmt = matrix_dense, .data.dense.A = a + N};
    matrix_desc_t Q = {.m = N, .n = N, .fmt = matrix_dense, .data.dense.A = q};
    matrix_desc_t R = {.m = 2, .n = N, .fmt = matrix_dense, .data.dense.A = r};
    matrix_desc_t D = {.m = 2, .n = 2, .fmt = matrix_dense, .data.dense.A = d};
    char fixed[] = {1, 0, 0};
    cone_spec_t cones[] = {{.type = CONE_PSD, .start_idx = 0, .v_dim = 1},
                           {.type = CONE_PSD, .start_idx = 1, .v_dim = 2},
                           {.type = CONE_STANDARD_SOC, .start_idx = 4, .v_dim = 1, .is_fixed = fixed},
                           {.type = CONE_POWER, .start_idx = 7, .v_dim = 1, .power_alpha = 0.3},
                           {.type = CONE_PSD, .start_idx = 10, .v_dim = 2}};
    cone_spec_t affine[] = {{.type = CONE_PSD, .start_idx = 0, .v_dim = 1},
                            {.type = CONE_PSD, .start_idx = 1, .v_dim = 2},
                            {.type = CONE_EXPONENTIAL, .start_idx = 4, .v_dim = 1}};
    qp_problem_t *original = create_qp_problem(c, &Q, &R, &D, &A, &row_lower, &row_upper,
                                               lower, upper, &constant, 5, cones, &F, offset, 3, affine);
    check(original != NULL, "create mixed PSD permutation fixture");
    if (!original)
        return;
    set_start_values(original, x, y);
    /* Distinct affine bounds also verify row permutation; they are on Ax + g. */
    for (int i = 1; i < M; ++i)
    {
        original->constraint_lower_bound[i] = -i;
        original->constraint_upper_bound[i] = i + 3;
    }
    qp_problem_t snapshot = *original;
    qp_problem_t *working = preprocess_conic_problem(original);
    check(working && working != original, "PSD2 preprocessing owns a transformed problem");
    if (working && working != original)
    {
        check(working->num_variables == N && working->num_constraints == M &&
              working->num_original_variables == original->num_original_variables &&
              working->objective_constant == constant, "normalization preserves dimensions and objective constant");
        check_matrix(working->constraint_matrix, M, N, a, rows, columns);
        check_matrix(working->objective_sparse_matrix, N, N, q, columns, columns);
        check_matrix(working->objective_lowrank_matrix, 2, N, r, NULL, columns);
        check_matrix(working->objective_lowrank_middle_matrix, 2, 2, d, NULL, NULL);
        for (int i = 0; i < N; ++i)
        {
            check_value(working->objective_vector[i], c[columns[i]], 0, "objective follows variable permutation");
            check_value(working->primal_start[i], x[columns[i]], 0, "primal start follows variable permutation");
            check_value(working->variable_lower_bound[i], i == 0 ? 0 : lower[columns[i]], 0,
                        "variable lower bounds follow normalization");
            check_value(working->variable_upper_bound[i], upper[columns[i]], 0, "variable upper bounds preserved");
            check(working->cones.is_fixed[i] == (i == 4), "unrelated fixed cone coordinates are preserved");
        }
        for (int i = 0; i < M; ++i)
        {
            int old = rows[i];
            check_value(working->dual_start[i], y[old], 0, "dual start follows row permutation");
            check_value(working->affine_cone_offset[i], old == 0 ? 0 : offset[old - 1], 0,
                        "affine offsets follow row permutation");
            check_value(working->constraint_lower_bound[i], i == 1 ? 0 : (old ? -old : row_lower), 0,
                        "affine lower bounds follow normalization");
            check_value(working->constraint_upper_bound[i], old ? old + 3 : row_upper, 0,
                        "affine upper bounds follow row permutation");
        }
        check(working->cones.num_cones == 4 && working->affine_cones.num_cones == 2,
              "only scalar PSD metadata is removed");
        if (working->cones.num_cones == 4 && working->affine_cones.num_cones == 2)
        {
            const int starts[] = {1, 4, 7, 10};
            const cone_type_t types[] = {CONE_ROTATED_SOC, CONE_STANDARD_SOC, CONE_POWER, CONE_ROTATED_SOC};
            for (int i = 0; i < 4; ++i)
                check(working->cones.start_idx[i] == starts[i] && working->cones.type[i] == types[i] &&
                      working->cones.v_dim[i] == 1, "mixed variable cone indices and dimensions");
            check(working->cones.power_alpha[2] == 0.3, "power alpha survives metadata compaction");
            check(working->affine_cones.start_idx[0] == 2 && working->affine_cones.v_dim[0] == 1 &&
                  working->affine_cones.type[0] == CONE_ROTATED_SOC &&
                  working->affine_cones.start_idx[1] == 5 && working->affine_cones.type[1] == CONE_EXPONENTIAL,
                  "affine cone indices remain canonical global row indices");
        }
        double result_x[N], result_y[M], reduced[N];
        for (int i = 0; i < N; ++i)
        {
            result_x[i] = 10 + columns[i];
            reduced[i] = 30 + columns[i];
        }
        for (int i = 0; i < M; ++i)
            result_y[i] = 20 + rows[i];
        pdhcg_result_t result = {.num_variables = N, .num_constraints = M,
                                .primal_solution = result_x, .dual_solution = result_y, .reduced_cost = reduced};
        postprocess_conic_solution(&result, original);
        for (int i = 0; i < N; ++i)
            check(result_x[i] == 10 + i && reduced[i] == 30 + i, "postprocessing restores primal and reduced cost order");
        for (int i = 0; i < M; ++i)
            check(result_y[i] == 20 + i, "postprocessing restores dual row order");
        qp_problem_t *again = preprocess_conic_problem(working);
        check(again == working, "normalization is idempotent");
        free_preprocessed_conic_problem(again, working);
    }
    free_preprocessed_conic_problem(working, original);
    check(memcmp(&snapshot, original, sizeof(snapshot)) == 0 && original->cones.type[1] == CONE_PSD &&
          original->cones.v_dim[1] == 2 && original->cones.start_idx[4] == 10 &&
          original->cones.power_alpha[3] == 0.3 && original->affine_cones.type[1] == CONE_PSD,
          "preprocessing leaves original metadata and ownership intact");
    check_matrix(original->constraint_matrix, M, N, a, NULL, NULL);
    check_matrix(original->objective_sparse_matrix, N, N, q, NULL, NULL);
    check_matrix(original->objective_lowrank_matrix, 2, N, r, NULL, NULL);
    for (int i = 0; i < N; ++i)
        check(original->primal_start[i] == x[i] && original->objective_vector[i] == c[i] &&
              original->variable_lower_bound[i] == lower[i], "original variable arrays are unchanged");
    for (int i = 0; i < M; ++i)
        check(original->dual_start[i] == y[i] && original->affine_cone_offset[i] == (i ? offset[i - 1] : 0),
              "original row arrays are unchanged");
    qp_problem_free(original);
}

static void check_qcqp_retains_cones(const pdhg_parameters_t *params, int linear)
{
    enum { N = 6, M = 3 };
    double c[N] = {0}, a[N] = {0};
    double x[] = {2, 0.5, 1, 0.4, 2, 3}, y = -0.125;
    double lower = -INFINITY, upper = 4;
    if (linear)
        a[2] = 0.25;
    matrix_desc_t A = {.m = 1, .n = N, .fmt = matrix_dense, .data.dense.A = a};
    char fixed[] = {1, 0, 0};
    cone_spec_t cones[] = {{.type = CONE_PSD, .start_idx = 0, .v_dim = 2},
                           {.type = CONE_POWER, .start_idx = 3, .v_dim = 1,
                            .power_alpha = 0.3, .is_fixed = fixed}};
    qp_problem_t *original = create_qp_problem(c, NULL, NULL, NULL, &A, &lower, &upper, NULL, NULL,
                                               NULL, 2, cones, NULL, NULL, 0, NULL);
    check(original != NULL, "create QCQP with original cones");
    if (!original)
        return;
    set_start_values(original, x, &y);
    original->num_quadratic_constraints = 1;
    original->quadratic_constraint_row_indices = calloc(1, sizeof(int));
    original->quadratic_constraint_offsets = malloc(2 * sizeof(int));
    original->quadratic_constraint_offsets[0] = 0;
    original->quadratic_constraint_offsets[1] = 1;
    original->quadratic_constraint_rows = calloc(1, sizeof(int));
    original->quadratic_constraint_cols = calloc(1, sizeof(int));
    original->quadratic_constraint_values = malloc(sizeof(double));
    original->quadratic_constraint_values[0] = 1;
    qp_problem_t *reformulated = qcqp_to_socp_qp(original, params->default_cone_type);
    check(reformulated != NULL, "QCQP reformulation preserves existing cones");
    if (!reformulated)
    {
        qp_problem_free(original);
        return;
    }
    const int standard = params->default_cone_type == CONE_STANDARD_SOC;
    qp_problem_t *working = preprocess_conic_problem(reformulated);
    check(working && working != reformulated, "small PSD normalization follows QCQP reformulation");
    if (working && working != reformulated)
    {
        check(working->num_variables == N && working->num_constraints == M &&
              working->num_quadratic_constraints == 0 && working->cones.num_cones == 2 &&
              working->affine_cones.num_cones == 1,
              "the quadratic row becomes an affine cone without new variables");
        check(working->affine_cones.type[0] == params->default_cone_type &&
              working->affine_cones.start_idx[0] == 0 && working->affine_cones.v_dim[0] == 1,
              "the affine cone has the requested type");
        check(working->cones.type[0] == CONE_ROTATED_SOC && working->cones.v_dim[0] == 1 &&
              working->cones.start_idx[0] == 0 && working->cones.type[1] == CONE_POWER &&
              working->cones.start_idx[1] == 3 && working->cones.power_alpha[1] == 0.3 && working->cones.is_fixed[3],
              "QCQP preserves original cone types, indices, power alpha and fixed coordinates");
        const int permutation[] = {1, 0, 2, 3, 4, 5};
        for (int i = 0; i < N; ++i)
            check(working->primal_start[i] == x[permutation[i]], "QCQP preserves and permutes original warm start");

        /* (x0, sqrt(2), (4 - a'x) / sqrt(8)) with x0 = 2 and the multiplier 0.125 */
        const double root = sqrt(0.5);
        const double offset[] = {0, standard ? 0 : 2 * root, standard ? 2 : 2 * root};
        const double dual[] = {-0.5, standard ? 0 : 0.5 * root, standard ? 0.5 : 0.5 * root};
        const CsrComponent *matrix = working->constraint_matrix;
        for (int i = 0; i < M; ++i)
        {
            check_value(working->affine_cone_offset[i], offset[i], 1e-15, "offset of the affine cone");
            check_value(working->dual_start[i], dual[i], 1e-15, "dual start of the affine cone");
            check(isinf(working->constraint_lower_bound[i]) && isinf(working->constraint_upper_bound[i]),
                  "rows of the affine cone have no other bounds");
        }
        check(matrix->row_ptr[1] == 1 && matrix->col_ind[0] == 1, "the row of x0 follows the PSD2 column swap");
        check_value(matrix->val[0], 1, 1e-15, "the largest coefficient is 1");
        check(matrix->row_ptr[2] - matrix->row_ptr[1] == (linear && standard) &&
              matrix->row_ptr[3] - matrix->row_ptr[2] == linear, "rows that hold the linear part");
        if (linear)
            check_value(matrix->val[matrix->row_ptr[2]], standard ? -0.0625 : -0.125 * root, 1e-15, "the linear part");

        pdhcg_result_t result = {.num_variables = N, .num_constraints = M};
        result.primal_solution = malloc(N * sizeof(double));
        result.reduced_cost = malloc(N * sizeof(double));
        result.dual_solution = malloc(M * sizeof(double));
        for (int i = 0; i < N; ++i)
        {
            result.primal_solution[i] = 10 + permutation[i];
            result.reduced_cost[i] = 20 + permutation[i];
        }
        result.dual_solution[0] = -99;
        result.dual_solution[1] = 10;
        result.dual_solution[2] = 30;
        postprocess_conic_solution(&result, reformulated);
        restore_qcqp_result(&result, original, reformulated);
        check(result.num_variables == N && result.num_constraints == 1, "QCQP postprocessing restores the rows");
        check_value(result.dual_solution[0], standard ? -10 : -15 * root, 1e-13, "multiplier of the quadratic row");
        for (int i = 0; i < N; ++i)
            check(result.primal_solution[i] == 10 + i && result.reduced_cost[i] == 20 + i,
                  "QCQP postprocessing also restores original PSD coordinates");
        free(result.primal_solution);
        free(result.reduced_cost);
        free(result.dual_solution);
    }
    free_preprocessed_conic_problem(working, reformulated);
    qp_problem_free(reformulated);
    check(original->num_variables == N && original->num_constraints == 1 && original->cones.num_cones == 2 &&
          original->cones.type[0] == CONE_PSD && original->cones.is_fixed[3] &&
          original->primal_start[0] == x[0] && original->dual_start[0] == y,
          "QCQP preprocessing does not mutate the source");
    check(original->num_quadratic_constraints == 1 && original->quadratic_constraint_offsets[1] == 1 &&
          original->quadratic_constraint_rows[0] == 0 && original->quadratic_constraint_cols[0] == 0 &&
          original->quadratic_constraint_values[0] == 1,
          "QCQP preprocessing keeps the source quadratic constraint");
    qp_problem_free(original);
}

static void check_psd2_solve(pdhg_parameters_t *params, int affine)
{
    const double sqrt2 = sqrt(2.0), sqrt5 = sqrt(5.0);
    const int permutation[] = {1, 0, 2};
    double identity[] = {1, 0, 0, 0, 1, 0, 0, 0, 1};
    double swapped[] = {0, 1, 0, 1, 0, 0, 0, 0, 1};
    double target[] = {2, 2 * sqrt2, 0}, offset[] = {0.2, -0.3, 0.1};
    double projected[] = {1 + 3 / sqrt5, sqrt2 * (1 + 1 / sqrt5), 2 / sqrt5};
    double c[3], reference_c[3], reference_g[3];
    for (int i = 0; i < 3; ++i)
        c[i] = -target[i] + (affine ? offset[i] : 0);
    for (int i = 0; i < 3; ++i)
    {
        reference_c[i] = c[affine ? i : permutation[i]];
        reference_g[i] = offset[permutation[i]];
    }
    matrix_desc_t Q = {.m = 3, .n = 3, .fmt = matrix_dense, .data.dense.A = identity};
    matrix_desc_t F = Q, reference_F = Q;
    reference_F.data.dense.A = swapped;
    cone_spec_t psd = {.type = CONE_PSD, .start_idx = 0, .v_dim = 2};
    cone_spec_t rsoc = {.type = CONE_ROTATED_SOC, .start_idx = 0, .v_dim = 1};
    qp_problem_t *original = create_qp_problem(c, &Q, NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL,
        affine ? 0 : 1, affine ? NULL : &psd, affine ? &F : NULL, affine ? offset : NULL,
        affine ? 1 : 0, affine ? &psd : NULL);
    qp_problem_t *reference = create_qp_problem(reference_c, &Q, NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL,
        affine ? 0 : 1, affine ? NULL : &rsoc, affine ? &reference_F : NULL, affine ? reference_g : NULL,
        affine ? 1 : 0, affine ? &rsoc : NULL);
    check(original && reference, "create analytic PSD2 and explicit RSOC fixtures");
    if (!original || !reference)
        goto cleanup;
    /* B = [[2,2],[2,0]] has eigenvalues 1 +/- sqrt(5); retain its positive eigenpair. */
    for (int repeat = 0; repeat < 3; ++repeat)
    {
        const qp_problem_t *problem = repeat == 2 ? reference : original;
        pdhcg_result_t *result = solve_qp_problem(problem, params);
        check(result && result->termination_reason == TERMINATION_REASON_OPTIMAL,
              "PSD2 and explicit RSOC solve to optimality");
        if (result)
        {
            check(result->num_variables == 3 && result->num_constraints == (affine ? 3 : 0),
                  "solve returns original dimensions");
            for (int i = 0; i < 3; ++i)
            {
                int slot = repeat == 2 && !affine ? permutation[i] : i;
                check_value(result->primal_solution[slot], projected[i] - (affine ? offset[i] : 0), 3e-5,
                            "PSD2 solution agrees with the independent spectral projection");
                check_value(result->reduced_cost[slot], affine ? 0 : projected[i] - target[i], 3e-5,
                            "reduced cost is the multiplier of the cone, and zero for a free variable");
                if (affine)
                    check_value(result->dual_solution[repeat == 2 ? permutation[i] : i],
                                projected[i] - target[i], 3e-5,
                                "affine PSD2 dual returns in original svec order");
            }
            pdhcg_result_free(result);
        }
        check((affine ? original->affine_cones.type[0] : original->cones.type[0]) == CONE_PSD &&
              original->objective_vector[0] == c[0], "repeated solves retain the original PSD representation");
    }
cleanup:
    qp_problem_free(original);
    qp_problem_free(reference);
}

int main(void)
{
    pdhg_parameters_t params;
    set_default_parameters(&params);
    params.verbose = 0;
    params.presolve = false;
    params.default_cone_type = CONE_ROTATED_SOC;
    params.termination_criteria.eps_optimal_relative = 1e-8;
    params.termination_criteria.eps_feasible_relative = 1e-8;
    params.termination_criteria.iteration_limit = 10000;
    params.termination_criteria.time_sec_limit = 20;
    params.termination_evaluation_frequency = 20;
    check_scalar_and_noop();
    check_empty_scalar_psd_bounds(&params);
    check_permutations();
    check_qcqp_retains_cones(&params, 0);
    check_qcqp_retains_cones(&params, 1);
    params.default_cone_type = CONE_STANDARD_SOC;
    check_qcqp_retains_cones(&params, 0);
    check_qcqp_retains_cones(&params, 1);
    check_psd2_solve(&params, 0);
    check_psd2_solve(&params, 1);
    printf("conic preprocessing: %s\n", failures ? "FAIL" : "PASS");
    return failures ? EXIT_FAILURE : EXIT_SUCCESS;
}
