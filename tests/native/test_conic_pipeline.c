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
#include "solver.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* Test-owned presolve symbols replace the optional adapter in the private
   backend archive, so the solve/postsolve ordering is tested in every build. */
static int failures, presolve_calls, postsolve_calls, release_calls;
static int reduced_order, reduced_affine, with_qcqp, solved_in_presolve;
static pdhcg_postsolve_status_t postsolve_outcome;
static double recovery_error;

static void check(int condition, const char *message)
{
    if (!condition)
    {
        fprintf(stderr, "FAIL: %s\n", message);
        ++failures;
    }
}

static double expected(int coordinate)
{
    if (reduced_order == 1)
        return 0;
    /* Positive eigenpart of [[2,2],[2,0]], in the presolver's svec order. */
    const double answer[] = {1 + 3 / sqrt(5.0), sqrt(2.0) * (1 + 1 / sqrt(5.0)), 2 / sqrt(5.0)};
    return answer[coordinate];
}

static void check_value(double actual, double wanted, const char *message)
{
    check(isfinite(actual) && fabs(actual - wanted) <= 3e-5 * (1 + fabs(wanted)), message);
}

int pdhcg_presolve_available(void)
{
    return 1;
}

const char *pdhcg_presolve_version(void)
{
    return "test conic presolver";
}

const char *pdhcg_get_presolve_status_str(int status)
{
    (void)status;
    return "REDUCED";
}

pdhcg_presolve_info_t *pdhcg_presolve(const qp_problem_t *original, const pdhg_parameters_t *params)
{
    (void)params;
    ++presolve_calls;
    check(original->num_quadratic_constraints == 0, "QCQP is reformulated before presolve");
    check(original->cones.num_cones == (with_qcqp ? 2 : 1) &&
          original->cones.type[0] == CONE_PSD && original->cones.v_dim[0] == (solved_in_presolve ? 2 : 3),
          "presolve receives the original PSD representation");
    if (with_qcqp)
        check(original->num_variables == 9 && original->num_constraints == 4 &&
              original->cones.type[1] == CONE_ROTATED_SOC && original->cones.start_idx[1] == 6,
              "presolve receives appended QCQP variables and cone metadata");
    pdhcg_presolve_info_t *info = calloc(1, sizeof(*info));
    info->presolve_status = PDHCG_PRESOLVE_STATUS_REDUCED;
    info->problem_solved_during_presolve = solved_in_presolve != 0;
    if (solved_in_presolve)
        return info;

    /* Eliminating zero rows/columns of a PSD3 face leaves PSD1 or PSD2.
       The affine variant represents the same reduced matrix as I*x in PSD2. */
    double identity[] = {1, 0, 0, 0, 1, 0, 0, 0, 1};
    double c[] = {-2, -2 * sqrt(2.0), 0};
    int n = reduced_order == 1 ? 1 : 3;
    if (n == 1)
        c[0] = 1;
    matrix_desc_t Q = {.m = n, .n = n, .fmt = matrix_dense, .data.dense.A = identity};
    cone_spec_t cone = {.type = CONE_PSD, .start_idx = 0, .v_dim = reduced_order};
    info->reduced_problem = create_qp_problem(c, &Q, NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL,
        reduced_affine ? 0 : 1, reduced_affine ? NULL : &cone,
        reduced_affine ? &Q : NULL, NULL, reduced_affine ? 1 : 0, reduced_affine ? &cone : NULL);
    check(info->reduced_problem != NULL, "construct reduced PSD problem");
    return info;
}

pdhcg_result_t *pdhcg_create_result_from_presolve(const pdhcg_presolve_info_t *info,
                                                const qp_problem_t *original)
{
    check(solved_in_presolve && info->problem_solved_during_presolve,
          "early result is requested only after presolve solves the problem");
    pdhcg_result_t *result = calloc(1, sizeof(*result));
    result->num_variables = original->num_variables;
    result->num_constraints = original->num_constraints;
    result->termination_reason = TERMINATION_REASON_OPTIMAL;
    result->primal_solution = calloc((size_t)result->num_variables, sizeof(double));
    result->reduced_cost = calloc((size_t)result->num_variables, sizeof(double));
    for (int i = 0; i < 3; ++i)
        result->primal_solution[i] = expected(i);
    return result;
}

pdhcg_postsolve_status_t pdhcg_postsolve_detailed(const pdhcg_presolve_info_t *info,
                                                  pdhcg_result_t *result,
                                                  const qp_problem_t *original)
{
    ++postsolve_calls;
    int n = reduced_order == 1 ? 1 : 3;
    int m = reduced_affine ? n : 0;
    check(result->num_variables == n && result->num_constraints == m,
          "postsolve receives reduced dimensions without the solver's dummy row");
    check(info->reduced_problem->cones.num_cones + info->reduced_problem->affine_cones.num_cones == 1,
          "normalization does not remove the presolver's own cone metadata");
    const cone_blocks_t *cones = reduced_affine ? &info->reduced_problem->affine_cones : &info->reduced_problem->cones;
    check(cones->type[0] == CONE_PSD && cones->v_dim[0] == reduced_order,
          "postsolve still owns its original reduced PSD layout");
    for (int i = 0; i < n; ++i)
    {
        check_value(result->primal_solution[i], expected(i), "postsolve receives restored reduced primal coordinates");
        if (reduced_affine)
        {
            const double target[] = {2, 2 * sqrt(2.0), 0};
            check_value(result->dual_solution[i], expected(i) - target[i],
                        "postsolve receives restored reduced affine dual coordinates");
        }
    }
    if (postsolve_outcome == PDHCG_POSTSOLVE_FAILED)
        return PDHCG_POSTSOLVE_FAILED;

    double *x = calloc((size_t)original->num_variables, sizeof(double));
    double *y = calloc((size_t)original->num_constraints, sizeof(double));
    double *rc = calloc((size_t)original->num_variables, sizeof(double));
    for (int i = 0; i < n; ++i)
        x[(n == 1 ? 5 : 3) + i] = result->primal_solution[i] + recovery_error;
    if (with_qcqp)
    {
        x[6] = sqrt(2.0) * x[5];
        x[7] = 100;
        x[8] = 1;
    }
    free(result->primal_solution);
    free(result->dual_solution);
    free(result->reduced_cost);
    result->primal_solution = x;
    result->dual_solution = y;
    result->reduced_cost = rc;
    result->num_variables = original->num_variables;
    result->num_constraints = original->num_constraints;
    return postsolve_outcome; /* With PRIMAL_ONLY the zero duals above are only a start. */
}

int pdhcg_postsolve(const pdhcg_presolve_info_t *info, pdhcg_result_t *result, const qp_problem_t *original)
{
    return pdhcg_postsolve_detailed(info, result, original) == PDHCG_POSTSOLVE_OK;
}

void pdhcg_presolve_info_free(pdhcg_presolve_info_t *info)
{
    if (!info)
        return;
    ++release_calls;
    qp_problem_free(info->reduced_problem);
    free(info);
}

static void check_pipeline(int order, int affine, int qcqp, int early, pdhcg_postsolve_status_t outcome)
{
    postsolve_outcome = outcome;
    reduced_order = order;
    reduced_affine = affine;
    with_qcqp = qcqp;
    solved_in_presolve = early;
    presolve_calls = postsolve_calls = release_calls = 0;
    int n = early ? 3 : 6;
    int m = early ? 0 : (order == 1 || qcqp ? 2 : 1);
    double q[36] = {0}, a[12] = {0}, c[6] = {0};
    double lower[] = {0, 0}, upper[] = {0, 0};
    for (int i = 0; i < n; ++i)
        q[i * n + i] = 1;
    if (order == 1)
        c[5] = 1;
    else
    {
        c[early ? 0 : 3] = -2;
        c[early ? 1 : 4] = -2 * sqrt(2.0);
    }
    a[0] = 1; /* X00 = 0 forces the first PSD row/column to vanish. */
    if (order == 1)
        a[n + 3] = 1; /* X11 = 0 leaves only the scalar X22. */
    if (qcqp)
    {
        lower[1] = -INFINITY;
        upper[1] = 100; /* Redundant X22^2 <= 100, eliminated by the test presolver. */
    }
    matrix_desc_t Q = {.m = n, .n = n, .fmt = matrix_dense, .data.dense.A = q};
    matrix_desc_t A = {.m = m, .n = n, .fmt = matrix_dense, .data.dense.A = a};
    cone_spec_t cone = {.type = CONE_PSD, .start_idx = 0, .v_dim = early ? 2 : 3};
    qp_problem_t *original = create_qp_problem(c, &Q, NULL, NULL, m ? &A : NULL, lower, upper,
                                               NULL, NULL, NULL, 1, &cone, NULL, NULL, 0, NULL);
    check(original != NULL, "create PSD face fixture");
    if (!original)
        return;
    if (qcqp)
    {
        original->num_quadratic_constraints = 1;
        original->quadratic_constraint_row_indices = malloc(sizeof(int));
        original->quadratic_constraint_row_indices[0] = 1;
        original->quadratic_constraint_offsets = malloc(2 * sizeof(int));
        original->quadratic_constraint_offsets[0] = 0;
        original->quadratic_constraint_offsets[1] = 1;
        original->quadratic_constraint_rows = malloc(sizeof(int));
        original->quadratic_constraint_rows[0] = 5;
        original->quadratic_constraint_cols = malloc(sizeof(int));
        original->quadratic_constraint_cols[0] = 5;
        original->quadratic_constraint_values = malloc(sizeof(double));
        original->quadratic_constraint_values[0] = 1;
    }
    pdhg_parameters_t params;
    set_default_parameters(&params);
    params.verbose = 0;
    params.presolve = true;
    params.default_cone_type = CONE_ROTATED_SOC;
    params.termination_evaluation_frequency = 20;
    params.termination_criteria.iteration_limit = 10000;
    params.termination_criteria.time_sec_limit = 20;
    params.termination_criteria.eps_optimal_relative = 1e-8;
    params.termination_criteria.eps_feasible_relative = 1e-8;
    pdhcg_result_t *result = solve_qp_problem(original, &params);
    check(presolve_calls == 1 && postsolve_calls == !early && release_calls == 1,
          "pipeline calls presolve, postsolve and cleanup exactly as required");
    if (outcome == PDHCG_POSTSOLVE_FAILED)
        check(result == NULL, "failed postsolve does not return a reduced-space result");
    else
        check(result && result->termination_reason == TERMINATION_REASON_OPTIMAL,
              "reduced PSD solve reaches optimality");
    if (result)
    {
        check(result->num_variables == n && result->num_constraints == m,
              "final result returns original dimensions after postsolve and QCQP restoration");
        for (int i = 0; i < n; ++i)
        {
            int first = early ? 0 : (order == 1 ? 5 : 3);
            double wanted = i < first ? 0 : expected(i - first) + (outcome == PDHCG_POSTSOLVE_OK ? recovery_error : 0);
            check_value(result->primal_solution[i], wanted, "final solution uses original PSD coordinates");
        }
        pdhcg_result_free(result);
    }
    check(original->num_variables == n && original->cones.type[0] == CONE_PSD &&
          original->cones.v_dim[0] == (early ? 2 : 3) && original->num_quadratic_constraints == qcqp,
          "pipeline leaves the user model unchanged");
    qp_problem_free(original);
}

int main(void)
{
    check_pipeline(1, 0, 0, 0, PDHCG_POSTSOLVE_OK);
    check_pipeline(2, 0, 0, 0, PDHCG_POSTSOLVE_OK);
    check_pipeline(2, 1, 0, 0, PDHCG_POSTSOLVE_OK);
    check_pipeline(2, 0, 1, 0, PDHCG_POSTSOLVE_OK);
    check_pipeline(2, 0, 0, 1, PDHCG_POSTSOLVE_OK);
    check_pipeline(2, 0, 0, 0, PDHCG_POSTSOLVE_PRIMAL_ONLY);
    check_pipeline(2, 0, 0, 0, PDHCG_POSTSOLVE_FAILED);
    /* A solution is returned as it is recovered. Without its dual part it is a start for the original problem. */
    recovery_error = 1e-2;
    check_pipeline(2, 0, 0, 0, PDHCG_POSTSOLVE_OK);
    check_pipeline(2, 0, 0, 0, PDHCG_POSTSOLVE_PRIMAL_ONLY);
    printf("conic presolve pipeline: %s\n", failures ? "FAIL" : "PASS");
    return failures ? EXIT_FAILURE : EXIT_SUCCESS;
}
