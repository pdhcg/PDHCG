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

#include "device_fused.h"
#include "cone_dispatch.h"
#include "pdhg_core_op.h"
#include "preprocess.h"
#include "solver_state.h"

#include <float.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum { VARIABLES = 129, CONSTRAINTS = 67 };

static int failures;

static void check(int condition, const char *message)
{
    if (!condition)
    {
        fprintf(stderr, "FAIL: %s\n", message);
        ++failures;
    }
}

static void upload(double *device, const double *host, int count)
{
    DEVICE_CHECK(pdhcg_device_copy(device, host, (size_t)count * sizeof(double), PDHCG_COPY_HOST_TO_DEVICE));
}

static void download(double *host, const double *device, int count)
{
    DEVICE_CHECK(pdhcg_device_copy(host, device, (size_t)count * sizeof(double), PDHCG_COPY_DEVICE_TO_HOST));
}

static void check_vector(const char *name, const double *device, const double *expected, int count)
{
    if (count == 0)
        return;
    double *actual = safe_malloc((size_t)count * sizeof(double));
    download(actual, device, count);
    for (int i = 0; i < count; ++i)
    {
        if (!isfinite(actual[i]) || fabs(actual[i] - expected[i]) > 2e-10 * (1.0 + fabs(expected[i])))
        {
            fprintf(stderr, "FAIL: %s[%d] = %.17g, expected %.17g\n", name, i, actual[i], expected[i]);
            ++failures;
            break;
        }
    }
    free(actual);
}

static void parameters_without_scaling(pdhg_parameters_t *params)
{
    set_default_parameters(params);
    params->verbose = 0;
    params->presolve = false;
    params->non_diagonal_quadratic_mode = NON_DIAGONAL_QUADRATIC_SPLIT;
    params->l_inf_ruiz_iterations = 0;
    params->curtis_reid_iterations = 0;
    params->has_pock_chambolle_alpha = false;
    params->bound_objective_rescaling = false;
    params->sv_max_iter = 100;
    params->sv_tol = 1e-6;
}

/* q_kind 0: diagonal, 1: convex tridiagonal, 2: nonconvex tridiagonal. */
static qp_problem_t *make_box_problem(bool dense, int q_kind)
{
    int q_row[VARIABLES + 1], q_col[3 * VARIABLES];
    double q_val[3 * VARIABLES];
    int a_row[CONSTRAINTS + 1], a_col[VARIABLES + 33 * CONSTRAINTS];
    double a_val[VARIABLES + 33 * CONSTRAINTS];
    double c[VARIABLES], lower[VARIABLES], upper[VARIABLES], x[VARIABLES];
    double row_lower[CONSTRAINTS], row_upper[CONSTRAINTS], y[CONSTRAINTS];
    int q_nnz = 0, a_nnz = 0;

    /* For diagonal Q the direct update's exact prox divides by 1 + tau q_ii. */
    for (int i = 0; i < VARIABLES; ++i)
    {
        q_row[i] = q_nnz;
        for (int j = i - 1; j <= i + 1; ++j)
        {
            if (j < 0 || j >= VARIABLES || (q_kind == 0 && j != i))
                continue;
            q_col[q_nnz] = j;
            if (j != i)
                q_val[q_nnz++] = -0.6;
            else
                q_val[q_nnz++] = q_kind == 2 && i % 9 == 4 ? -1.5 : 4.0 + 0.125 * (i % 3);
        }
        c[i] = 0.04 * (i % 11 - 5);
        lower[i] = i % 7 == 0 ? -INFINITY : -0.8;
        upper[i] = i % 5 == 0 ? INFINITY : 1.1;
        x[i] = 0.05 * (i % 13 - 6);
    }
    q_row[VARIABLES] = q_nnz;

    for (int i = 0; i < CONSTRAINTS; ++i)
    {
        a_row[i] = a_nnz;
        for (int j = 0; j < VARIABLES; ++j)
        {
            double value = 0.0;
            if (i == 0)
                value = 0.02 * (j % 9 - 4);
            else if (i != 1)
            {
                if (dense)
                {
                    /* Keep entries small while varying the row lengths
                       exercised by cuSPARSE across the two matrix products. */
                    if ((j + 3 * i) % VARIABLES < 33)
                        value = 0.012 * (1 + (j + i) % 3) * ((j + i) % 2 ? -1.0 : 1.0);
                }
                else
                {
                    if (j == (3 * i) % VARIABLES)
                        value += 0.4;
                    if (j == (7 * i + 9) % VARIABLES)
                        value -= 0.7;
                }
            }
            if (value != 0.0)
            {
                a_col[a_nnz] = j;
                a_val[a_nnz++] = value;
            }
        }
        row_lower[i] = i % 4 < 2 ? -INFINITY : -0.5;
        row_upper[i] = i % 4 == 1 || i % 4 == 3 ? INFINITY : 0.7;
        y[i] = 0.03 * (i % 7 - 3);
    }
    a_row[CONSTRAINTS] = a_nnz;

    matrix_desc_t Q = {.m = VARIABLES, .n = VARIABLES, .fmt = matrix_csr};
    Q.data.csr.nnz = q_nnz;
    Q.data.csr.row_ptr = q_row;
    Q.data.csr.col_ind = q_col;
    Q.data.csr.vals = q_val;
    matrix_desc_t A = {.m = CONSTRAINTS, .n = VARIABLES, .fmt = matrix_csr};
    A.data.csr.nnz = a_nnz;
    A.data.csr.row_ptr = a_row;
    A.data.csr.col_ind = a_col;
    A.data.csr.vals = a_val;
    qp_problem_t *problem = create_qp_problem(c, &Q, NULL, NULL, &A, row_lower, row_upper,
                                             lower, upper, NULL, 0, NULL, NULL, NULL, 0, NULL);
    if (problem)
    {
        set_start_values(problem, x, y);
        for (int i = 0; i < CONSTRAINTS; ++i)
            problem->affine_cone_offset[i] = 0.02 * (i % 5 - 2);
    }
    return problem;
}

static pdhg_solver_state_t *make_state(qp_problem_t *problem, const pdhg_parameters_t *params)
{
    qp_problem_t *device_problem = convert_problem_to_device(problem, NULL);
    pdhg_solver_state_t *state = initialize_solver_state(params, problem, device_problem, NULL);
    free_device_problem(device_problem);
    quad_obj_type_t quadratic = state->quadratic_objective_term->quad_obj_type;
    inner_solver_mode_t expected = quadratic == PDHCG_NON_Q ||
        (quadratic == PDHCG_DIAG_Q && !state->cones.psd) ? INNER_SOLVER_DIRECT : INNER_SOLVER_SPLIT;
    check(state->inner_solver->mode == expected, "inner solver selects the expected primal update");
    check((state->inner_solver->fused_context != NULL) == (strcmp(pdhcg_device_name(), "cuda") == 0),
          "the device's fused context exists for direct and split updates on CUDA");
    if (strcmp(pdhcg_device_name(), "cuda") == 0)
        check((uintptr_t)state->current_primal_solution % 16 == 0 &&
              (state->num_constraints == 0 || (uintptr_t)state->current_dual_solution % 16 == 0) &&
              (uintptr_t)state->current_lifted_solution % 16 == 0,
              "CUDA primal, dual and lifted SpMV inputs are 16-byte aligned, including odd variable counts");
    check((state->current_lifted_solution != NULL) == (quadratic != PDHCG_NON_Q),
          "a quadratic objective reserves w after y in the iterate storage");
    if (state->inner_solver->mode == INNER_SOLVER_SPLIT)
        check(state->inner_solver->split->shared_w &&
                  state->inner_solver->split->current_w == state->current_lifted_solution,
              "the split's w is the reserved slot");
    state->step_size = 0.13;
    state->primal_weight = 1.3;
    state->quadratic_objective_term->norm = 6.0;
    state->quadratic_objective_term->nonconvexity = 1.0;
    state->inner_count = 3;
    /* Ordinary device steps leave candidate storage to the evaluation step. */
    state->total_count = 1;
    state->is_this_major_iteration = false;
    sync_step_sizes_to_device(state);
    return state;
}

static void expected_first_step(const qp_problem_t *problem,
                                const pdhg_solver_state_t *state,
                                double rho,
                                double *next_x,
                                double *next_y,
                                double *reflected_x,
                                double *reflected_y)
{
    int n = problem->num_variables, m = problem->num_constraints;
    size_t primal_bytes = (size_t)(n > 0 ? n : 1) * sizeof(double);
    size_t dual_bytes = (size_t)(m > 0 ? m : 1) * sizeof(double);
    double *x = safe_malloc(primal_bytes), *x0 = safe_malloc(primal_bytes);
    double *y = safe_malloc(dual_bytes), *y0 = safe_malloc(dual_bytes);
    double *gradient = safe_malloc(primal_bytes);
    download(x, state->current_primal_solution, n);
    download(y, state->current_dual_solution, m);
    download(x0, state->initial_primal_solution, n);
    download(y0, state->initial_dual_solution, m);
    const CsrComponent *Q = problem->objective_sparse_matrix;
    const CsrComponent *A = problem->constraint_matrix;
    bool direct = state->inner_solver->mode == INNER_SOLVER_DIRECT;
    for (int i = 0; i < n; ++i)
    {
        gradient[i] = problem->objective_vector[i];
        if (!direct && Q)
            for (int k = Q->row_ptr[i]; k < Q->row_ptr[i + 1]; ++k)
                gradient[i] += Q->val[k] * x[Q->col_ind[k]];
    }
    for (int i = 0; i < m; ++i)
        for (int k = A->row_ptr[i]; k < A->row_ptr[i + 1]; ++k)
            gradient[A->col_ind[k]] -= A->val[k] * y[i];
    /* The solver inflates the estimated spectral norm by its 0.998 safety factor. */
    double alpha = direct ? state->step_size / state->primal_weight :
        1.0 / (state->quadratic_objective_term->norm / 0.998 + state->primal_weight / state->step_size);
    double sigma = state->step_size * state->primal_weight;
    double weight = (double)(state->inner_count + 1) / (state->inner_count + 2);
    for (int i = 0; i < n; ++i)
    {
        double diagonal = 0.0;
        if (direct && Q)
            for (int k = Q->row_ptr[i]; k < Q->row_ptr[i + 1]; ++k)
                if (Q->col_ind[k] == i)
                    diagonal += Q->val[k];
        double point = (x[i] - alpha * gradient[i]) / (1.0 + alpha * diagonal);
        double candidate = fmax(problem->variable_lower_bound[i],
                                fmin(point, problem->variable_upper_bound[i]));
        reflected_x[i] = 2.0 * candidate - x[i];
        next_x[i] = weight * (rho * reflected_x[i] + (1.0 - rho) * x[i]) + (1.0 - weight) * x0[i];
    }
    for (int i = 0; i < m; ++i)
    {
        double value = problem->affine_cone_offset[i];
        for (int k = A->row_ptr[i]; k < A->row_ptr[i + 1]; ++k)
            value += A->val[k] * reflected_x[A->col_ind[k]];
        double projection = fmax(problem->constraint_lower_bound[i],
                                 fmin(value - y[i] / sigma, problem->constraint_upper_bound[i]));
        double candidate = y[i] - sigma * value + sigma * projection;
        reflected_y[i] = 2.0 * candidate - y[i];
        next_y[i] = weight * (rho * reflected_y[i] + (1.0 - rho) * y[i]) + (1.0 - weight) * y0[i];
    }
    free(x);
    free(x0);
    free(y);
    free(y0);
    free(gradient);
}

static void compare_states(const pdhg_solver_state_t *actual, const pdhg_solver_state_t *reference)
{
    int n = reference->num_variables, m = reference->num_constraints;
    int count = n > m ? n : m;
    if (count == 0)
        return;
    double *values = safe_malloc((size_t)count * sizeof(double));
    download(values, reference->current_primal_solution, n);
    check_vector("current primal", actual->current_primal_solution, values, n);
    download(values, reference->reflected_primal_solution, n);
    check_vector("reflected primal", actual->reflected_primal_solution, values, n);
    download(values, reference->current_dual_solution, m);
    check_vector("current dual", actual->current_dual_solution, values, m);
    download(values, reference->reflected_dual_solution, m);
    check_vector("reflected dual", actual->reflected_dual_solution, values, m);
    const split_context_t *split =
        reference->inner_solver->mode == INNER_SOLVER_SPLIT ? reference->inner_solver->split : NULL;
    if (split && split->lifted)
    {
        const split_context_t *other = actual->inner_solver->split;
        download(values, split->current_w, n);
        check_vector("current w", other->current_w, values, n);
        download(values, split->reflected_w, n);
        check_vector("reflected w", other->reflected_w, values, n);
        if (reference->is_this_major_iteration)
        {
            download(values, split->pdhg_w, n);
            check_vector("w candidate", other->pdhg_w, values, n);
        }
    }
    free(values);
}

static void check_execution(bool dense, int evaluation_frequency)
{
    qp_problem_t *problem = make_box_problem(dense, 0);
    check(problem != NULL, "box problem construction");
    if (!problem)
        return;
    pdhg_parameters_t params;
    parameters_without_scaling(&params);
    params.termination_evaluation_frequency = evaluation_frequency;
    params.reflection_coefficient = 0.7;
    pdhg_solver_state_t *states[2];
    for (int i = 0; i < 2; ++i)
        states[i] = make_state(problem, &params);
    fused_context_t *context = states[1]->inner_solver->fused_context;
    if (strcmp(pdhcg_device_name(), "cuda") != 0)
    {
        check(context == NULL, "CPU keeps its ordinary implementation");
        printf("CUDA graph transitions (%s rows): skipped on %s\n",
                dense ? "dense" : "sparse", pdhcg_device_name());
        goto cleanup;
    }
    check(context != NULL, "CUDA execution context");
    if (!context)
        goto cleanup;

    double candidate_x[VARIABLES], candidate_y[CONSTRAINTS];
    for (int i = 0; i < VARIABLES; ++i)
        candidate_x[i] = 9.0 + 0.001 * i;
    for (int i = 0; i < CONSTRAINTS; ++i)
        candidate_y[i] = -8.0 - 0.001 * i;
    for (int i = 0; i < 2; ++i)
    {
        upload(states[i]->pdhg_primal_solution, candidate_x, VARIABLES);
        upload(states[i]->pdhg_dual_solution, candidate_y, CONSTRAINTS);
    }
    double expected_x[VARIABLES], expected_y[CONSTRAINTS], expected_rx[VARIABLES], expected_ry[CONSTRAINTS];
    expected_first_step(problem, states[0], params.reflection_coefficient,
                         expected_x, expected_y, expected_rx, expected_ry);
    const int early = check_interval(0, evaluation_frequency) - 1;
    const int batches[] = {1, 7, evaluation_frequency - 1, 3, evaluation_frequency - 1, 1, early, early};
    for (size_t batch = 0; batch < sizeof(batches) / sizeof(batches[0]); ++batch)
    {
        if (batch == 3)
        {
            for (int i = 0; i < 2; ++i)
            {
                states[i]->step_size = 0.09;
                states[i]->primal_weight = 0.6;
                states[i]->inner_count = 4;
                sync_step_sizes_to_device(states[i]);
                DEVICE_CHECK(pdhcg_device_copy(states[i]->initial_primal_solution, states[i]->current_primal_solution,
                                                VARIABLES * sizeof(double), PDHCG_COPY_DEVICE_TO_DEVICE));
                DEVICE_CHECK(pdhcg_device_copy(states[i]->initial_dual_solution, states[i]->current_dual_solution,
                                                CONSTRAINTS * sizeof(double), PDHCG_COPY_DEVICE_TO_DEVICE));
            }
        }
        for (int i = 0; i < batches[batch]; ++i)
        {
            states[0]->is_this_major_iteration = i == batches[batch] - 1;
            pdhg_update(states[0]);
            halpern_update(states[0], params.reflection_coefficient);
            ++states[0]->inner_count;
        }
        void *graph = context->graph;
        pdhcg_device_fused_execute(states[1], &params, batches[batch]);
        if (batches[batch] == evaluation_frequency - 1)
            check(context->graph != NULL, "evaluation-period batch uses a CUDA graph");
        if (batches[batch] == early)
            check(context->early_graph != NULL, "early batch uses its own CUDA graph");
        if (graph)
            check(context->graph == graph, "execution retains the same CUDA graph");
        else if (batches[batch] < evaluation_frequency - 1)
            check(context->graph == NULL, "partial batch does not create a CUDA graph");
        states[1]->inner_count += batches[batch];
        compare_states(states[1], states[0]);
        download(candidate_x, states[0]->pdhg_primal_solution, VARIABLES);
        download(candidate_y, states[0]->pdhg_dual_solution, CONSTRAINTS);
        check_vector("final primal candidate", states[1]->pdhg_primal_solution, candidate_x, VARIABLES);
        check_vector("final dual candidate", states[1]->pdhg_dual_solution, candidate_y, CONSTRAINTS);
        if (batch == 0)
        {
            for (int i = 0; i < 2; ++i)
            {
                check_vector("first-step primal oracle", states[i]->current_primal_solution, expected_x, VARIABLES);
                check_vector("first-step dual oracle", states[i]->current_dual_solution, expected_y, CONSTRAINTS);
                check_vector("first-step primal reflection", states[i]->reflected_primal_solution, expected_rx, VARIABLES);
                check_vector("first-step dual reflection", states[i]->reflected_dual_solution, expected_ry, CONSTRAINTS);
            }
        }
    }
cleanup:
    for (int i = 0; i < 2; ++i)
        pdhg_solver_state_free(states[i]);
    qp_problem_free(problem);
}

static void check_fixed_point_after_halpern(void)
{
    qp_problem_t *problem = make_box_problem(false, 0);
    check(problem != NULL, "fixed-point problem construction");
    if (!problem)
        return;
    pdhg_parameters_t params;
    parameters_without_scaling(&params);
    params.reflection_coefficient = 0.7;
    pdhg_solver_state_t *state = make_state(problem, &params);
    double old_x[VARIABLES], old_y[CONSTRAINTS], dx[VARIABLES], dy[CONSTRAINTS];
    download(old_x, state->current_primal_solution, VARIABLES);
    download(old_y, state->current_dual_solution, CONSTRAINTS);
    state->fixed_point_error = -1.0;
    pdhg_iterations(state, &params, 1);
    check(state->fixed_point_error == -1.0, "iteration leaves fixed-point evaluation to the caller");

    /* Form the original reflected-minus-current direction using the saved
       pre-Halpern iterate, independently of the candidate reconstruction. */
    download(dx, state->reflected_primal_solution, VARIABLES);
    download(dy, state->reflected_dual_solution, CONSTRAINTS);
    double primal_sq = 0.0, dual_sq = 0.0, cross = 0.0;
    for (int i = 0; i < VARIABLES; ++i)
    {
        dx[i] -= old_x[i];
        primal_sq += dx[i] * dx[i];
    }
    for (int i = 0; i < CONSTRAINTS; ++i)
    {
        dy[i] -= old_y[i];
        dual_sq += dy[i] * dy[i];
    }
    const CsrComponent *A = problem->constraint_matrix;
    for (int i = 0; i < CONSTRAINTS; ++i)
        for (int k = A->row_ptr[i]; k < A->row_ptr[i + 1]; ++k)
            cross += dy[i] * A->val[k] * dx[A->col_ind[k]];
    double expected = sqrt(fmax(0.0,
        state->primal_weight * primal_sq + dual_sq / state->primal_weight + 2.0 * state->step_size * cross));

    compute_fixed_point_error(state);
    check_vector("post-Halpern primal direction", state->delta_primal_solution, dx, VARIABLES);
    check_vector("post-Halpern dual direction", state->delta_dual_solution, dy, CONSTRAINTS);
    check(expected > 0.0 && isfinite(state->fixed_point_error) &&
          fabs(state->fixed_point_error - expected) <= 2e-10 * (1.0 + expected),
          "post-Halpern fixed-point metric preserves its original scale");
    pdhg_solver_state_free(state);
    qp_problem_free(problem);
}

static void check_iteration_batches(bool dense, int evaluation_frequency)
{
    qp_problem_t *problem = make_box_problem(dense, 0);
    check(problem != NULL, "batch problem construction");
    if (!problem)
        return;
    pdhg_parameters_t params;
    parameters_without_scaling(&params);
    params.termination_evaluation_frequency = evaluation_frequency;
    params.reflection_coefficient = 0.7;
    pdhg_solver_state_t *reference = make_state(problem, &params);
    pdhg_solver_state_t *actual = make_state(problem, &params);
    /* Keep the reference on ordinary steps while testing the shared entry point. */
    fused_context_t *reference_context = reference->inner_solver->fused_context;
    reference->inner_solver->fused_context = NULL;
    check(strcmp(pdhcg_device_name(), "cuda") != 0 || actual->inner_solver->fused_context != NULL,
          "CUDA batch uses its fused graph context");
    reference->best_primal_weight = actual->best_primal_weight = 1.3;

    const int batches[] = {1, 2, 7, evaluation_frequency - 1, evaluation_frequency, evaluation_frequency, 1};
    for (size_t batch = 0; batch < sizeof(batches) / sizeof(batches[0]); ++batch)
    {
        bool restart = batch == 2 || batch == 5 || batch == 6;
        if (restart)
        {
            compute_residual(reference, params.optimality_norm);
            compute_residual(actual, params.optimality_norm);
            perform_restart(reference, &params);
            perform_restart(actual, &params);
        }
        int old_total = actual->total_count;
        int old_inner = actual->inner_count;
        int iterations = batches[batch];
        double initial_error = actual->initial_fixed_point_error;
        /* Every batch executes its first step separately, even without restart. */
        pdhg_iterations(reference, &params, 1);
        pdhg_iterations(actual, &params, 1);
        --iterations;
        if (restart || iterations == 0)
        {
            compute_fixed_point_error(reference);
            compute_fixed_point_error(actual);
        }
        if (restart)
        {
            reference->initial_fixed_point_error = reference->fixed_point_error;
            initial_error = reference->fixed_point_error;
            actual->initial_fixed_point_error = actual->fixed_point_error;
        }
        if (iterations > 0)
        {
            pdhg_iterations(reference, &params, iterations);
            compute_fixed_point_error(reference);
            pdhg_iterations(actual, &params, iterations);
            compute_fixed_point_error(actual);
        }

        compare_states(actual, reference);
        double candidate[VARIABLES];
        download(candidate, reference->pdhg_primal_solution, VARIABLES);
        check_vector("batch primal candidate", actual->pdhg_primal_solution, candidate, VARIABLES);
        download(candidate, reference->pdhg_dual_solution, CONSTRAINTS);
        check_vector("batch dual candidate", actual->pdhg_dual_solution, candidate, CONSTRAINTS);
        check(actual->total_count == old_total + batches[batch] &&
              actual->total_count == reference->total_count, "batch total iteration count");
        check(actual->inner_count == old_inner + batches[batch] &&
              actual->inner_count == reference->inner_count, "batch inner iteration count");
        check(actual->is_this_major_iteration && reference->is_this_major_iteration,
              "batch ends with evaluation data");
        check(isfinite(actual->fixed_point_error) &&
              fabs(actual->fixed_point_error - reference->fixed_point_error) <=
                  2e-10 * (1.0 + fabs(reference->fixed_point_error)), "batch fixed-point error");
        check(isfinite(actual->initial_fixed_point_error) &&
              fabs(actual->initial_fixed_point_error - initial_error) <=
                  2e-10 * (1.0 + fabs(initial_error)), "restart first-step error is retained");
    }
    pdhg_solver_state_free(actual);
    reference->inner_solver->fused_context = reference_context;
    pdhg_solver_state_free(reference);
    qp_problem_free(problem);
}

/* Fused split batches against ordinary steps, across restarts. */
static void check_split_batches(const char *name, qp_problem_t *problem, int expected_phase)
{
    check(problem != NULL, "split batch problem construction");
    if (!problem)
        return;
    int before = failures;
    pdhg_parameters_t params;
    parameters_without_scaling(&params);
    params.termination_evaluation_frequency = 17;
    params.reflection_coefficient = 0.7;
    qp_problem_t *working = preprocess_conic_problem(problem);
    check(working != NULL, "split batch preprocessing");
    if (!working)
    {
        qp_problem_free(problem);
        return;
    }
    pdhg_solver_state_t *states[2];
    for (int i = 0; i < 2; ++i)
    {
        qp_problem_t *device_problem = convert_problem_to_device(working, NULL);
        states[i] = initialize_solver_state(&params, working, device_problem, NULL);
        free_device_problem(device_problem);
        initialize_step_size_and_primal_weight(states[i], &params);
        states[i]->best_primal_weight = states[i]->primal_weight;
    }
    free_preprocessed_conic_problem(working, problem);
    pdhg_solver_state_t *reference = states[0], *actual = states[1];
    split_context_t *split = actual->inner_solver->split;
    check(actual->inner_solver->mode == INNER_SOLVER_SPLIT && split && split->lifted, "split batches lift w");
    if (!split)
        goto cleanup;
    check(split->phase == expected_phase, "split batches start in the expected phase");
    fused_context_t *reference_context = reference->inner_solver->fused_context;
    reference->inner_solver->fused_context = NULL;
    fused_context_t *context = actual->inner_solver->fused_context;
    bool cuda = strcmp(pdhcg_device_name(), "cuda") == 0;
    bool graph_expected = cuda && !actual->cones.psd && !actual->affine_cones.psd;

    const int batches[] = {1, 17, 17, 5, 17, 17};
    void *graph = NULL;
    for (size_t batch = 0; batch < sizeof(batches) / sizeof(batches[0]); ++batch)
    {
        for (int i = 0; i < 2; ++i)
        {
            if (batch == 2 || batch == 4)
            {
                compute_residual(states[i], params.optimality_norm);
                perform_restart(states[i], &params);
            }
            pdhg_iterations(states[i], &params, 1);
            if (batch == 2 || batch == 4)
            {
                compute_fixed_point_error(states[i]);
                states[i]->initial_fixed_point_error = states[i]->fixed_point_error;
            }
            if (batches[batch] > 1)
                pdhg_iterations(states[i], &params, batches[batch] - 1);
            compute_fixed_point_error(states[i]);
        }
        if (graph_expected && batches[batch] == params.termination_evaluation_frequency)
        {
            check(context && context->graph != NULL, "a full split batch runs as a CUDA graph");
            if (graph)
                check(context->graph == graph, "the split graph survives restarts and partial batches");
            graph = context ? context->graph : NULL;
        }
        compare_states(actual, reference);
        double *values = safe_malloc((size_t)(actual->num_variables > actual->num_constraints
                                                  ? actual->num_variables : actual->num_constraints) * sizeof(double));
        download(values, reference->pdhg_primal_solution, actual->num_variables);
        check_vector("split primal candidate", actual->pdhg_primal_solution, values, actual->num_variables);
        download(values, reference->pdhg_dual_solution, actual->num_constraints);
        check_vector("split dual candidate", actual->pdhg_dual_solution, values, actual->num_constraints);
        free(values);
        check(actual->inner_count == reference->inner_count && actual->total_count == reference->total_count,
              "split batch iteration counts");
        check(split->phase == reference->inner_solver->split->phase, "split batches share their phase");
        check(isfinite(actual->fixed_point_error) &&
              fabs(actual->fixed_point_error - reference->fixed_point_error) <=
                  2e-10 * (1.0 + fabs(reference->fixed_point_error)), "split batch fixed-point error");
    }
    printf("Split execution (%s): %s, %s\n", name,
           !cuda ? "CPU" : graph ? "CUDA graph" : "CUDA fused",
           failures == before ? "PASS" : "FAIL");
    reference->inner_solver->fused_context = reference_context;
cleanup:
    pdhg_solver_state_free(reference);
    pdhg_solver_state_free(actual);
    qp_problem_free(problem);
}

static void check_iteration_limits(void)
{
    const int rows[] = {0, 2, 4}, columns[] = {0, 1, 0, 1};
    const double values[] = {2.0, 1.0, 1.0, 2.0}, c[] = {-1.0, -0.5};
    matrix_desc_t Q = {.m = 2, .n = 2, .fmt = matrix_csr};
    Q.data.csr.nnz = 4;
    Q.data.csr.row_ptr = rows;
    Q.data.csr.col_ind = columns;
    Q.data.csr.vals = values;
    qp_problem_t *problem = create_qp_problem(c, &Q, NULL, NULL, NULL, NULL, NULL,
                                             NULL, NULL, NULL, 0, NULL, NULL, NULL, 0, NULL);
    check(problem != NULL, "iteration-limit problem construction");
    if (!problem)
        return;
    pdhg_parameters_t params;
    parameters_without_scaling(&params);
    params.termination_criteria.eps_optimal_relative = 1e-14;
    params.termination_criteria.eps_feasible_relative = 1e-14;
    params.termination_criteria.time_sec_limit = 20.0;
    const int cases[][2] = {{1, 0}, {200, 1}, {200, 2}, {1, 2}, {1, 3}, {2, 1}, {2, 2}, {2, 3},
                           {7, 8}, {200, 199}, {200, 200}, {200, 201}, {400, 399}, {400, 400}, {400, 401}};
    for (size_t i = 0; i < sizeof(cases) / sizeof(cases[0]); ++i)
    {
        params.termination_evaluation_frequency = cases[i][0];
        params.termination_criteria.iteration_limit = cases[i][1];
        pdhcg_result_t *result = solve_qp_problem(problem, &params);
        check(result != NULL, "iteration-limit solve returns a result");
        if (!result)
            continue;
        check(result->total_count <= cases[i][1], "evaluation batch respects iteration limit");
        if (result->termination_reason == TERMINATION_REASON_ITERATION_LIMIT)
            check(result->total_count == cases[i][1], "iteration limit is reached exactly");
        else
            check(result->termination_reason == TERMINATION_REASON_OPTIMAL,
                  "limited solve terminates optimally or at its iteration limit");
        if (cases[i][1] > 0)
            check(isfinite(result->primal_solution[0]) && fabs(result->primal_solution[0]) > 1e-10,
                  "partial batch returns a fresh candidate instead of the starting point");
        check(isfinite(result->cumulative_time_sec) && result->cumulative_time_sec >= 0.0,
              "final evaluation reports finite elapsed time");
        pdhcg_result_free(result);
    }
    qp_problem_free(problem);

    const int empty_row[] = {0, 0};
    const double linear[] = {-1.0}, lower[] = {0.0}, upper[] = {0.25};
    const double row_lower[] = {-INFINITY}, row_upper[] = {INFINITY};
    matrix_desc_t A = {.m = 1, .n = 1, .fmt = matrix_csr};
    A.data.csr.row_ptr = empty_row;
    problem = create_qp_problem(linear, NULL, NULL, NULL, &A, row_lower, row_upper,
                                 lower, upper, NULL, 0, NULL, NULL, NULL, 0, NULL);
    check(problem != NULL, "last-step optimality problem construction");
    if (!problem)
        return;
    /* Start at the primal optimum; the first LP prox computes its missing
       bound multiplier, so full optimality is first reached after one step. */
    set_start_values(problem, upper, NULL);
    params.termination_evaluation_frequency = 200;
    params.termination_criteria.iteration_limit = 1;
    pdhcg_result_t *result = solve_qp_problem(problem, &params);
    check(result && result->termination_reason == TERMINATION_REASON_OPTIMAL && result->total_count == 1 &&
          fabs(result->primal_solution[0] - 0.25) < 1e-12,
          "optimality on the last allowed step takes precedence over iteration limit");
    pdhcg_result_free(result);
    qp_problem_free(problem);
}

static void check_unconstrained_split(void)
{
    const int rows[] = {0, 2, 5, 7};
    const int columns[] = {0, 1, 0, 1, 2, 1, 2};
    const double values[] = {3.0, 0.5, 0.5, 2.0, 0.25, 0.25, 1.5};
    const double c[] = {-3.75, 0.9375, -0.25};
    const double lower[] = {-1.0, -0.5, -2.0}, upper[] = {1.0, 2.0, 2.0};
    /* At this point Qx+c=(-1,0.5,0): the first two coordinates are
       optimal at their upper/lower bounds and the third is interior. */
    const double expected[] = {1.0, -0.5, 0.25};
    matrix_desc_t Q = {.m = 3, .n = 3, .fmt = matrix_csr};
    Q.data.csr.nnz = 7;
    Q.data.csr.row_ptr = rows;
    Q.data.csr.col_ind = columns;
    Q.data.csr.vals = values;
    qp_problem_t *problem = create_qp_problem(c, &Q, NULL, NULL, NULL, NULL, NULL,
                                             lower, upper, NULL, 0, NULL, NULL, NULL, 0, NULL);
    check(problem != NULL, "unconstrained box QP construction");
    if (!problem)
        return;
    check(problem->num_constraints == 0, "box QP has no matrix constraint rows");
    pdhg_parameters_t params;
    parameters_without_scaling(&params);
    params.termination_evaluation_frequency = 100;
    params.termination_criteria.eps_optimal_relative = 1e-7;
    params.termination_criteria.eps_feasible_relative = 1e-7;
    params.termination_criteria.iteration_limit = 100000;
    params.termination_criteria.time_sec_limit = 20.0;
    pdhcg_result_t *result = solve_qp_problem(problem, &params);
    int passed = result && result->termination_reason == TERMINATION_REASON_OPTIMAL && result->total_inner_count == 0;
    if (passed)
        for (int i = 0; i < 3; ++i)
            passed &= isfinite(result->primal_solution[i]) && fabs(result->primal_solution[i] - expected[i]) < 1e-5;
    if (!passed)
        fprintf(stderr, "unconstrained split: status=%d, inner=%d\n",
                result ? (int)result->termination_reason : -1, result ? result->total_inner_count : -1);
    check(passed, "split box QP without constraint rows reaches its analytical optimum");
    pdhcg_result_free(result);
    qp_problem_free(problem);
}

static void check_inner_solver_modes(void)
{
    const double diagonal[] = {2.0, 0.0, 0.0, 0.0, 4.0, 0.0, 0.0, 0.0, 3.0};
    const double sparse[] = {2.0, 0.25, 0.0, 0.25, 4.0, 0.1, 0.0, 0.1, 3.0};
    const double c[] = {0.0, 0.0, 1.0};
    const int rows[] = {0, 0};
    const double lower[] = {-INFINITY}, upper[] = {INFINITY};
    matrix_desc_t A = {.m = 1, .n = 3, .fmt = matrix_csr};
    A.data.csr.row_ptr = rows;
    matrix_desc_t Q = {.m = 3, .n = 3, .fmt = matrix_dense};
    const non_diagonal_quadratic_mode_t modes[] = {NON_DIAGONAL_QUADRATIC_INNER, NON_DIAGONAL_QUADRATIC_SPLIT};
    const struct
    {
        const char *name;
        const double *quadratic;
        cone_spec_t cone;
        inner_solver_mode_t expected[2];
    } cases[] = {
        {"LP + PSD", NULL, {.type = CONE_PSD, .v_dim = 2},
         {INNER_SOLVER_DIRECT, INNER_SOLVER_DIRECT}},
        {"diagonal Q + PSD", diagonal, {.type = CONE_PSD, .v_dim = 2},
         {INNER_SOLVER_SPLIT, INNER_SOLVER_SPLIT}},
        {"diagonal Q + SOC", diagonal, {.type = CONE_STANDARD_SOC, .v_dim = 1},
         {INNER_SOLVER_DIRECT, INNER_SOLVER_DIRECT}},
        {"non-diagonal Q + PSD", sparse, {.type = CONE_PSD, .v_dim = 2},
         {INNER_SOLVER_INNER_LOOP, INNER_SOLVER_SPLIT}}};

    /* Initialize raw cone models to retain PSD eigensolver dispatch coverage;
       host PSD-to-RSOC conversion is tested separately. */
    for (size_t case_index = 0; case_index < sizeof(cases) / sizeof(cases[0]); ++case_index)
    {
        Q.data.dense.A = cases[case_index].quadratic;
        qp_problem_t *problem = create_qp_problem(c, cases[case_index].quadratic ? &Q : NULL, NULL, NULL,
                                                 &A, lower, upper, NULL, NULL, NULL,
                                                 1, &cases[case_index].cone, NULL, NULL, 0, NULL);
        check(problem != NULL, "inner-solver dispatch problem construction");
        if (!problem)
            continue;
        for (size_t mode_index = 0; mode_index < sizeof(modes) / sizeof(modes[0]); ++mode_index)
        {
            pdhg_parameters_t params;
            parameters_without_scaling(&params);
            params.non_diagonal_quadratic_mode = modes[mode_index];
            qp_problem_t *device_problem = convert_problem_to_device(problem, NULL);
            pdhg_solver_state_t *state = initialize_solver_state(&params, problem, device_problem, NULL);
            free_device_problem(device_problem);
            inner_solver_mode_t expected = cases[case_index].expected[mode_index];
            if (state->inner_solver->mode != expected)
                fprintf(stderr, "inner-solver dispatch: %s, requested=%d mode=%d expected=%d\n",
                        cases[case_index].name, (int)modes[mode_index], (int)state->inner_solver->mode, (int)expected);
            check(state->inner_solver->mode == expected, "problem structure and mode select the inner solver");
            bool inner = expected == INNER_SOLVER_INNER_LOOP;
            check((state->inner_solver->bb_step_size != NULL) == inner &&
                  (state->inner_solver->primal_buffer != NULL) == inner &&
                  (state->cones.bb_primal_snapshot != NULL) == inner,
                  "only inner-loop updates allocate BB workspaces");
            if (expected == INNER_SOLVER_DIRECT && cases[case_index].cone.type == CONE_PSD &&
                strcmp(pdhcg_device_name(), "cuda") == 0)
                check(state->inner_solver->fused_context && !state->inner_solver->fused_context->graph,
                      "PSD updates retain the fused context without a CUDA graph");
            pdhg_solver_state_free(state);
        }
        qp_problem_free(problem);
    }
}

static void check_diagonal_psd_step(void)
{
    const double sqrt_two = sqrt(2.0), sqrt_five = sqrt(5.0);
    const double q[] = {2.0, 0.0, 0.0, 0.0, 4.0, 0.0, 0.0, 0.0, 3.0};
    const double x[] = {1.0, 0.0, 2.0};
    const double unprojected[] = {-1.0, 2.0 * sqrt_two, 1.0};
    /* The unprojected matrix [-1, 2; 2, 1] has eigenvalues +/-sqrt(5).
       Its Euclidean PSD projection is (matrix + sqrt(5) I) / 2. */
    const double expected[] = {0.5 * (sqrt_five - 1.0), sqrt_two, 0.5 * (sqrt_five + 1.0)};
    /* D = 2 I and G = diag(0, 2, 1); with w = x the prox point is (x - tau (c + G x)) / (1 + 2 tau). */
    const double prox[] = {2.0, 2.0, 2.0}, lifted[] = {0.0, 2.0, 1.0};
    const double tau = 0.2 / 1.6;
    double c[3], reflected[3], current[3];
    for (int i = 0; i < 3; ++i)
    {
        c[i] = (x[i] - (1.0 + tau * prox[i]) * unprojected[i]) / tau - lifted[i] * x[i];
        reflected[i] = 2.0 * expected[i] - x[i];
        current[i] = 0.7 * expected[i] + 0.3 * x[i];
    }
    const int rows[] = {0, 0};
    const double lower[] = {-INFINITY}, upper[] = {INFINITY};
    matrix_desc_t A = {.m = 1, .n = 3, .fmt = matrix_csr};
    A.data.csr.row_ptr = rows;
    matrix_desc_t Q = {.m = 3, .n = 3, .fmt = matrix_dense};
    Q.data.dense.A = q;
    cone_spec_t cone = {.type = CONE_PSD, .start_idx = 0, .v_dim = 2};
    qp_problem_t *problem = create_qp_problem(c, &Q, NULL, NULL, &A, lower, upper,
                                             NULL, NULL, NULL, 1, &cone, NULL, NULL, 0, NULL);
    check(problem != NULL, "diagonal-Q PSD step problem construction");
    if (!problem)
        return;
    set_start_values(problem, x, NULL);
    pdhg_parameters_t params;
    parameters_without_scaling(&params);
    params.reflection_coefficient = 0.7;
    qp_problem_t *device_problem = convert_problem_to_device(problem, NULL);
    pdhg_solver_state_t *state = initialize_solver_state(&params, problem, device_problem, NULL);
    free_device_problem(device_problem);
    check(state->quadratic_objective_term->quad_obj_type == PDHCG_DIAG_Q,
          "PSD step retains a diagonal quadratic representation");
    split_context_t *split = state->inner_solver->split;
    check(state->inner_solver->mode == INNER_SOLVER_SPLIT && split &&
              (state->inner_solver->fused_context != NULL) == (strcmp(pdhcg_device_name(), "cuda") == 0),
          "diagonal-Q PSD variables select the split, fused on CUDA");
    if (split)
    {
        check(split->lifted_diagonal != NULL, "diagonal Q keeps its lifted remainder as a vector");
        check_vector("diagonal-Q PSD prox diagonal", split->prox_diagonal, prox, 3);
        if (split->lifted_diagonal)
            check_vector("diagonal-Q PSD lifted diagonal", split->lifted_diagonal, lifted, 3);
        upload(split->current_w, x, 3);
        state->step_size = 0.2;
        state->primal_weight = 1.6;
        sync_step_sizes_to_device(state);
        pdhg_iterations(state, &params, 1);
        check_vector("diagonal-Q PSD candidate", state->pdhg_primal_solution, expected, 3);
        check_vector("diagonal-Q PSD reflection", state->reflected_primal_solution, reflected, 3);
        check_vector("diagonal-Q PSD Halpern iterate", state->current_primal_solution, current, 3);
        check(state->inner_solver->total_count == 0, "diagonal-Q PSD step performs no inner iterations");
    }
    pdhg_solver_state_free(state);
    qp_problem_free(problem);
}

/* D is a multiple of I on the PSD block only; the SOC block keeps D = Q. */
static void check_diagonal_mixed_cone_step(void)
{
    const double q[] = {2.0, 4.0, 3.0, 1.0, 5.0, 0.5};
    const double prox[] = {2.0, 2.0, 2.0, 1.0, 5.0, 0.5}, lifted[] = {0.0, 2.0, 1.0, 0.0, 0.0, 0.0};
    const double x[] = {1.0, 0.0, 2.0, 0.5, -1.0, 2.0};
    const double tau = 0.2 / 1.6;
    /* (3, 4, 5) has the outward normal (3, 4, -5), so it is the M-norm projection of itself plus a multiple of
       M^{-1} (3, 4, -5). */
    const double expected[] = {2.0, 0.5, 1.0, 3.0, 4.0, 5.0};
    const double normal[] = {0.0, 0.0, 0.0, 3.0, 4.0, -5.0};
    double Q_dense[36] = {0.0}, c[6], reflected[6];
    for (int i = 0; i < 6; ++i)
    {
        double metric = 1.0 + tau * prox[i];
        double unprojected = expected[i] + 0.3 * normal[i] / metric;
        Q_dense[7 * i] = q[i];
        c[i] = (x[i] - metric * unprojected) / tau - lifted[i] * x[i];
        reflected[i] = 2.0 * expected[i] - x[i];
    }
    const int rows[] = {0, 0};
    const double lower[] = {-INFINITY}, upper[] = {INFINITY};
    matrix_desc_t A = {.m = 1, .n = 6, .fmt = matrix_csr};
    A.data.csr.row_ptr = rows;
    matrix_desc_t Q = {.m = 6, .n = 6, .fmt = matrix_dense};
    Q.data.dense.A = Q_dense;
    cone_spec_t cones[] = {{.type = CONE_PSD, .start_idx = 0, .v_dim = 2},
                           {.type = CONE_STANDARD_SOC, .start_idx = 3, .v_dim = 1}};
    qp_problem_t *problem = create_qp_problem(c, &Q, NULL, NULL, &A, lower, upper,
                                             NULL, NULL, NULL, 2, cones, NULL, NULL, 0, NULL);
    check(problem != NULL, "mixed-cone diagonal-Q step problem construction");
    if (!problem)
        return;
    pdhg_parameters_t params;
    parameters_without_scaling(&params);
    qp_problem_t *device_problem = convert_problem_to_device(problem, NULL);
    pdhg_solver_state_t *state = initialize_solver_state(&params, problem, device_problem, NULL);
    free_device_problem(device_problem);
    split_context_t *split = state->inner_solver->split;
    check(state->inner_solver->mode == INNER_SOLVER_SPLIT && split && split->weighted_projection,
          "a PSD block selects the split, with a weighted projection for the SOC block");
    if (split)
    {
        check_vector("mixed-cone prox diagonal", split->prox_diagonal, prox, 6);
        check_vector("mixed-cone lifted diagonal", split->lifted_diagonal, lifted, 6);
        upload(state->current_primal_solution, x, 6);
        upload(state->initial_primal_solution, x, 6);
        upload(split->current_w, x, 6);
        state->step_size = 0.2;
        state->primal_weight = 1.6;
        sync_step_sizes_to_device(state);
        pdhg_iterations(state, &params, 1);
        check_vector("mixed-cone candidate", state->pdhg_primal_solution, expected, 6);
        check_vector("mixed-cone reflection", state->reflected_primal_solution, reflected, 6);
    }
    pdhg_solver_state_free(state);
    qp_problem_free(problem);
}

static void check_nonconvex_diagonal_soc_step(void)
{
    const double q[] = {-1.0, 0.0, 0.0, 0.0, 2.0, 0.0, 0.0, 0.0, 3.0};
    const double zero[] = {0.0, 0.0, 0.0};
    const double expected[] = {1.0, 0.0, 1.0};
    const double normal[] = {1.0, 0.0, -1.0};
    const double reflected[] = {2.0, 0.0, 2.0};
    const int rows[] = {0};
    matrix_desc_t A = {.m = 0, .n = 3, .fmt = matrix_csr};
    A.data.csr.row_ptr = rows;
    matrix_desc_t Q = {.m = 3, .n = 3, .fmt = matrix_dense};
    Q.data.dense.A = q;
    cone_spec_t cone = {.type = CONE_STANDARD_SOC, .v_dim = 1};
    qp_problem_t *problem = create_qp_problem(zero, &Q, NULL, NULL, &A, NULL, NULL,
                                             NULL, NULL, NULL, 1, &cone, NULL, NULL, 0, NULL);
    check(problem != NULL, "nonconvex diagonal-Q SOC step problem construction");
    if (!problem)
        return;
    pdhg_parameters_t params;
    parameters_without_scaling(&params);
    qp_problem_t *device_problem = convert_problem_to_device(problem, NULL);
    pdhg_solver_state_t *state = initialize_solver_state(&params, problem, device_problem, NULL);
    free_device_problem(device_problem);
    check(state->inner_solver->mode == INNER_SOLVER_DIRECT && !state->inner_solver->fused_context,
          "nonconvex diagonal Q initializes ordinary direct execution");
    check(fabs(state->quadratic_objective_term->nonconvexity + 1.0) < 2e-10,
          "diagonal Q retains its negative minimum eigenvalue");
    check(state->d_primal_step_size != NULL, "ordinary direct execution allocates the device primal step");
    if (state->d_primal_step_size)
    {
        const double steps[] = {0.2, 4.0};
        const double effective_steps[] = {0.0101, 0.02};
        upload(state->current_primal_solution, zero, 3);
        state->primal_weight = 2.0;
        for (int step = 0; step < 2; ++step)
        {
            double tau = effective_steps[step], objective[3];
            /* p=(1,0,1) is on the SOC boundary. With W=I+tau*Q,
               W*(r-p)=0.5*(1,0,-1) certifies its weighted projection. */
            for (int i = 0; i < 3; ++i)
                objective[i] = -((1.0 + tau * q[3 * i + i]) * expected[i] + 0.5 * normal[i]) / tau;
            upload(state->objective_vector, objective, 3);
            state->step_size = steps[step];
            sync_step_sizes_to_device(state);
            check_vector("nonconvex effective device step", state->d_primal_step_size, &tau, 1);
            pdhg_update(state);
            check_vector("nonconvex diagonal-Q SOC candidate", state->pdhg_primal_solution, expected, 3);
            check_vector("nonconvex diagonal-Q SOC reflection", state->reflected_primal_solution, reflected, 3);
        }
    }
    pdhg_solver_state_free(state);
    qp_problem_free(problem);
}

static void check_scalar_psd_bounds(bool finite_bounds)
{
    const double q[] = {2, 0, 0, 0, 3, 0, 0, 0, 4}, c[] = {1, 0.3, 1};
    const double f[] = {1, 1, 0, 0, 1, 1}, offset[] = {0.4, -0.3};
    const double lower[] = {-0.4, -0.7, 0.25}, upper[] = {1.4, 1.5, 2};
    const double row_lower[] = {finite_bounds ? 0.2 : -INFINITY, finite_bounds ? -0.7 : -INFINITY};
    const double row_upper[] = {finite_bounds ? 0.8 : INFINITY, finite_bounds ? 0.9 : INFINITY};
    const double expected_lower[] = {0, -0.7, 0.25}, expected_row_lower[] = {finite_bounds ? 0.2 : 0, 0};
    const double x[] = {0.4, 0.1, 0.6}, y[] = {0.1, -0.2}, optimum[] = {0, 0.05, 0.25};
    cone_spec_t variable[] = {{.type = CONE_PSD, .start_idx = 0, .v_dim = 1},
                              {.type = CONE_PSD, .start_idx = 2, .v_dim = 1}};
    cone_spec_t affine[] = {{.type = CONE_PSD, .start_idx = 0, .v_dim = 1},
                            {.type = CONE_PSD, .start_idx = 1, .v_dim = 1}};
    matrix_desc_t Q = {.m = 3, .n = 3, .fmt = matrix_dense};
    matrix_desc_t F = {.m = 2, .n = 3, .fmt = matrix_dense};
    Q.data.dense.A = q;
    F.data.dense.A = f;
    qp_problem_t *problem = create_qp_problem(c, &Q, NULL, NULL, NULL, NULL, NULL, lower, upper,
                                             NULL, 2, variable, &F, offset, 2, affine);
    qp_problem_t *bounds = create_qp_problem(c, &Q, NULL, NULL, &F, expected_row_lower, row_upper,
                                            expected_lower, upper, NULL, 0, NULL, NULL, NULL, 0, NULL);
    check(problem && bounds, "scalar PSD and explicit-bound problem construction");
    if (!problem || !bounds)
        goto cleanup;
    if (finite_bounds)
    {
        memcpy(problem->constraint_lower_bound, row_lower, sizeof(row_lower));
        memcpy(problem->constraint_upper_bound, row_upper, sizeof(row_upper));
    }
    memcpy(bounds->affine_cone_offset, offset, sizeof(offset));
    set_start_values(problem, x, y);
    set_start_values(bounds, x, y);
    pdhg_parameters_t params;
    parameters_without_scaling(&params);
    qp_problem_t *working = preprocess_conic_problem(problem);
    check(working && working != problem && working->constraint_matrix == problem->constraint_matrix &&
          working->objective_sparse_matrix == problem->objective_sparse_matrix &&
          working->objective_lowrank_matrix == problem->objective_lowrank_matrix &&
          working->objective_lowrank_middle_matrix == problem->objective_lowrank_middle_matrix,
          "scalar PSD normalization borrows all matrix representations");
    if (!working)
        goto cleanup;
    params.termination_evaluation_frequency = 17;
    params.termination_criteria.eps_optimal_relative = 1e-7;
    params.termination_criteria.eps_feasible_relative = 1e-7;
    params.termination_criteria.iteration_limit = 10000;
    params.termination_criteria.time_sec_limit = 20;
    pdhg_solver_state_t *actual = make_state(working, &params);
    pdhg_solver_state_t *reference = make_state(bounds, &params);
    free_preprocessed_conic_problem(working, problem);
    check(actual->inner_solver->mode == INNER_SOLVER_DIRECT && !actual->has_variable_cones &&
          actual->cones.num_blocks == 0 && actual->affine_cones.num_blocks == 0 &&
          !actual->cones.psd && !actual->affine_cones.psd,
          "scalar PSD becomes ordinary bounds with no PSD runtime and a direct diagonal-Q update");
    check_vector("scalar PSD variable lower bounds", actual->variable_lower_bound, expected_lower, 3);
    check_vector("scalar PSD affine lower bounds", actual->constraint_lower_bound, expected_row_lower, 2);
    check_vector("scalar PSD affine offsets", actual->affine_cone_offset, offset, 2);
    const int batches[] = {1, 16, 17};
    for (int i = 0; i < 3; ++i)
    {
        pdhg_iterations(actual, &params, batches[i]);
        pdhg_iterations(reference, &params, batches[i]);
        compare_states(actual, reference);
        double candidate[3];
        download(candidate, reference->pdhg_primal_solution, 3);
        check_vector("scalar PSD candidate equals explicit bounds", actual->pdhg_primal_solution, candidate, 3);
    }
    if (strcmp(pdhcg_device_name(), "cuda") == 0)
        check(actual->inner_solver->fused_context && actual->inner_solver->fused_context->graph,
              "scalar PSD uses the ordinary box CUDA graph");
    pdhg_solver_state_free(actual);
    pdhg_solver_state_free(reference);

    for (int repeat = 0; repeat < 3; ++repeat)
    {
        pdhcg_result_t *result = solve_qp_problem(repeat == 2 ? bounds : problem, &params);
        check(result && result->termination_reason == TERMINATION_REASON_OPTIMAL,
              "repeated scalar PSD and explicit-bound solves converge");
        if (result)
            for (int i = 0; i < 3; ++i)
                check(isfinite(result->primal_solution[i]) && fabs(result->primal_solution[i] - optimum[i]) < 2e-5,
                      "scalar PSD solve reaches the analytical optimum");
        pdhcg_result_free(result);
        check(problem->cones.num_cones == 2 && problem->affine_cones.num_cones == 2 &&
              memcmp(problem->variable_lower_bound, lower, sizeof(lower)) == 0 &&
              memcmp(problem->constraint_lower_bound, row_lower, sizeof(row_lower)) == 0 &&
              memcmp(problem->constraint_upper_bound, row_upper, sizeof(row_upper)) == 0 &&
              memcmp(problem->affine_cone_offset, offset, sizeof(offset)) == 0,
              "scalar PSD normalization preserves the user's bounds, offsets and cones across solves");
    }
cleanup:
    qp_problem_free(problem);
    qp_problem_free(bounds);
}

static void check_conic_split(cone_type_t type, bool affine)
{
    const double sqrt_two = sqrt(2.0);
    const int q_row[] = {0, 2, 5, 7};
    const int q_col[] = {0, 1, 0, 1, 2, 1, 2};
    const double q_val[] = {3.0, 0.5, 0.5, 2.0, 0.25, 0.25, 1.5};
    const int a_row[] = {0, 1};
    const int a_col[] = {0};
    const double a_val[] = {1.0};
    const double row_lower[] = {-INFINITY}, row_upper[] = {INFINITY};
    const int f_row[] = {0, 1, 2, 3};
    const int f_col[] = {0, 1, 2};
    const double f_val[] = {1.0, 1.0, 1.0};
    const double offset[] = {0.2, -0.1, 0.3};
    double target[] = {0.6, 0.8, 1.0};
    double gradient[] = {-0.3, -0.4, 0.5};
    if (type == CONE_PSD)
    {
        target[0] = target[2] = 1.0;
        target[1] = sqrt_two;
        gradient[0] = gradient[2] = 0.5;
        gradient[1] = -0.5 * sqrt_two;
    }
    double solution[3], c[3];
    for (int i = 0; i < 3; ++i)
        solution[i] = target[i] - (affine ? offset[i] : 0.0);
    for (int i = 0; i < 3; ++i)
    {
        c[i] = gradient[i];
        for (int k = q_row[i]; k < q_row[i + 1]; ++k)
            c[i] -= q_val[k] * solution[q_col[k]];
    }
    matrix_desc_t Q = {.m = 3, .n = 3, .fmt = matrix_csr};
    Q.data.csr.nnz = 7;
    Q.data.csr.row_ptr = q_row;
    Q.data.csr.col_ind = q_col;
    Q.data.csr.vals = q_val;
    matrix_desc_t A = {.m = 1, .n = 3, .fmt = matrix_csr};
    A.data.csr.nnz = 1;
    A.data.csr.row_ptr = a_row;
    A.data.csr.col_ind = a_col;
    A.data.csr.vals = a_val;
    matrix_desc_t F = {.m = 3, .n = 3, .fmt = matrix_csr};
    F.data.csr.nnz = 3;
    F.data.csr.row_ptr = f_row;
    F.data.csr.col_ind = f_col;
    F.data.csr.vals = f_val;
    cone_spec_t cone = {.type = type, .start_idx = 0, .v_dim = type == CONE_PSD ? 2 : 1};
    qp_problem_t *problem = create_qp_problem(c, &Q, NULL, NULL,
                                             affine ? NULL : &A, affine ? NULL : row_lower,
                                             affine ? NULL : row_upper, NULL, NULL, NULL,
                                             affine ? 0 : 1, affine ? NULL : &cone,
                                             affine ? &F : NULL, affine ? offset : NULL,
                                             affine ? 1 : 0, affine ? &cone : NULL);
    check(problem != NULL, "conic quadratic problem construction");
    if (!problem)
        return;
    pdhg_parameters_t params;
    parameters_without_scaling(&params);
    params.termination_evaluation_frequency = 10;
    params.termination_criteria.eps_optimal_relative = 1e-7;
    params.termination_criteria.eps_feasible_relative = 1e-7;
    params.termination_criteria.iteration_limit = 100000;
    params.termination_criteria.time_sec_limit = 20.0;
    pdhcg_result_t *result = solve_qp_problem(problem, &params);
    int passed = result && result->termination_reason == TERMINATION_REASON_OPTIMAL && result->total_inner_count == 0;
    if (passed)
        for (int i = 0; i < 3; ++i)
            passed &= fabs(result->primal_solution[i] - solution[i]) < 3e-4 * (1.0 + fabs(solution[i]));
    if (!passed)
    {
        fprintf(stderr, "%s %s split: status=%d, inner=%d",
                affine ? "affine" : "variable", type == CONE_PSD ? "PSD" : "SOC",
                result ? (int)result->termination_reason : -1, result ? result->total_inner_count : -1);
        if (result)
            fprintf(stderr, ", x=[%.9g %.9g %.9g]", result->primal_solution[0],
                    result->primal_solution[1], result->primal_solution[2]);
        fputc('\n', stderr);
    }
    check(passed, "split conic QP reaches its analytical optimum without inner iterations");
    pdhcg_result_free(result);
    qp_problem_free(problem);
}

static qp_problem_t *make_conic_batch_problem(bool variable, bool affine, bool fixed,
                                             quad_obj_type_t quadratic, int psd_order, int psd_count,
                                             bool nonconvex)
{
    cone_spec_t cones[] = {
        {.type = CONE_STANDARD_SOC, .start_idx = 0, .v_dim = 1},
        {.type = CONE_ROTATED_SOC, .start_idx = 3, .v_dim = 1},
        {.type = CONE_EXPONENTIAL, .start_idx = 6, .v_dim = 1},
        {.type = CONE_POWER, .start_idx = 9, .v_dim = 1, .power_alpha = 0.3},
        {.type = CONE_PSD, .start_idx = 12, .v_dim = 2},
        {.type = CONE_PSD, .start_idx = 15, .v_dim = 3},
        {.type = CONE_PSD, .start_idx = 21, .v_dim = 2},
        {.type = CONE_PSD, .start_idx = 24, .v_dim = 1}};
    int count = sizeof(cones) / sizeof(cones[0]);
    int length = 25;
    if (psd_order < 0)
    {
        count = 4;
        length = 12;
    }
    else if (psd_order > 0)
    {
        int block_length = psd_order * (psd_order + 1) / 2;
        count = psd_count;
        length = count * block_length;
        for (int i = 0; i < count; ++i)
            cones[i] = (cone_spec_t){.type = CONE_PSD, .start_idx = i * block_length, .v_dim = psd_order};
    }
    int n = length + 2;
    int *rows = safe_malloc((size_t)(n + 1) * sizeof(int));
    int *columns = safe_malloc((size_t)3 * n * sizeof(int));
    double *values = safe_malloc((size_t)3 * n * sizeof(double));
    int *f_rows = safe_malloc((size_t)(length + 1) * sizeof(int));
    int *f_columns = safe_malloc((size_t)length * sizeof(int));
    double *f_values = safe_malloc((size_t)length * sizeof(double));
    double *c = safe_malloc((size_t)n * sizeof(double));
    double *lower = safe_malloc((size_t)n * sizeof(double));
    double *upper = safe_malloc((size_t)n * sizeof(double));
    double *x = safe_malloc((size_t)n * sizeof(double));
    double *y = safe_malloc((size_t)n * sizeof(double));
    double *offset = safe_malloc((size_t)length * sizeof(double));
    double *r = safe_malloc((size_t)2 * n * sizeof(double));
    int nnz = 0;
    for (int i = 0; i < n; ++i)
    {
        rows[i] = nnz;
        for (int j = i - 1; j <= i + 1; ++j)
            if (j >= 0 && j < n && (quadratic != PDHCG_DIAG_Q || i == j))
            {
                columns[nnz] = j;
                double value = i == j ? 1.5 + 0.2 * (i % 4) : 0.1;
                if (quadratic == PDHCG_DIAG_Q && (i % 4 == 0 || i == n - 1))
                    value = 0.0;
                if (nonconvex && i == j && i % 3 == 0)
                    value = -0.8;
                values[nnz++] = value;
            }
        c[i] = 0.4 * (i % 5 - 2);
        lower[i] = -INFINITY;
        upper[i] = INFINITY;
        x[i] = 0.1 * (i % 7 - 3);
        y[i] = 0.04 * (i % 5 - 2);
        r[i] = 0.03 * (i % 5 - 2);
        r[n + i] = 0.04 * (i % 3 - 1);
        if (i < length)
        {
            f_rows[i] = f_columns[i] = i;
            f_values[i] = 0.5 + 0.03 * (i % 7);
            offset[i] = 0.05 * (i % 5 - 2);
        }
    }
    rows[n] = nnz;
    f_rows[length] = length;
    lower[length] = -0.5;
    upper[length + 1] = 0.7;
    c[length] = 1.0;
    c[length + 1] = -1.0;
    if (quadratic == PDHCG_DIAG_Q)
    {
        x[length] = lower[length];
        x[length + 1] = upper[length + 1];
    }
    char fixed_masks[4][3] = {{1, 0, 0}, {0, 1, 0}, {0, 1, 0}, {0, 1, 0}};
    if (fixed)
        for (int i = 0; i < 4; ++i)
        {
            int index = 3 * i + (i != 0);
            x[index] = i == 0 ? 0.25 : 1.0;
        }
    cone_spec_t variable_cones[8];
    memcpy(variable_cones, cones, sizeof(cones));
    if (fixed)
        for (int i = 0; i < 4; ++i)
            variable_cones[i].is_fixed = fixed_masks[i];

    const double middle[] = {1.4, 0.2, 0.2, 0.8};
    matrix_desc_t Q = {.m = n, .n = n, .fmt = matrix_csr};
    Q.data.csr.nnz = nnz;
    Q.data.csr.row_ptr = rows;
    Q.data.csr.col_ind = columns;
    Q.data.csr.vals = values;
    matrix_desc_t R = {.m = 2, .n = n, .fmt = matrix_dense};
    R.data.dense.A = r;
    matrix_desc_t D = {.m = 2, .n = 2, .fmt = matrix_dense};
    D.data.dense.A = middle;
    matrix_desc_t F = {.m = length, .n = n, .fmt = matrix_csr};
    F.data.csr.nnz = length;
    F.data.csr.row_ptr = f_rows;
    F.data.csr.col_ind = f_columns;
    F.data.csr.vals = f_values;
    const int a_rows[] = {0, 1, 2}, a_columns[] = {length, length + 1};
    const double a_values[] = {0.8, -0.6}, row_lower[] = {-0.3, -INFINITY}, row_upper[] = {0.4, 0.2};
    matrix_desc_t A = {.m = 2, .n = n, .fmt = matrix_csr};
    A.data.csr.nnz = 2;
    A.data.csr.row_ptr = a_rows;
    A.data.csr.col_ind = a_columns;
    A.data.csr.vals = a_values;
    matrix_desc_t empty_A = {.m = 0, .n = n, .fmt = matrix_csr};
    empty_A.data.csr.row_ptr = a_rows;
    bool lowrank = quadratic == PDHCG_LOW_RANK_PLUS_SPARSE_Q;
    qp_problem_t *problem = create_qp_problem(c, quadratic == PDHCG_NON_Q ? NULL : &Q,
                                             lowrank ? &R : NULL, lowrank ? &D : NULL,
                                             affine ? &A : &empty_A, affine ? row_lower : NULL,
                                             affine ? row_upper : NULL, lower, upper, NULL,
                                             variable ? count : 0, variable ? variable_cones : NULL,
                                             affine ? &F : NULL, affine ? offset : NULL,
                                             affine ? count : 0, affine ? cones : NULL);
    if (problem)
        set_start_values(problem, x, affine ? y : NULL);
    free(rows); free(columns); free(values);
    free(f_rows); free(f_columns); free(f_values);
    free(c); free(lower); free(upper); free(x); free(y); free(offset); free(r);
    return problem;
}

static void check_conic_batches(void)
{
    const struct
    {
        const char *name;
        bool variable, affine, scaling, fixed;
        quad_obj_type_t quadratic;
        int psd_order, psd_count;
        cone_proj_method_t method;
        bool nonconvex;
    } cases[] = {
        {"linear variable cones, no rows", true, false, false, false, PDHCG_NON_Q, -1, 0, PROJ_METHOD_THREAD, false},
        {"non-PSD variable cones, no rows", true, false, false, false, PDHCG_SPARSE_Q, -1, 0, PROJ_METHOD_THREAD, false},
        {"non-PSD affine cones, weighted grid", false, true, true, false, PDHCG_SPARSE_Q, -1, 0, PROJ_METHOD_GRID_WEIGHTED, false},
        {"diagonal box QP, no rows", false, false, false, false, PDHCG_DIAG_Q, -1, 0, PROJ_METHOD_THREAD, false},
        {"diagonal Q, variable cones, weighted grid", true, false, true, false, PDHCG_DIAG_Q, -1, 0, PROJ_METHOD_GRID_WEIGHTED, false},
        {"diagonal Q, variable and affine cones, weighted grid", true, true, true, false, PDHCG_DIAG_Q, -1, 0, PROJ_METHOD_GRID_WEIGHTED, false},
        {"SOC/RSOC warp", true, true, false, false, PDHCG_SPARSE_Q, -1, 0, PROJ_METHOD_WARP, false},
        {"SOC/RSOC weighted block", true, true, true, false, PDHCG_DIAG_Q, -1, 0, PROJ_METHOD_BLOCK, false},
        {"SOC/RSOC uniform grid", true, true, false, false, PDHCG_SPARSE_Q, -1, 0, PROJ_METHOD_GRID, false},
        {"mixed variable and affine cones", true, true, false, false, PDHCG_SPARSE_Q, 0, 0, PROJ_METHOD_THREAD, false},
        {"mixed cones, low-rank Q, fixed sections", true, true, true, true, PDHCG_LOW_RANK_PLUS_SPARSE_Q, 0, 0, PROJ_METHOD_THREAD, false},
        {"SOC/RSOC, low-rank Q", true, true, false, false, PDHCG_LOW_RANK_PLUS_SPARSE_Q, -1, 0, PROJ_METHOD_THREAD, false},
        {"SOC/RSOC, nonconvex Q", true, true, false, false, PDHCG_SPARSE_Q, -1, 0, PROJ_METHOD_THREAD, true},
        {"mixed cones, diagonal Q", true, true, false, false, PDHCG_DIAG_Q, 0, 0, PROJ_METHOD_THREAD, false},
        {"mixed cones, diagonal Q, fixed sections", true, true, true, true, PDHCG_DIAG_Q, 0, 0, PROJ_METHOD_THREAD, false},
        {"linear SDP", true, false, true, false, PDHCG_NON_Q, 3, 1, PROJ_METHOD_THREAD, false},
        {"linear affine cones", false, true, false, false, PDHCG_NON_Q, -1, 0, PROJ_METHOD_THREAD, false},
        {"order-1 PSD batch", true, true, false, false, PDHCG_DIAG_Q, 1, 3, PROJ_METHOD_THREAD, false},
        {"order-32 PSD batch", true, true, false, false, PDHCG_SPARSE_Q, 32, 3, PROJ_METHOD_THREAD, false},
        {"order-33 affine PSD singleton", false, true, false, false, PDHCG_SPARSE_Q, 33, 1, PROJ_METHOD_THREAD, false},
        {"order-33 PSD batch", true, true, false, false, PDHCG_SPARSE_Q, 33, 3, PROJ_METHOD_THREAD, false}};
    for (size_t test = 0; test < sizeof(cases) / sizeof(cases[0]); ++test)
    {
        int before = failures;
        qp_problem_t *problem = make_conic_batch_problem(cases[test].variable, cases[test].affine,
                                                        cases[test].fixed, cases[test].quadratic,
                                                        cases[test].psd_order, cases[test].psd_count,
                                                        cases[test].nonconvex);
        check(problem != NULL, "conic batch problem construction");
        if (!problem)
            continue;
        pdhg_parameters_t params;
        parameters_without_scaling(&params);
        params.termination_evaluation_frequency = 17;
        params.reflection_coefficient = 0.7;
        params.l_inf_ruiz_iterations = cases[test].scaling ? 3 : 0;
        params.use_cone_preserving_scaling = !cases[test].scaling;
        qp_problem_t *working = preprocess_conic_problem(problem);
        check(working != NULL, "conic batch preprocessing");
        if (!working)
        {
            qp_problem_free(problem);
            continue;
        }
        pdhg_solver_state_t *reference = make_state(working, &params);
        pdhg_solver_state_t *actual = make_state(working, &params);
        free_preprocessed_conic_problem(working, problem);
        fused_context_t *reference_context = reference->inner_solver->fused_context;
        reference->inner_solver->fused_context = NULL;
        fused_context_t *context = actual->inner_solver->fused_context;
        reference->best_primal_weight = actual->best_primal_weight = 1.3;
        bool cuda = strcmp(pdhcg_device_name(), "cuda") == 0;
        if (cuda && cases[test].method != PROJ_METHOD_THREAD)
        {
            /* Exercise every stream-aware launcher and captured workspace
               reset on small cones; ordinary GRID uses uniform free cones. */
            pdhg_solver_state_t *states[] = {reference, actual};
            for (int i = 0; i < 2; ++i)
            {
                cone_runtime_t *runtimes[] = {&states[i]->cones, &states[i]->affine_cones};
                for (int axis = 0; axis < 2; ++axis)
                    for (int bucket = 0; bucket < runtimes[axis]->num_buckets; ++bucket)
                        if (runtimes[axis]->buckets[bucket].type == CONE_STANDARD_SOC ||
                            runtimes[axis]->buckets[bucket].type == CONE_ROTATED_SOC)
                            runtimes[axis]->buckets[bucket].method = cases[test].method;
            }
        }
        int n = actual->num_variables, m = actual->num_constraints;
        double *values = safe_malloc((size_t)(n > m ? n : m) * sizeof(double));
        double *first_step = safe_malloc((size_t)4 * n * sizeof(double));
        double *old_primal = first_step, *anchor = first_step + n;
        double *expected_current = first_step + 2 * n, *expected_reflected = first_step + 3 * n;
        download(old_primal, reference->current_primal_solution, n);
        download(anchor, reference->initial_primal_solution, n);
        double weight = (double)(reference->inner_count + 1) / (reference->inner_count + 2);
        if (!cases[test].variable && !cases[test].affine)
            expected_first_step(problem, reference, params.reflection_coefficient,
                                 expected_current, NULL, expected_reflected, NULL);
        /* A missing post-projection reflection must also fail on the two
           box coordinates outside every cone. */
        for (int i = 0; i < n; ++i)
            values[i] = 9.0 + 0.001 * i;
        upload(reference->reflected_primal_solution, values, n);
        upload(actual->reflected_primal_solution, values, n);
        const int batches[] = {1, 17, 17, 5, 17};
        for (size_t batch = 0; batch < sizeof(batches) / sizeof(batches[0]); ++batch)
        {
            void *graph = context ? context->graph : NULL;
            pdhg_solver_state_t *states[] = {reference, actual};
            for (int i = 0; i < 2; ++i)
            {
                if (batch == 2)
                {
                    compute_residual(states[i], params.optimality_norm);
                    perform_restart(states[i], &params);
                }
                if (batch == 3)
                {
                    states[i]->step_size = 0.09;
                    states[i]->primal_weight = 0.6;
                    sync_step_sizes_to_device(states[i]);
                }
                pdhg_iterations(states[i], &params, 1);
                if (batch == 2)
                {
                    compute_fixed_point_error(states[i]);
                    states[i]->initial_fixed_point_error = states[i]->fixed_point_error;
                }
                if (batches[batch] > 1)
                    pdhg_iterations(states[i], &params, batches[batch] - 1);
                compute_fixed_point_error(states[i]);
            }
            if (cuda)
            {
                if (cases[test].psd_order >= 0 && cases[test].psd_order != 1)
                    check(context && context->graph == NULL,
                          "PSD batches retain fused execution without a CUDA graph");
                else if (batches[batch] == params.termination_evaluation_frequency)
                    check(context && context->graph != NULL,
                          "graph-compatible projection batch creates its CUDA graph");
            }
            if (graph)
                check(context->graph == graph, "conic graph survives restart, step changes and partial batches");
            compare_states(actual, reference);
            if (batch == 0)
                for (int i = 0; i < 2; ++i)
                {
                    if (cases[test].variable || cases[test].affine)
                    {
                        download(values, states[i]->pdhg_primal_solution, n);
                        for (int j = 0; j < n; ++j)
                        {
                            expected_reflected[j] = 2.0 * values[j] - old_primal[j];
                            expected_current[j] = weight * (params.reflection_coefficient * expected_reflected[j] +
                                (1.0 - params.reflection_coefficient) * old_primal[j]) + (1.0 - weight) * anchor[j];
                        }
                    }
                    check_vector("first-step primal reflection", states[i]->reflected_primal_solution, expected_reflected, n);
                    check_vector("first-step Halpern iterate", states[i]->current_primal_solution, expected_current, n);
                }
            download(values, reference->pdhg_primal_solution, n);
            check_vector("conic primal candidate", actual->pdhg_primal_solution, values, n);
            download(values, reference->pdhg_dual_solution, m);
            check_vector("conic dual candidate", actual->pdhg_dual_solution, values, m);
            download(values, reference->delta_primal_solution, n);
            check_vector("conic fixed-point primal direction", actual->delta_primal_solution, values, n);
            download(values, reference->delta_dual_solution, m);
            check_vector("conic fixed-point dual direction", actual->delta_dual_solution, values, m);
            if (actual->inner_solver->mode == INNER_SOLVER_DIRECT)
            {
                if (cases[test].quadratic == PDHCG_NON_Q)
                {
                    download(values, reference->dual_slack, n);
                    check_vector("linear conic bound multipliers", actual->dual_slack, values, n);
                }
                compute_residual(reference, params.optimality_norm);
                compute_residual(actual, params.optimality_norm);
                download(values, reference->dual_slack, n);
                check_vector("direct-update bound multipliers", actual->dual_slack, values, n);
                download(values, reference->dual_residual, n);
                check_vector("direct-update dual residual", actual->dual_residual, values, n);
                download(values, reference->primal_residual, m);
                check_vector("direct-update primal residual", actual->primal_residual, values, m);
            }
            check(actual->inner_count == reference->inner_count && actual->total_count == reference->total_count,
                  "conic batch iteration counts");
            check(isfinite(actual->fixed_point_error) &&
                  fabs(actual->fixed_point_error - reference->fixed_point_error) <=
                      2e-10 * (1.0 + fabs(reference->fixed_point_error)), "conic batch fixed-point error");
            check(isfinite(actual->initial_fixed_point_error) &&
                  fabs(actual->initial_fixed_point_error - reference->initial_fixed_point_error) <=
                      2e-10 * (1.0 + fabs(reference->initial_fixed_point_error)), "conic restart first-step error");
        }
        printf("Conic execution (%s, %s): %s\n", cases[test].name,
               !cuda ? "CPU" : context && context->graph ? "CUDA graph" : "CUDA fused",
               failures == before ? "PASS" : "FAIL");
        free(first_step);
        free(values);
        reference->inner_solver->fused_context = reference_context;
        pdhg_solver_state_free(reference);
        pdhg_solver_state_free(actual);
        qp_problem_free(problem);
    }
}

static void check_exponential_polar_boundary(void)
{
    const int empty_rows[] = {0};
    const double objective[] = {0.0, 0.0, 0.0};
    matrix_desc_t A = {.m = 0, .n = 3, .fmt = matrix_csr};
    A.data.csr.row_ptr = empty_rows;
    cone_spec_t cone = {.type = CONE_EXPONENTIAL, .v_dim = 1};
    qp_problem_t *problem = create_qp_problem(objective, NULL, NULL, NULL, &A,
                                             NULL, NULL, NULL, NULL, NULL, 1, &cone, NULL, NULL, 0, NULL);
    check(problem != NULL, "exponential polar boundary problem construction");
    if (!problem)
        return;
    pdhg_parameters_t params;
    parameters_without_scaling(&params);
    pdhg_solver_state_t *state = make_state(problem, &params);
    const int exponents[] = {-20, 0, 20};
    for (size_t scale = 0; scale < sizeof(exponents) / sizeof(exponents[0]); ++scale)
    {
        double factor = ldexp(1.0, exponents[scale]);
        /* (1/2, (1-log(2))/2, -1/4) is on the polar boundary. Projection
           is nonexpansive, so perturbing it by a few ulps must stay near zero. */
        const double z[] = {nextafter(-0.25 * factor, -INFINITY), -0.25 * factor,
                            nextafter(-0.25 * factor, INFINITY), -0.24999999999999994 * factor};
        for (size_t side = 0; side < sizeof(z) / sizeof(z[0]); ++side)
        {
            double point[] = {0.5 * factor, 0.15342640972002733 * factor, z[side]};
            double projected[3];
            upload(state->pdhg_primal_solution, point, 3);
            project_cone_runtime(state, &state->cones, state->pdhg_primal_solution,
                                 NULL, state->cones.projection_workspace, NULL);
            download(projected, state->pdhg_primal_solution, 3);
            double norm = hypot(hypot(point[0], point[1]), point[2]);
            double projected_norm = hypot(hypot(projected[0], projected[1]), projected[2]);
            if (!isfinite(projected_norm) || projected_norm > 64.0 * DBL_EPSILON * norm)
                fprintf(stderr, "exponential polar boundary: scale=2^%d side=%zu norm=%.17g\n",
                        exponents[scale], side, projected_norm);
            check(isfinite(projected_norm) && projected_norm <= 64.0 * DBL_EPSILON * norm,
                  "exponential projection is nonexpansive across the polar boundary");
        }
    }
    pdhg_solver_state_free(state);
    qp_problem_free(problem);
}

int main(int argc, char **argv)
{
    setvbuf(stdout, NULL, _IOLBF, 0);
    bool scalar_only = argc == 2 && strcmp(argv[1], "--scalar-psd-only") == 0;
    if (argc > 2 || (argc == 2 && strcmp(argv[1], "--conic-only") != 0 && !scalar_only))
    {
        fprintf(stderr, "Usage: %s [--conic-only|--scalar-psd-only]\n", argv[0]);
        return 2;
    }
    if (argc == 1 || scalar_only)
    {
        check_scalar_psd_bounds(false);
        check_scalar_psd_bounds(true);
    }
    if (scalar_only)
    {
        printf("scalar PSD normalization: %s\n", failures ? "FAIL" : "PASS");
        return failures != 0;
    }
    if (argc == 1)
    {
        check_execution(false, 200);
        check_execution(true, 200);
        check_execution(false, 400);
        check_execution(true, 400);
        check_fixed_point_after_halpern();
        check_iteration_batches(false, 200);
        check_iteration_batches(true, 200);
        check_iteration_batches(false, 400);
        check_iteration_batches(true, 400);
        check_split_batches("convex Q, sparse rows", make_box_problem(false, 1), 0);
        check_split_batches("convex Q, dense rows", make_box_problem(true, 1), 0);
        check_split_batches("nonconvex Q, dual rule", make_box_problem(false, 2), 0);
        check_split_batches("nonconvex Q with cones, smoothing rule",
                            make_conic_batch_problem(true, true, false, PDHCG_SPARSE_Q, -1, 0, true), 1);
        check_iteration_limits();
        check_unconstrained_split();
        check_inner_solver_modes();
        check_diagonal_psd_step();
        check_conic_split(CONE_STANDARD_SOC, false);
        check_conic_split(CONE_STANDARD_SOC, true);
        check_conic_split(CONE_PSD, false);
        check_conic_split(CONE_PSD, true);
    }
    check_diagonal_mixed_cone_step();
    check_nonconvex_diagonal_soc_step();
    check_exponential_polar_boundary();
    check_conic_batches();
    printf("fused execution: %s\n", failures ? "FAIL" : "PASS");
    return failures != 0;
}
