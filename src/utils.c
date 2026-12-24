/*
Copyright 2025 Haihao Lu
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
#include "utils.h"
#include "cone_utils.h"
#include "infeasibility.h"
#include "device_kernels.h"
#include "solver_state.h"
#include "spmv_backend.h"
#include <math.h>
#include <signal.h>
#include <string.h>
#include <time.h>
#ifdef _WIN32
#include <windows.h>
#endif

#ifndef PDHCG_VERSION
#define PDHCG_VERSION "unknown"
#endif

double monotonic_time_seconds(void)
{
#ifdef _WIN32
    LARGE_INTEGER counter, frequency;
    if (!QueryPerformanceFrequency(&frequency) || !QueryPerformanceCounter(&counter))
    {
        fprintf(stderr, "Failed to read the performance counter.\n");
        exit(EXIT_FAILURE);
    }
    return (double)counter.QuadPart / (double)frequency.QuadPart;
#else
    struct timespec now;
    if (clock_gettime(CLOCK_MONOTONIC, &now) != 0)
    {
        perror("clock_gettime");
        exit(EXIT_FAILURE);
    }
    return (double)now.tv_sec + (double)now.tv_nsec * 1e-9;
#endif
}

void *safe_malloc(size_t size)
{
    void *ptr = malloc(size);
    if (ptr == NULL)
    {
        perror("Fatal error: malloc failed");
        exit(EXIT_FAILURE);
    }
    return ptr;
}

void *safe_calloc(size_t num, size_t size)
{
    void *ptr = calloc(num, size);
    if (ptr == NULL)
    {
        perror("Fatal error: calloc failed");
        exit(EXIT_FAILURE);
    }
    return ptr;
}

void *safe_realloc(void *ptr, size_t new_size)
{
    if (new_size == 0)
    {
        free(ptr);
        return NULL;
    }
    void *tmp = realloc(ptr, new_size);
    if (!tmp)
    {
        perror("Fatal error: realloc failed");
        exit(EXIT_FAILURE);
    }
    return tmp;
}

void free_device_csr(device_sparse_matrix_csr_t *matrix)
{
    if (!matrix)
        return;
    if (matrix->row_ptr)
        DEVICE_CHECK(pdhcg_device_free(matrix->row_ptr));
    if (matrix->col_ind)
        DEVICE_CHECK(pdhcg_device_free(matrix->col_ind));
    if (matrix->val)
        DEVICE_CHECK(pdhcg_device_free(matrix->val));
    free(matrix);
}

qp_problem_t *deepcopy_problem(const qp_problem_t *prob)
{
    qp_problem_t *new_prob = (qp_problem_t *)safe_calloc(1, sizeof(qp_problem_t));

    new_prob->num_variables = prob->num_variables;
    new_prob->num_constraints = prob->num_constraints;
    new_prob->constraint_matrix_num_nonzeros = prob->constraint_matrix_num_nonzeros;
    new_prob->objective_sparse_matrix_num_nonzeros = prob->objective_sparse_matrix_num_nonzeros;
    new_prob->objective_lowrank_matrix_num_nonzeros = prob->objective_lowrank_matrix_num_nonzeros;
    new_prob->objective_constant = prob->objective_constant;
    new_prob->num_rank_lowrank_obj = prob->num_rank_lowrank_obj;

    size_t var_bytes = prob->num_variables * sizeof(double);
    size_t con_bytes = prob->num_constraints * sizeof(double);

    new_prob->variable_lower_bound = safe_malloc(var_bytes);
    new_prob->variable_upper_bound = safe_malloc(var_bytes);
    new_prob->objective_vector = safe_malloc(var_bytes);
    new_prob->constraint_lower_bound = safe_malloc(con_bytes);
    new_prob->constraint_upper_bound = safe_malloc(con_bytes);
    new_prob->affine_cone_offset = safe_malloc(con_bytes);

    if (var_bytes > 0)
    {
        memcpy(new_prob->variable_lower_bound, prob->variable_lower_bound, var_bytes);
        memcpy(new_prob->variable_upper_bound, prob->variable_upper_bound, var_bytes);
        memcpy(new_prob->objective_vector, prob->objective_vector, var_bytes);
    }
    if (con_bytes > 0)
    {
        memcpy(new_prob->constraint_lower_bound, prob->constraint_lower_bound, con_bytes);
        memcpy(new_prob->constraint_upper_bound, prob->constraint_upper_bound, con_bytes);
        memcpy(new_prob->affine_cone_offset, prob->affine_cone_offset, con_bytes);
    }
    new_prob->constraint_matrix =
        deepcopy_csr_component(prob->constraint_matrix, prob->num_constraints, prob->constraint_matrix_num_nonzeros);
    new_prob->objective_sparse_matrix = deepcopy_csr_component(
        prob->objective_sparse_matrix, prob->num_variables, prob->objective_sparse_matrix_num_nonzeros);
    new_prob->objective_lowrank_matrix = deepcopy_csr_component(
        prob->objective_lowrank_matrix, prob->num_rank_lowrank_obj, prob->objective_lowrank_matrix_num_nonzeros);

    new_prob->objective_lowrank_middle_matrix =
        deepcopy_csr_component(prob->objective_lowrank_middle_matrix,
                               prob->num_rank_lowrank_obj,
                               prob->objective_lowrank_middle_matrix_num_nonzeros);
    new_prob->objective_lowrank_middle_matrix_num_nonzeros = prob->objective_lowrank_middle_matrix_num_nonzeros;

    if (prob->primal_start)
    {
        new_prob->primal_start = safe_malloc(var_bytes);
        memcpy(new_prob->primal_start, prob->primal_start, var_bytes);
    }
    if (prob->dual_start)
    {
        new_prob->dual_start = safe_malloc(con_bytes);
        memcpy(new_prob->dual_start, prob->dual_start, con_bytes);
    }

    new_prob->num_quadratic_constraints = prob->num_quadratic_constraints;
    if (prob->num_quadratic_constraints > 0)
    {
        size_t K = (size_t)prob->num_quadratic_constraints;
        size_t nnz = (size_t)prob->quadratic_constraint_offsets[K];
        new_prob->quadratic_constraint_row_indices = safe_malloc(K * sizeof(int));
        new_prob->quadratic_constraint_offsets = safe_malloc((K + 1) * sizeof(int));
        memcpy(new_prob->quadratic_constraint_row_indices, prob->quadratic_constraint_row_indices, K * sizeof(int));
        memcpy(new_prob->quadratic_constraint_offsets, prob->quadratic_constraint_offsets, (K + 1) * sizeof(int));
        if (nnz > 0)
        {
            new_prob->quadratic_constraint_rows = safe_malloc(nnz * sizeof(int));
            new_prob->quadratic_constraint_cols = safe_malloc(nnz * sizeof(int));
            new_prob->quadratic_constraint_values = safe_malloc(nnz * sizeof(double));
            memcpy(new_prob->quadratic_constraint_rows, prob->quadratic_constraint_rows, nnz * sizeof(int));
            memcpy(new_prob->quadratic_constraint_cols, prob->quadratic_constraint_cols, nnz * sizeof(int));
            memcpy(new_prob->quadratic_constraint_values, prob->quadratic_constraint_values, nnz * sizeof(double));
        }
    }

    new_prob->num_original_variables = prob->num_original_variables;
    cone_blocks_clone(&new_prob->cones, &prob->cones);
    cone_blocks_clone(&new_prob->affine_cones, &prob->affine_cones);

    return new_prob;
}

qp_problem_t *create_problem_with_dummy_constraint(const qp_problem_t *prob)
{
    if (prob == NULL)
        return NULL;

    qp_problem_t *new_prob = deepcopy_problem(prob);

    new_prob->num_constraints = 1;
    new_prob->constraint_matrix_num_nonzeros = 1;

    if (new_prob->constraint_matrix == NULL)
    {
        new_prob->constraint_matrix = (CsrComponent *)malloc(sizeof(CsrComponent));
    }
    else
    {
        free(new_prob->constraint_matrix->row_ptr);
        free(new_prob->constraint_matrix->col_ind);
        free(new_prob->constraint_matrix->val);
    }

    new_prob->constraint_matrix->row_ptr = (int *)malloc(2 * sizeof(int));
    new_prob->constraint_matrix->row_ptr[0] = 0;
    new_prob->constraint_matrix->row_ptr[1] = 1;

    new_prob->constraint_matrix->col_ind = (int *)malloc(1 * sizeof(int));
    new_prob->constraint_matrix->col_ind[0] = 0;

    new_prob->constraint_matrix->val = (double *)malloc(1 * sizeof(double));
    new_prob->constraint_matrix->val[0] = 1.0;

    if (new_prob->constraint_lower_bound)
        free(new_prob->constraint_lower_bound);
    if (new_prob->constraint_upper_bound)
        free(new_prob->constraint_upper_bound);

    new_prob->constraint_lower_bound = (double *)malloc(1 * sizeof(double));
    new_prob->constraint_lower_bound[0] = -INFINITY;

    new_prob->constraint_upper_bound = (double *)malloc(1 * sizeof(double));
    new_prob->constraint_upper_bound[0] = INFINITY;

    free(new_prob->affine_cone_offset);
    new_prob->affine_cone_offset = (double *)calloc(1, sizeof(double));

    if (new_prob->dual_start != NULL)
    {
        free(new_prob->dual_start);
    }
    new_prob->dual_start = (double *)calloc(1, sizeof(double));

    return new_prob;
}

void compute_interaction_and_movement(pdhg_solver_state_t *state, double *interaction, double *movement)
{
    double dual_norm, primal_norm, cross_term;

    DEVICE_CHECK(
        pdhcg_device_nrm2(state->blas_handle, state->num_constraints, state->delta_dual_solution, 1, &dual_norm));
    DEVICE_CHECK(
        pdhcg_device_nrm2(state->blas_handle, state->num_variables, state->delta_primal_solution, 1, &primal_norm));
    *movement = 0.5 * (primal_norm * primal_norm * state->primal_weight + dual_norm * dual_norm / state->primal_weight);

    DEVICE_CHECK(pdhcg_device_dot(state->blas_handle,
                                  state->num_variables,
                                  state->dual_product,
                                  1,
                                  state->delta_primal_solution,
                                  1,
                                  &cross_term));
    *interaction = fabs(cross_term);
}

const char *termination_reason_to_string(termination_reason_t reason)
{
    switch (reason)
    {
        case TERMINATION_REASON_OPTIMAL:
            return "OPTIMAL";
        case TERMINATION_REASON_PRIMAL_INFEASIBLE:
            return "PRIMAL_INFEASIBLE";
        case TERMINATION_REASON_DUAL_INFEASIBLE:
            return "DUAL_INFEASIBLE";
        case TERMINATION_REASON_INFEASIBLE_OR_UNBOUNDED:
            return "INFEASIBLE_OR_UNBOUNDED";
        case TERMINATION_REASON_TIME_LIMIT:
            return "TIME_LIMIT";
        case TERMINATION_REASON_ITERATION_LIMIT:
            return "ITERATION_LIMIT";
        case TERMINATION_REASON_UNSPECIFIED:
            return "UNSPECIFIED";
        case TERMINATION_REASON_USER_INTERRUPT:
            return "USER_INTERRUPT";
        case TERMINATION_REASON_FEAS_POLISH_SUCCESS:
            return "FEAS_POLISH_SUCCESS";
        default:
            return "UNKNOWN";
    }
}

const char *problem_type_to_string(problem_type_t type)
{
    switch (type)
    {
        case LP:
            return "LP";
        case CONVEX_QP:
            return "CONVEX_QP";
        case NONCONVEX_QP:
            return "NONCONVEX_QP";
        case CONVEX_QCQP:
            return "CONVEX_QCQP";
        default:
            return "UNKNOWN_PROBLEM_TYPE";
    }
}

const char *quad_obj_type_to_string(quad_obj_type_t type)
{
    switch (type)
    {
        case PDHCG_NON_Q:
            return "No Q (Linear)";
        case PDHCG_DIAG_Q:
            return "Diagonal Q";
        case PDHCG_SPARSE_Q:
            return "Sparse Q";
        case PDHCG_LOW_RANK_Q:
            return "Low Rank Q";
        case PDHCG_LOW_RANK_PLUS_SPARSE_Q:
            return "Low Rank + Sparse Q";
        default:
            return "UNKNOWN_Q_TYPE";
    }
}

bool optimality_criteria_met(const pdhg_solver_state_t *state, double rel_opt_tol, double rel_feas_tol)
{
#ifdef PDHCG_ABSOLUTE_ONLY_TERMINATION
    return state->absolute_dual_residual < rel_feas_tol && state->absolute_primal_residual < rel_feas_tol &&
        state->objective_gap < rel_opt_tol;
#else
    return state->relative_dual_residual < rel_feas_tol && state->relative_primal_residual < rel_feas_tol &&
        state->relative_objective_gap < rel_opt_tol;
#endif
}

extern volatile sig_atomic_t g_pdhcg_cancel_request;

void check_termination_criteria(pdhg_solver_state_t *solver_state, const termination_criteria_t *criteria)
{
    if (g_pdhcg_cancel_request)
    {
        solver_state->termination_reason = TERMINATION_REASON_USER_INTERRUPT;
        return;
    }

    if (optimality_criteria_met(solver_state, criteria->eps_optimal_relative, criteria->eps_feasible_relative))
    {
        solver_state->termination_reason = TERMINATION_REASON_OPTIMAL;
        return;
    }
    termination_reason_t infeasibility = check_infeasibility_criteria(solver_state, criteria->eps_infeasible);
    if (infeasibility != TERMINATION_REASON_UNSPECIFIED)
    {
        solver_state->termination_reason = infeasibility;
        return;
    }
    if (solver_state->total_count >= criteria->iteration_limit)
    {
        solver_state->termination_reason = TERMINATION_REASON_ITERATION_LIMIT;
        return;
    }
    if (solver_state->cumulative_time_sec >= criteria->time_sec_limit)
    {
        solver_state->termination_reason = TERMINATION_REASON_TIME_LIMIT;
        return;
    }
}

/* Checks are denser over the first five periods. One still ends the first period, for the first restart. */
int check_interval(int total_count, int termination_evaluation_frequency)
{
    const int period = termination_evaluation_frequency;
    int interval = period;
    if (period > 40 && total_count / 5 < period)
        interval = period / 5 > 40 ? period / 5 : 40;
    if (total_count < period && interval > period - total_count)
        interval = period - total_count;
    return interval;
}

bool should_do_adaptive_restart(pdhg_solver_state_t *solver_state,
                                const restart_parameters_t *restart_params,
                                int termination_evaluation_frequency)
{
    /* The phases of nonconvex Q count restarts, so those keep the full period. */
    const split_context_t *split = solver_state->inner_solver->split;
    if (split && split->nonconvex && solver_state->total_count % termination_evaluation_frequency != 0)
        return false;

    bool do_restart = false;
    if (solver_state->total_count == termination_evaluation_frequency)
    {
        do_restart = true;
    }
    else if (solver_state->total_count > termination_evaluation_frequency)
    {
        if (solver_state->fixed_point_error <=
            restart_params->sufficient_reduction_for_restart * solver_state->initial_fixed_point_error)
        {
            do_restart = true;
        }
        if (solver_state->fixed_point_error <=
            restart_params->necessary_reduction_for_restart * solver_state->initial_fixed_point_error)
        {
            if (solver_state->fixed_point_error > solver_state->last_trial_fixed_point_error)
            {
                do_restart = true;
            }
        }
        if (solver_state->inner_count >= restart_params->artificial_restart_threshold * solver_state->total_count)
        {
            do_restart = true;
        }
    }
    solver_state->last_trial_fixed_point_error = solver_state->fixed_point_error;
    return do_restart;
}

void set_default_parameters(pdhg_parameters_t *params)
{
    params->curtis_reid_iterations = 0;
    params->l_inf_ruiz_iterations = 10;
    params->has_pock_chambolle_alpha = true;
    params->pock_chambolle_alpha = 1.0;
    params->bound_objective_rescaling = true;
    params->use_cone_preserving_scaling = true;
    params->verbose = 1;
    params->num_threads = 0;
    params->device = NULL;
    params->termination_evaluation_frequency = 200;
    params->feasibility_polishing = false;
    params->reflection_coefficient = 1.0;
    params->non_diagonal_quadratic_mode = NON_DIAGONAL_QUADRATIC_SPLIT;
    params->exact_dual_block = true;
    params->presolve = false;

    params->sv_max_iter = 5000;
    params->sv_tol = 1e-4;

    params->termination_criteria.eps_optimal_relative = 1e-4;
    params->termination_criteria.eps_feasible_relative = 1e-4;
    params->termination_criteria.eps_infeasible = 1e-10;
    params->termination_criteria.time_sec_limit = 3600.0;
    params->termination_criteria.iteration_limit = INT32_MAX;
    params->termination_criteria.eps_feas_polish_relative = 1e-6;

    params->restart_params.artificial_restart_threshold = 0.36;
    params->restart_params.sufficient_reduction_for_restart = 0.2;
    params->restart_params.necessary_reduction_for_restart = 0.8;
    params->restart_params.k_p = 0.99;
    params->restart_params.k_i = 0.01;
    params->restart_params.k_d = 0.0;
    params->restart_params.i_smooth = 0.3;

    params->optimality_norm = NORM_TYPE_L_INF;

    params->inner_solver_parameters.iteration_limit = 1000;
    params->inner_solver_parameters.initial_tolerance = 1e-3;
    params->inner_solver_parameters.min_tolerance = 1e-9;

    params->grid_size.decided = false;
    params->grid_size.row_dims = 0;
    params->grid_size.col_dims = 0;
    params->partition_method = NNZ_BALANCE_PARTITION;
    params->permute_method = BLOCK_RANDOM_PERMUTATION;
    params->permute_block_size = 256;

    params->diag_jacobi_precond = true;
    params->default_cone_type = CONE_ROTATED_SOC;
}

#define PRINT_DIFF_INT(name, current, default_val)                                                                     \
    do                                                                                                                 \
    {                                                                                                                  \
        if ((current) != (default_val))                                                                                \
        {                                                                                                              \
            printf("  %-18s : %d\n", name, current);                                                                   \
        }                                                                                                              \
    } while (0)

#define PRINT_DIFF_DBL(name, current, default_val)                                                                     \
    do                                                                                                                 \
    {                                                                                                                  \
        if (fabs((current) - (default_val)) > 1e-9)                                                                    \
        {                                                                                                              \
            printf("  %-18s : %.1e\n", name, (double)(current));                                                       \
        }                                                                                                              \
    } while (0)

#define PRINT_DIFF_BOOL(name, current, default_val)                                                                    \
    do                                                                                                                 \
    {                                                                                                                  \
        if ((current) != (default_val))                                                                                \
        {                                                                                                              \
            printf("  %-18s : %s\n", name, (current) ? "on" : "off");                                                  \
        }                                                                                                              \
    } while (0)

static void print_centered(const char *text)
{
    int padding = (96 + (int)strlen(text)) / 2;
    printf("%*s\n", padding, text);
}

void print_initial_info(const pdhg_parameters_t *params, const qp_problem_t *problem)
{
    pdhg_parameters_t default_params;
    set_default_parameters(&default_params);
    if (params->verbose < 2)
    {
        return;
    }

    const char *line = "---------------------------------------------------------"
                       "------------------------------------------";

    printf("%s\n", line);

    print_centered("PDHCG");
    print_centered("A First-Order Solver for Convex Quadratic and Conic Programs");
    print_centered("(c) Hongpei Li, 2026");
    print_centered("Contact: ishongpeili@gmail.com");
    printf("\n");

    printf("%s\n", line);

    printf("problem: %d rows, %d columns, %d nonzeros\n",
           problem->num_constraints,
           problem->num_variables,
           problem->constraint_matrix_num_nonzeros);
    if (problem->cones.num_cones > 0)
    {
        int fixed_slots = 0;
        if (problem->cones.is_fixed)
        {
            for (int i = 0; i < problem->num_variables; ++i)
                fixed_slots += problem->cones.is_fixed[i] != 0;
        }
        printf("         + %d cone block(s), %d fixed slot(s)\n", problem->cones.num_cones, fixed_slots);
    }
    if (problem->num_quadratic_constraints > 0)
    {
        printf("         + %d quadratic constraint(s), %d Q-nnz total\n",
               problem->num_quadratic_constraints,
               problem->quadratic_constraint_offsets[problem->num_quadratic_constraints]);
    }

    printf("settings:\n");
    printf("  iter_limit         : %d\n", params->termination_criteria.iteration_limit);
    printf("  time_limit         : %.2f sec\n", params->termination_criteria.time_sec_limit);
    printf("  eps_opt            : %.1e\n", params->termination_criteria.eps_optimal_relative);
    printf("  eps_feas           : %.1e\n", params->termination_criteria.eps_feasible_relative);
    printf("  eps_infeasible     : %.1e\n", params->termination_criteria.eps_infeasible);
    printf("  compute device     : %s\n", pdhcg_device_name());
    printf("  spmv backend       : %s\n", pdhcg_use_spmvop_by_default() ? "SpMVOp" : "SpMV");
    if (params->optimality_norm != default_params.optimality_norm)
    {
        printf("  optimality_norm    : %s\n", params->optimality_norm == NORM_TYPE_L_INF ? "L_inf" : "L2");
    }
    if (params->non_diagonal_quadratic_mode == NON_DIAGONAL_QUADRATIC_INNER)
        printf("  non_diag_q_mode    : inner\n");
    PRINT_DIFF_BOOL("exact_dual_block", params->exact_dual_block, default_params.exact_dual_block);

    PRINT_DIFF_INT("curtis_reid_iter", params->curtis_reid_iterations, default_params.curtis_reid_iterations);
    PRINT_DIFF_INT("num_threads", params->num_threads, default_params.num_threads);
    PRINT_DIFF_INT("l_inf_ruiz_iter", params->l_inf_ruiz_iterations, default_params.l_inf_ruiz_iterations);
    PRINT_DIFF_DBL("pock_chambolle_alpha", params->pock_chambolle_alpha, default_params.pock_chambolle_alpha);
    PRINT_DIFF_BOOL(
        "has_pock_chambolle_alpha", params->has_pock_chambolle_alpha, default_params.has_pock_chambolle_alpha);
    PRINT_DIFF_BOOL("bound_obj_rescaling", params->bound_objective_rescaling, default_params.bound_objective_rescaling);
    PRINT_DIFF_BOOL(
        "use_cone_preserving_scaling", params->use_cone_preserving_scaling, default_params.use_cone_preserving_scaling);
    PRINT_DIFF_INT("sv_max_iter", params->sv_max_iter, default_params.sv_max_iter);
    PRINT_DIFF_DBL("sv_tol", params->sv_tol, default_params.sv_tol);
    PRINT_DIFF_INT(
        "evaluation_freq", params->termination_evaluation_frequency, default_params.termination_evaluation_frequency);
    PRINT_DIFF_BOOL("feasibility_polishing", params->feasibility_polishing, default_params.feasibility_polishing);
    PRINT_DIFF_DBL("eps_feas_polish_relative",
                   params->termination_criteria.eps_feas_polish_relative,
                   default_params.termination_criteria.eps_feas_polish_relative);
}

#undef PRINT_DIFF_INT
#undef PRINT_DIFF_DBL
#undef PRINT_DIFF_BOOL

void pdhg_final_log(const pdhcg_result_t *result, const pdhg_parameters_t *params)
{
    if (params->verbose >= 2)
    {
        printf("-------------------------------------------------------------------"
               "----------"
               "----------------------\n");
    }
    if (params->verbose < 1)
        return;
    printf("Solution Summary\n");
    printf("  Status             : %s\n", termination_reason_to_string(result->termination_reason));
    printf("  Solve time         : %.3g sec\n", result->cumulative_time_sec);
    printf("  Iterations         : %d\n", result->total_count);
    if (result->total_inner_count > 0)
    {
        printf("  Inner Iterations   : %d\n", result->total_inner_count);
    }
    printf("  Primal objective   : %.10g\n", result->primal_objective_value);
    printf("  Dual objective     : %.10g\n", result->dual_objective_value);
    printf("  Objective gap      : %.3e\n", result->relative_objective_gap);
    printf("  Primal infeas      : %.3e\n", result->relative_primal_residual);
    printf("  Dual infeas        : %.3e\n", result->relative_dual_residual);
}

void display_iteration_stats(const pdhg_solver_state_t *state, int verbose)
{
    if (verbose < 2)
    {
        return;
    }
    if (state->total_count % get_print_frequency(state->total_count) == 0)
    {
        printf("%6d %7d %.1e | %8.1e  %8.1e | %.1e %.1e %.1e | %.1e %.1e %.1e \n",
               state->total_count,
               state->inner_solver->total_count,
               state->cumulative_time_sec,
               state->primal_objective_value,
               state->dual_objective_value,
               state->absolute_primal_residual,
               state->absolute_dual_residual,
               state->objective_gap,
               state->relative_primal_residual,
               state->relative_dual_residual,
               state->relative_objective_gap);
    }
}

int get_print_frequency(int iter)
{
    int step = 10;
    long long threshold = 1000;

    while (iter >= threshold)
    {
        step *= 10;
        threshold *= 10;
    }
    return step;
}

double get_vector_inf_norm(pdhcg_device_blas_t handle, int n, const double *x_d)
{
    if (n <= 0)
        return 0.0;

    int index = 1;

    DEVICE_CHECK(pdhcg_device_iamax(handle, n, x_d, 1, &index));

    if (index < 1 || index > n)
        return 0.0;

    double max_val = 0.0;
    DEVICE_CHECK(pdhcg_device_copy(&max_val, x_d + (index - 1), sizeof(double), PDHCG_COPY_DEVICE_TO_HOST));

    if (!isfinite(max_val))
        return INFINITY;

    return fabs(max_val);
}

double get_vector_sum(pdhcg_device_blas_t handle, int n, double *ones_d, const double *x_d)
{
    if (n <= 0)
        return 0.0;

    double sum;
    DEVICE_CHECK(pdhcg_device_dot(handle, n, x_d, 1, ones_d, 1, &sum));
    return sum;
}

// helper function to allocate and fill or copy an array
void fill_or_copy(double **dst, int n, const double *src, double fill_val)
{
    *dst = (double *)safe_malloc((size_t)n * sizeof(double));
    if (src)
        memcpy(*dst, src, (size_t)n * sizeof(double));
    else
        for (int i = 0; i < n; ++i)
            (*dst)[i] = fill_val;
}

// convert dense → CSR
int dense_to_csr(const matrix_desc_t *desc, int **row_ptr, int **col_ind, double **vals, int *nnz_out)
{
    int m = desc->m, n = desc->n;
    double tol = (desc->zero_tolerance > 0) ? desc->zero_tolerance : 1e-12;

    // count nnz
    int nnz = 0;
    for (int i = 0; i < m * n; ++i)
    {
        if (fabs(desc->data.dense.A[i]) > tol)
            ++nnz;
    }

    // allocate
    *row_ptr = (int *)safe_malloc((size_t)(m + 1) * sizeof(int));
    *col_ind = (int *)safe_malloc((size_t)nnz * sizeof(int));
    *vals = (double *)safe_malloc((size_t)nnz * sizeof(double));

    // fill
    int nz = 0;
    for (int i = 0; i < m; ++i)
    {
        (*row_ptr)[i] = nz;
        for (int j = 0; j < n; ++j)
        {
            double v = desc->data.dense.A[i * n + j];
            if (fabs(v) > tol)
            {
                (*col_ind)[nz] = j;
                (*vals)[nz] = v;
                ++nz;
            }
        }
    }
    (*row_ptr)[m] = nz;
    *nnz_out = nz;
    return 0;
}

// convert CSC → CSR
int csc_to_csr(const matrix_desc_t *desc, int **row_ptr, int **col_ind, double **vals, int *nnz_out)
{
    const int m = desc->m, n = desc->n;
    const int *col_ptr = desc->data.csc.col_ptr;
    const int *row_ind = desc->data.csc.row_ind;
    const double *v = desc->data.csc.vals;

    const double tol = (desc->zero_tolerance > 0) ? desc->zero_tolerance : 0.0;

    // count entries per row
    *row_ptr = (int *)safe_malloc((size_t)(m + 1) * sizeof(int));
    for (int i = 0; i <= m; ++i)
        (*row_ptr)[i] = 0;

    // count nnz
    int eff_nnz = 0;
    for (int j = 0; j < n; ++j)
    {
        for (int k = col_ptr[j]; k < col_ptr[j + 1]; ++k)
        {
            int ri = row_ind[k];
            if (ri < 0 || ri >= m)
            {
                fprintf(stderr, "[interface] CSC: row index out of range\n");
                return -1;
            }
            double val = v[k];
            if (tol > 0 && fabs(val) <= tol)
                continue;
            ++((*row_ptr)[ri + 1]);
            ++eff_nnz;
        }
    }

    // exclusive scan
    for (int i = 0; i < m; ++i)
        (*row_ptr)[i + 1] += (*row_ptr)[i];

    // allocate
    *col_ind = (int *)safe_malloc((size_t)eff_nnz * sizeof(int));
    *vals = (double *)safe_malloc((size_t)eff_nnz * sizeof(double));

    // next position to fill in each row
    int *next = (int *)safe_malloc((size_t)m * sizeof(int));
    for (int i = 0; i < m; ++i)
        next[i] = (*row_ptr)[i];

    // fill column indices and values
    for (int j = 0; j < n; ++j)
    {
        for (int k = col_ptr[j]; k < col_ptr[j + 1]; ++k)
        {
            int ri = row_ind[k];
            double val = v[k];
            if (tol > 0 && fabs(val) <= tol)
                continue;
            int pos = next[ri]++;
            (*col_ind)[pos] = j;
            (*vals)[pos] = val;
        }
    }

    free(next);
    *nnz_out = eff_nnz;
    return 0;
}

// convert COO → CSR
int coo_to_csr(const matrix_desc_t *desc, int **row_ptr, int **col_ind, double **vals, int *nnz_out)
{
    const int m = desc->m, n = desc->n;
    const int nnz_in = desc->data.coo.nnz;
    const int *r = desc->data.coo.row_ind;
    const int *c = desc->data.coo.col_ind;
    const double *v = desc->data.coo.vals;
    const double tol = (desc->zero_tolerance > 0) ? desc->zero_tolerance : 0.0;

    // count nnz
    int nnz = 0;
    if (tol > 0)
    {
        for (int k = 0; k < nnz_in; ++k)
            if (fabs(v[k]) > tol)
                ++nnz;
    }
    else
    {
        nnz = nnz_in;
    }

    *row_ptr = (int *)safe_malloc((size_t)(m + 1) * sizeof(int));
    *col_ind = (int *)safe_malloc((size_t)nnz * sizeof(int));
    *vals = (double *)safe_malloc((size_t)nnz * sizeof(double));

    // count entries per row
    for (int i = 0; i <= m; ++i)
        (*row_ptr)[i] = 0;
    if (tol > 0)
    {
        for (int k = 0; k < nnz_in; ++k)
            if (fabs(v[k]) > tol)
            {
                int ri = r[k];
                if (ri < 0 || ri >= m)
                {
                    fprintf(stderr, "[interface] COO: row index out of range\n");
                    return -1;
                }
                ++((*row_ptr)[ri + 1]);
            }
    }
    else
    {
        for (int k = 0; k < nnz_in; ++k)
        {
            int ri = r[k];
            if (ri < 0 || ri >= m)
            {
                fprintf(stderr, "[interface] COO: row index out of range\n");
                return -1;
            }
            ++((*row_ptr)[ri + 1]);
        }
    }

    // exclusive scan
    for (int i = 0; i < m; ++i)
        (*row_ptr)[i + 1] += (*row_ptr)[i];

    // next position to fill in each row
    int *next = (int *)safe_malloc((size_t)m * sizeof(int));
    for (int i = 0; i < m; ++i)
        next[i] = (*row_ptr)[i];

    // fill column indices and values
    if (tol > 0)
    {
        for (int k = 0; k < nnz_in; ++k)
        {
            if (fabs(v[k]) <= tol)
                continue;
            int ri = r[k], cj = c[k];
            if (cj < 0 || cj >= n)
            {
                fprintf(stderr, "[interface] COO: col index out of range\n");
                free(next);
                return -1;
            }
            int pos = next[ri]++;
            (*col_ind)[pos] = cj;
            (*vals)[pos] = v[k];
        }
    }
    else
    {
        for (int k = 0; k < nnz_in; ++k)
        {
            int ri = r[k], cj = c[k];
            if (cj < 0 || cj >= n)
            {
                fprintf(stderr, "[interface] COO: col index out of range\n");
                free(next);
                return -1;
            }
            int pos = next[ri]++;
            (*col_ind)[pos] = cj;
            (*vals)[pos] = v[k];
        }
    }

    free(next);
    *nnz_out = nnz;
    return 0;
}

CsrComponent *deepcopy_csr_component(const CsrComponent *src, size_t num_rows, size_t nnz)
{
    if (!src)
        return NULL;
    if (!src->row_ptr && nnz == 0)
    {
        return NULL;
    }
    CsrComponent *copy = (CsrComponent *)safe_calloc(1, sizeof(CsrComponent));

    size_t row_ptr_size = (num_rows + 1) * sizeof(int);
    size_t col_ind_size = nnz * sizeof(int);
    size_t val_size = nnz * sizeof(double);

    copy->row_ptr = (int *)safe_calloc(num_rows + 1, sizeof(int));
    copy->col_ind = (int *)safe_malloc(col_ind_size);
    copy->val = (double *)safe_malloc(val_size);

    memcpy(copy->row_ptr, src->row_ptr, row_ptr_size);
    if (nnz > 0)
    {
        memcpy(copy->col_ind, src->col_ind, col_ind_size);
        memcpy(copy->val, src->val, val_size);
    }

    return copy;
}

quad_obj_type_t detect_q_type(const CsrComponent *sparse_component,
                              const CsrComponent *low_rank_component,
                              int num_rows_sparse,
                              int num_rows_low_rank)
{
    bool has_sparse = sparse_component && sparse_component->row_ptr && sparse_component->col_ind;
    bool has_low_rank = low_rank_component && low_rank_component->row_ptr && low_rank_component->col_ind;

    if (!has_sparse && !has_low_rank)
    {
        return PDHCG_NON_Q;
    }

    int nnz_sparse = has_sparse ? sparse_component->row_ptr[num_rows_sparse] - sparse_component->row_ptr[0] : 0;
    int nnz_low_rank =
        has_low_rank ? low_rank_component->row_ptr[num_rows_low_rank] - low_rank_component->row_ptr[0] : 0;

    if (nnz_sparse == 0 && nnz_low_rank == 0)
    {
        return PDHCG_NON_Q;
    }

    if (nnz_low_rank > 0)
    {
        if (nnz_sparse > 0)
        {
            return PDHCG_LOW_RANK_PLUS_SPARSE_Q;
        }
        else
        {
            return PDHCG_LOW_RANK_Q;
        }
    }
    else
    {
        for (int i = 0; i < num_rows_sparse; ++i)
        {
            int row_start = sparse_component->row_ptr[i];
            int row_end = sparse_component->row_ptr[i + 1];

            for (int k = row_start; k < row_end; ++k)
            {
                int j = sparse_component->col_ind[k];
                if (i != j)
                {
                    return PDHCG_SPARSE_Q;
                }
            }
        }
        return PDHCG_DIAG_Q;
    }
}

void ensure_objective_matrix_initialized(qp_problem_t *prob)
{
    if (!prob)
        return;
    if (prob->objective_sparse_matrix == NULL)
    {
        prob->objective_sparse_matrix = (CsrComponent *)safe_malloc(sizeof(CsrComponent));

        prob->objective_sparse_matrix->row_ptr = NULL;
        prob->objective_sparse_matrix->col_ind = NULL;
        prob->objective_sparse_matrix->val = NULL;
    }

    if (prob->objective_sparse_matrix->row_ptr == NULL)
    {
        prob->objective_sparse_matrix->row_ptr = (int *)safe_calloc(prob->num_variables + 1, sizeof(int));
    }
    if (prob->objective_lowrank_matrix == NULL)
    {
        prob->objective_lowrank_matrix = (CsrComponent *)safe_malloc(sizeof(CsrComponent));

        prob->objective_lowrank_matrix->row_ptr = NULL;
        prob->objective_lowrank_matrix->col_ind = NULL;
        prob->objective_lowrank_matrix->val = NULL;
    }

    if (prob->objective_lowrank_matrix->row_ptr == NULL)
    {
        prob->objective_lowrank_matrix->row_ptr = (int *)safe_calloc(prob->num_variables + 1, sizeof(int));
    }
}
