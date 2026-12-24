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

#include "solver.h"
#include "infeasibility.h"
#include "internal_types.h"
#include "pdhcg.h"
#include "pdhg_core_op.h"
#include "preprocess.h"
#include "presolve_wrapper.h"
#include "qcqp_transform.h"
#include "solver_state.h"
#include "utils.h"
#include <math.h>
#include <stdbool.h>
#include <stdio.h>

/* Solves a problem without quadratic constraints, as it is given. */
static pdhcg_result_t *solve_model(const pdhg_parameters_t *params, const qp_problem_t *problem)
{
    qp_problem_t *preprocessed_problem = preprocess_conic_problem(problem);
    if (!preprocessed_problem)
        return NULL;
    const qp_problem_t *working_problem = preprocessed_problem;
    bool working_problem_needs_free = false;

    if (working_problem->num_constraints == 0 || working_problem->constraint_matrix == NULL)
    {
        working_problem = create_problem_with_dummy_constraint(working_problem);
        working_problem_needs_free = true;
    }

    qp_problem_t *device_problem = convert_problem_to_device(working_problem, NULL);
    pdhg_solver_state_t *state = initialize_solver_state(params, working_problem, device_problem, NULL);
    free_device_problem(device_problem);

    if (state->quadratic_objective_term->nonconvexity < 0)
    {
        state->inner_solver->iteration_limit = 1;
    }

    initialize_step_size_and_primal_weight(state, params);
    const double start_time = monotonic_time_seconds();
    while (true)
    {
        /* Conic residuals reuse the delta vectors; check the batch's fixed-point
           direction before evaluating ordinary optimality residuals. */
        if (state->total_count > 0)
            compute_infeasibility_information(state, params->termination_criteria.eps_infeasible);
        compute_residual(state, params->optimality_norm);
        state->cumulative_time_sec = monotonic_time_seconds() - start_time;

        check_termination_criteria(state, &params->termination_criteria);
        display_iteration_stats(state, params->verbose);
        if (state->termination_reason != TERMINATION_REASON_UNSPECIFIED)
            break;

        bool do_restart = state->inner_solver->mode != INNER_SOLVER_DUAL_BLOCK &&
            should_do_adaptive_restart(state, &params->restart_params, params->termination_evaluation_frequency);
        int iterations = params->termination_criteria.iteration_limit - state->total_count;
        int interval = check_interval(state->total_count, params->termination_evaluation_frequency);
        if (iterations > interval)
            iterations = interval;
        if (do_restart)
            perform_restart(state, params);

        pdhg_iterations(state, params, 1);
        --iterations;
        if (do_restart || iterations == 0)
        {
            compute_fixed_point_error(state);
            if (do_restart)
                state->initial_fixed_point_error = state->fixed_point_error;
        }
        if (iterations > 0)
        {
            pdhg_iterations(state, params, iterations);
            compute_fixed_point_error(state);
        }
    }

    // if (params->feasibility_polishing &&
    //     state->termination_reason != TERMINATION_REASON_DUAL_INFEASIBLE &&
    //     state->termination_reason != TERMINATION_REASON_PRIMAL_INFEASIBLE) {
    //   feasibility_polish(params, state);
    // }

    pdhcg_result_t *result = create_result_from_state(state, problem);
    postprocess_conic_solution(result, problem);

    if (working_problem_needs_free)
        qp_problem_free((qp_problem_t *)working_problem);
    pdhg_solver_state_free(state);
    free_preprocessed_conic_problem(preprocessed_problem, problem);
    return result;
}

void pdhcg_resume_problem(const pdhcg_result_t *recovered,
                          const qp_problem_t *original,
                          const pdhg_parameters_t *params,
                          qp_problem_t *resumed,
                          pdhg_parameters_t *remaining)
{
    *resumed = *original;
    resumed->primal_start = recovered->primal_solution;
    resumed->dual_start = recovered->dual_solution;
    *remaining = *params;
    remaining->termination_criteria.iteration_limit -= recovered->total_count;
    remaining->termination_criteria.time_sec_limit -= recovered->cumulative_time_sec;
}

pdhcg_result_t *pdhcg_join_results(pdhcg_result_t *recovered, pdhcg_result_t *resumed)
{
    if (!resumed)
        return recovered;
    resumed->total_count += recovered->total_count;
    resumed->total_inner_count += recovered->total_inner_count;
    resumed->rescaling_time_sec += recovered->rescaling_time_sec;
    resumed->cumulative_time_sec += recovered->cumulative_time_sec;
    resumed->num_reduced_variables = recovered->num_reduced_variables;
    resumed->num_reduced_constraints = recovered->num_reduced_constraints;
    resumed->num_reduced_nonzeros = recovered->num_reduced_nonzeros;
    resumed->presolve_time = recovered->presolve_time;
    resumed->presolve_status = recovered->presolve_status;
    pdhcg_result_free(recovered);
    return resumed;
}

bool pdhcg_reformulate(const qp_problem_t *given, const pdhg_parameters_t *params, reformulation_t *reformulation)
{
    *reformulation = (reformulation_t){.given = given, .problem = given};
    if (given->num_quadratic_constraints > 0)
    {
        qp_problem_t *conic = qcqp_to_socp_qp(given, params->default_cone_type);
        if (!conic)
            return false;
        if (params->verbose >= 1)
            fprintf(stderr,
                    "[QCQP] %d quadratic constraint(s) reformulated; %d vars, %d rows, %d nnz.\n",
                    given->num_quadratic_constraints,
                    conic->num_variables,
                    conic->num_constraints,
                    conic->constraint_matrix_num_nonzeros);
        reformulation->conic = conic;
        reformulation->problem = conic;
    }
    reformulation->placement = place_balls_on_variables(reformulation->problem);
    if (reformulation->placement)
        reformulation->problem = reformulation->placement->problem;
    return true;
}

void pdhcg_restore_result(pdhcg_result_t *result, const reformulation_t *reformulation)
{
    const qp_problem_t *conic = reformulation->conic ? reformulation->conic : reformulation->given;
    restore_placed_balls(result, conic, reformulation->placement);
    restore_qcqp_result(result, reformulation->given, reformulation->conic);
}

void pdhcg_reformulation_free(reformulation_t *reformulation)
{
    ball_placement_free(reformulation->placement);
    qp_problem_free(reformulation->conic);
}

pdhcg_result_t *optimize(const pdhg_parameters_t *input_params, const qp_problem_t *original_problem)
{
    pdhg_parameters_t copyed_params = *input_params;
    pdhg_parameters_t *params = &copyed_params;

    print_initial_info(input_params, original_problem);

    reformulation_t reformulation;
    if (!pdhcg_reformulate(original_problem, params, &reformulation))
        return NULL;
    original_problem = reformulation.problem;

    pdhcg_presolve_info_t *presolve_info = NULL;
    const qp_problem_t *working_problem = original_problem;

    if (params->presolve && pdhcg_presolve_available())
    {
        presolve_info = pdhcg_presolve(original_problem, params);
        if (presolve_info)
        {
            if (presolve_info->problem_solved_during_presolve)
            {
                pdhcg_result_t *result = pdhcg_create_result_from_presolve(presolve_info, original_problem);
                pdhcg_restore_result(result, &reformulation);
                if (result)
                {
                    pdhg_final_log(result, params);
                }
                pdhcg_presolve_info_free(presolve_info);
                pdhcg_reformulation_free(&reformulation);
                return result;
            }

            if (presolve_info->reduced_problem)
            {
                working_problem = presolve_info->reduced_problem;
            }
        }
    }

    pdhcg_result_t *result = solve_model(params, working_problem);

    if (result && presolve_info && presolve_info->reduced_problem)
    {
        pdhcg_postsolve_status_t postsolve = pdhcg_postsolve_detailed(presolve_info, result, original_problem);
        if (postsolve == PDHCG_POSTSOLVE_FAILED)
        {
            fprintf(stderr, "Error: postsolve failed.\n");
            pdhcg_result_free(result);
            result = NULL;
        }
        else if (postsolve == PDHCG_POSTSOLVE_PRIMAL_ONLY && result->termination_reason == TERMINATION_REASON_OPTIMAL)
        {
            /* The dual solution has to come from the original problem. */
            result->termination_reason = TERMINATION_REASON_UNSPECIFIED;
            qp_problem_t resumed;
            pdhg_parameters_t remaining;
            pdhcg_resume_problem(result, original_problem, params, &resumed, &remaining);
            if (params->verbose > 1)
                printf("Going on with the original problem...\n");
            result = pdhcg_join_results(result, solve_model(&remaining, &resumed));
        }
    }

    pdhcg_restore_result(result, &reformulation);

    if (result)
        pdhg_final_log(result, params);
    pdhcg_presolve_info_free(presolve_info);
    pdhcg_reformulation_free(&reformulation);
    DEVICE_CHECK(pdhcg_device_last_error());
    return result;
}
