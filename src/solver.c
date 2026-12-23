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

pdhcg_result_t *optimize(const pdhg_parameters_t *input_params, const qp_problem_t *original_problem)
{
    pdhg_parameters_t copyed_params = *input_params;
    pdhg_parameters_t *params = &copyed_params;
    const qp_problem_t *input_problem = original_problem;

    print_initial_info(input_params, original_problem);

    qp_problem_t *transformed = NULL;
    if (original_problem->num_quadratic_constraints > 0)
    {
        transformed = qcqp_to_socp_qp(original_problem, params->default_cone_type);
        if (!transformed)
            return NULL;
        original_problem = transformed;
        if (params->verbose >= 1)
            fprintf(stderr, "[QCQP] %d quadratic constraint(s) reformulated; %d vars, %d rows, %d nnz.\n",
                    input_problem->num_quadratic_constraints, transformed->num_variables,
                    transformed->num_constraints, transformed->constraint_matrix_num_nonzeros);
    }

    pdhcg_presolve_info_t *presolve_info = NULL;
    const qp_problem_t *working_problem = original_problem;
    bool working_problem_needs_free = false;

    if (params->presolve && original_problem->affine_cones.num_cones == 0 && pdhcg_presolve_available())
    {
        presolve_info = pdhcg_presolve(original_problem, params);
        if (presolve_info)
        {
            if (presolve_info->problem_solved_during_presolve)
            {
                pdhcg_result_t *result = pdhcg_create_result_from_presolve(presolve_info, original_problem);
                restore_qcqp_result_dimensions(result, transformed ? input_problem : NULL);
                if (result)
                {
                    pdhg_final_log(result, params);
                }
                pdhcg_presolve_info_free(presolve_info);
                qp_problem_free(transformed);
                return result;
            }

            if (presolve_info->reduced_problem)
            {
                working_problem = presolve_info->reduced_problem;
            }
        }
    }

    const qp_problem_t *conic_source = working_problem;
    qp_problem_t *preprocessed_problem = preprocess_conic_problem(conic_source);
    if (!preprocessed_problem)
    {
        pdhcg_presolve_info_free(presolve_info);
        qp_problem_free(transformed);
        return NULL;
    }
    working_problem = preprocessed_problem;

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

    pdhcg_result_t *result = create_result_from_state(state, conic_source);
    postprocess_conic_solution(result, conic_source);

    if (presolve_info && presolve_info->reduced_problem)
    {
        pdhcg_postsolve_status_t postsolve = pdhcg_postsolve_detailed(presolve_info, result, original_problem);
        if (postsolve == PDHCG_POSTSOLVE_FAILED)
        {
            fprintf(stderr, "Error: PreFOS postsolve failed.\n");
            pdhcg_result_free(result);
            result = NULL;
        }
        else if (postsolve == PDHCG_POSTSOLVE_PRIMAL_ONLY)
            result->termination_reason = TERMINATION_REASON_UNSPECIFIED;
    }
    if (working_problem_needs_free)
    {
        qp_problem_free((qp_problem_t *)working_problem);
    }

    restore_qcqp_result_dimensions(result, transformed ? input_problem : NULL);

    if (result)
        pdhg_final_log(result, params);
    pdhg_solver_state_free(state);
    free_preprocessed_conic_problem(preprocessed_problem, conic_source);
    pdhcg_presolve_info_free(presolve_info);
    qp_problem_free(transformed);
    DEVICE_CHECK(pdhcg_device_last_error());
    return result;
}
