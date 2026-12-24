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

#include "infeasibility.h"
#include "cone_dispatch.h"
#include "cone_utils.h"
#include "device_kernels.h"
#include "pdhg_core_op.h"
#include "utils.h"
#include <math.h>
#include <stdlib.h>

/* Cone projections are accurate to about 1e-13 of their input. A larger
   cone violation means a projection failed outright (GitHub issue #20). */
#define CONE_CHECK_TOLERANCE 1e-6

/* residual / objective carries units: once bounds or costs exceed 1 / tolerance, it accepts any ray. A ray must also
   satisfy its own constraints to this accuracy, relative to its size. */
#define RAY_ACCURACY 1e-6

/* The objective of a ray is rounding error unless it exceeds this share of the sum of the magnitudes of its terms. */
#define RAY_OBJECTIVE_MARGIN 1e-8

static bool has_affine_cones(const pdhg_solver_state_t *state)
{
    /* Include the global count so all MPI ranks take the same collective path. */
    return state->affine_cones.num_blocks > 0 || state->affine_cones.split ||
        pdhcg_get_global_num_affine_cones(state->grid_context) > 0;
}

static void project_row_recession(pdhg_solver_state_t *state, double *vector)
{
    pdhcg_device_primal_infeasibility_project(
        vector, state->constraint_lower_bound, state->constraint_upper_bound, NULL, state->num_constraints);
    project_cone_runtime(state, &state->affine_cones, vector, NULL, state->affine_cones.infeasibility_workspace, NULL);
}

static void project_dual_ray(pdhg_solver_state_t *state, bool conic_rows)
{
    if (!conic_rows)
    {
        pdhcg_device_dual_infeasibility_project(state->delta_dual_solution,
                                                state->constraint_lower_bound,
                                                state->constraint_upper_bound,
                                                state->num_constraints);
        return;
    }

    /* For Ax+b in D, the lower support is finite on rec(D)*. Moreau gives
       Pi_rec(D)*(y) = y + Pi_rec(D)(-y), including non-self-dual cones. */
    DEVICE_CHECK(pdhcg_device_copy(state->primal_slack,
                                   state->delta_dual_solution,
                                   state->num_constraints * sizeof(double),
                                   PDHCG_COPY_DEVICE_TO_DEVICE));
    const double negative_one = -1.0;
    DEVICE_CHECK(pdhcg_device_scal(state->blas_handle, state->num_constraints, &negative_one, state->primal_slack, 1));
    project_row_recession(state, state->primal_slack);
    DEVICE_CHECK(pdhcg_device_axpy(
        state->blas_handle, state->num_constraints, &HOST_ONE, state->primal_slack, 1, state->delta_dual_solution, 1));
}

static void compute_variable_support(pdhg_solver_state_t *state)
{
    if (!state->has_variable_cones)
    {
        pdhcg_device_dual_objective_dual_slack_contribution_array(state->dual_product,
                                                                  state->infeasibility_dual_workspace,
                                                                  state->variable_lower_bound_finite_val,
                                                                  state->variable_upper_bound_finite_val,
                                                                  state->num_variables);
        return;
    }

    /* For a fixed section C, q = Pi_C(p + A'y) and s = -A'y + q - p
       satisfy inf_{z in C} s'z = s'q. Thus p-q is the stationarity error.
       Homogeneous blocks use p=0 (Moreau); ordinary boxes stay analytic.
       All operations use scaled coordinates, including pinned fixed bounds. */
    pdhcg_device_prepare_infeasibility_projection(state->infeasibility_dual_workspace,
                                                  state->dual_product,
                                                  state->pdhg_primal_solution,
                                                  state->variable_lower_bound,
                                                  state->variable_upper_bound,
                                                  state->cones.coordinate_type,
                                                  state->num_variables);
    project_cone_runtime(
        state, &state->cones, state->infeasibility_dual_workspace, NULL, state->cones.infeasibility_workspace, NULL);
    pdhcg_device_finish_infeasibility_projection(state->dual_product,
                                                 state->infeasibility_dual_workspace,
                                                 state->pdhg_primal_solution,
                                                 state->variable_lower_bound,
                                                 state->variable_upper_bound,
                                                 state->cones.coordinate_type,
                                                 state->variable_rescaling,
                                                 state->num_variables);
}

static double global_inf_norm(pdhg_solver_state_t *state, const double *vector, int length, pdhcg_comm_scope_t scope)
{
    double norm = get_vector_inf_norm(state->blas_handle, length, vector);
    pdhcg_all_reduce_scalar(state->grid_context, &norm, PDHCG_OP_MAX, scope, false);
    return norm;
}

static void normalize_candidate(pdhg_solver_state_t *state, double *vector, int length, pdhcg_comm_scope_t scope)
{
    double norm = global_inf_norm(state, vector, length, scope);
    if (isfinite(norm) && norm > 0.0)
    {
        double scale = 1.0 / norm;
        DEVICE_CHECK(pdhcg_device_scal(state->blas_handle, length, &scale, vector, 1));
    }
}

/* 0 instead of the sum of the terms when that is only rounding error. */
static double without_rounding_error(double sum, double magnitude)
{
    return fabs(sum) > RAY_OBJECTIVE_MARGIN * magnitude ? sum : 0.0;
}

static double global_magnitude(pdhg_solver_state_t *state, const double *terms, int length, pdhcg_comm_scope_t scope)
{
    double sum = 0.0;
    DEVICE_CHECK(pdhcg_device_asum(state->blas_handle, length, terms, 1, &sum));
    pdhcg_all_reduce_scalar(state->grid_context, &sum, PDHCG_OP_SUM, scope, false);
    return sum;
}

static bool certificate_meets_tolerance(double residual, double objective, double tolerance)
{
    return isfinite(residual) && residual >= 0.0 && isfinite(objective) && objective > 0.0 &&
        residual / objective <= tolerance;
}

static double *copy_to_host(const double *device, int count)
{
    double *host = (double *)safe_malloc((size_t)(count > 0 ? count : 1) * sizeof(double));
    if (count > 0)
        DEVICE_CHECK(pdhcg_device_copy(host, device, (size_t)count * sizeof(double), PDHCG_COPY_DEVICE_TO_HOST));
    return host;
}

/* Worst violation of the plain blocks, relative to each block's input scale.
   value is in cone coordinates: the scaled cone diag(d) K holds u when u ./ d
   lies in K, and its dual holds u when d .* u lies in K*. */
static double
worst_cone_violation(const cone_blocks_t *blocks, const double *value, const double *input_scale, bool dual)
{
    double worst = 0.0;
    for (int block = 0; block < blocks->num_cones; ++block)
    {
        int start = blocks->start_idx[block];
        int end = start + cone_length(blocks->type[block], blocks->v_dim[block]);
        double scale = 0.0;
        for (int i = start; i < end; ++i)
            scale = fmax(scale, input_scale[i]);
        double alpha = blocks->power_alpha ? blocks->power_alpha[block] : 0.0;
        double violation = dual ? dual_cone_violation(blocks->type[block], value + start, blocks->v_dim[block], alpha)
                                : cone_violation(blocks->type[block], value + start, blocks->v_dim[block], alpha);
        double ratio = violation == 0.0 ? 0.0 : violation / scale;
        worst = isnan(ratio) ? INFINITY : fmax(worst, ratio);
    }
    return worst;
}

/* The certificate assumes exact cone projections. Before accepting one,
   recheck its plain conic blocks against the closed-form dual cones. PSD
   blocks, fixed sections and split cones are not rechecked. */
static bool dual_ray_in_dual_cones(pdhg_solver_state_t *state, bool conic_rows)
{
    if (!conic_rows && !state->has_variable_cones)
        return true;
    double worst = 0.0;
    if (conic_rows && state->affine_cones.plain_blocks.num_cones > 0)
    {
        /* The ray had unit inf-norm before projection, so d bounds its scale. */
        int m = state->num_constraints;
        double *value = copy_to_host(state->delta_dual_solution, m);
        double *rescaling = copy_to_host(state->affine_cones.coordinate_rescaling, m);
        for (int i = 0; i < m; ++i)
            value[i] *= rescaling[i];
        worst = worst_cone_violation(&state->affine_cones.plain_blocks, value, rescaling, true);
        free(value);
        free(rescaling);
    }
    if (state->has_variable_cones)
    {
        /* On plain blocks dual_product holds -d .* q for q = Pi(A'y), and the
           dual slack is q - A'y. A'y itself was overwritten: recompute it. */
        int n = state->num_variables;
        bool local = state->cones.plain_blocks.num_cones > 0;
        double *value = local ? copy_to_host(state->dual_product, n) : NULL;
        pdhcg_spmv_execute(state->sparse_handle,
                           state->spmv_ctx_At,
                           &HOST_ONE,
                           &HOST_ZERO,
                           state->delta_dual_solution,
                           state->dual_product);
        pdhcg_all_reduce_array(
            state->grid_context, state->dual_product, n, PDHCG_OP_SUM, PDHCG_SCOPE_COL, 0);
        if (local)
        {
            double *scale = copy_to_host(state->dual_product, n);
            double *rescaling = copy_to_host(state->variable_rescaling, n);
            for (int i = 0; i < n; ++i)
            {
                double scaled_product = rescaling[i] * scale[i];
                value[i] = -value[i] - scaled_product;
                scale[i] = fabs(scaled_product);
            }
            worst = fmax(worst, worst_cone_violation(&state->cones.plain_blocks, value, scale, true));
            free(scale);
            free(rescaling);
            free(value);
        }
    }
    pdhcg_all_reduce_scalar(state->grid_context, &worst, PDHCG_OP_MAX, PDHCG_SCOPE_GLOBAL, false);
    return worst <= CONE_CHECK_TOLERANCE;
}

/* Likewise for the primal ray: d must lie in rec(C), and the residual of Ad
   bounds its distance to rec(D) only while Pi(Ad) itself lies in rec(D). */
static bool primal_ray_in_cones(pdhg_solver_state_t *state, bool conic_rows, double ray_scale)
{
    if (!conic_rows && !state->has_variable_cones)
        return true;
    double worst = 0.0;
    if (state->has_variable_cones && state->cones.plain_blocks.num_cones > 0)
    {
        /* d was projected at unit inf-norm, then divided by ray_scale. */
        int n = state->num_variables;
        double *value = copy_to_host(state->delta_primal_solution, n);
        double *scale = copy_to_host(state->variable_rescaling, n);
        for (int i = 0; i < n; ++i)
        {
            value[i] *= ray_scale / scale[i];
            scale[i] = 1.0 / scale[i];
        }
        worst = worst_cone_violation(&state->cones.plain_blocks, value, scale, false);
        free(value);
        free(scale);
    }
    if (conic_rows)
    {
        /* The residual overwrote Pi(Ad): project Ad again. */
        int m = state->num_constraints;
        DEVICE_CHECK(pdhcg_device_copy(
            state->primal_slack, state->primal_product, m * sizeof(double), PDHCG_COPY_DEVICE_TO_DEVICE));
        project_row_recession(state, state->primal_slack);
        if (state->affine_cones.plain_blocks.num_cones > 0)
        {
            double *value = copy_to_host(state->primal_slack, m);
            double *scale = copy_to_host(state->primal_product, m);
            double *rescaling = copy_to_host(state->affine_cones.coordinate_rescaling, m);
            for (int i = 0; i < m; ++i)
            {
                value[i] /= rescaling[i];
                scale[i] = fabs(scale[i]) / rescaling[i];
            }
            worst = fmax(worst, worst_cone_violation(&state->affine_cones.plain_blocks, value, scale, false));
            free(value);
            free(scale);
            free(rescaling);
        }
    }
    pdhcg_all_reduce_scalar(state->grid_context, &worst, PDHCG_OP_MAX, PDHCG_SCOPE_GLOBAL, false);
    return worst <= CONE_CHECK_TOLERANCE;
}

termination_reason_t check_infeasibility_criteria(const pdhg_solver_state_t *state, double tolerance)
{
    if (certificate_meets_tolerance(state->max_dual_ray_infeasibility, state->dual_ray_objective, tolerance))
        return TERMINATION_REASON_PRIMAL_INFEASIBLE;
    if (certificate_meets_tolerance(
            state->max_primal_ray_infeasibility, -state->primal_ray_linear_objective, tolerance))
        return TERMINATION_REASON_DUAL_INFEASIBLE;
    return TERMINATION_REASON_UNSPECIFIED;
}

static void evaluate_candidates(pdhg_solver_state_t *state, double tolerance)
{
    bool conic_rows = has_affine_cones(state);

    /* Cone root solves have finite absolute accuracy. Normalize homogeneous
       candidates before projection, not just their final reported statistics.
       Next to nothing left of one afterwards is the error of the projection. */
    double negligible_size = 0.0;
    if (state->has_variable_cones || conic_rows)
    {
        negligible_size = RAY_ACCURACY;
        normalize_candidate(state, state->delta_primal_solution, state->num_variables, PDHCG_SCOPE_ROW);
        normalize_candidate(state, state->delta_dual_solution, state->num_constraints, PDHCG_SCOPE_COL);
    }

    /* Delta vectors and matrix products are scratch until the next update or
       restart. Keep dual_slack intact: LP residual evaluation reads it. */
    pdhcg_device_primal_infeasibility_project(state->delta_primal_solution,
                                              state->variable_lower_bound,
                                              state->variable_upper_bound,
                                              state->cones.coordinate_type,
                                              state->num_variables);
    /* Pinned variable bounds first set fixed direction coordinates to zero;
       the same fixed-section projector then projects onto rec(C). */
    if (state->has_variable_cones)
        project_cone_runtime(state, &state->cones, state->delta_primal_solution, NULL, state->cones.infeasibility_workspace, NULL);
    project_dual_ray(state, conic_rows);

    double primal_ray_inf_norm =
        global_inf_norm(state, state->delta_primal_solution, state->num_variables, PDHCG_SCOPE_ROW);

    if (primal_ray_inf_norm > 0.0)
    {
        double scale = 1.0 / primal_ray_inf_norm;
        DEVICE_CHECK(
            pdhcg_device_scal(state->blas_handle, state->num_variables, &scale, state->delta_primal_solution, 1));
    }

    double dual_ray_inf_norm =
        global_inf_norm(state, state->delta_dual_solution, state->num_constraints, PDHCG_SCOPE_COL);

    pdhcg_spmv_execute(state->sparse_handle,
                       state->spmv_ctx_A,
                       &HOST_ONE,
                       &HOST_ZERO,
                       state->delta_primal_solution,
                       state->primal_product);

    pdhcg_all_reduce_array(
        state->grid_context, state->primal_product, state->num_constraints, PDHCG_OP_SUM, PDHCG_SCOPE_ROW, 0);

    pdhcg_spmv_execute(state->sparse_handle,
                       state->spmv_ctx_At,
                       &HOST_ONE,
                       &HOST_ZERO,
                       state->delta_dual_solution,
                       state->dual_product);

    pdhcg_all_reduce_array(
        state->grid_context, state->dual_product, state->num_variables, PDHCG_OP_SUM, PDHCG_SCOPE_COL, 0);

    DEVICE_CHECK(pdhcg_device_dot(state->blas_handle,
                                  state->num_variables,
                                  state->objective_vector,
                                  1,
                                  state->delta_primal_solution,
                                  1,
                                  &state->primal_ray_linear_objective));

    pdhcg_all_reduce_scalar(
        state->grid_context, &state->primal_ray_linear_objective, PDHCG_OP_SUM, PDHCG_SCOPE_ROW, false);
    pdhcg_device_element_wise_mul(state->objective_vector,
                                  state->delta_primal_solution,
                                  state->infeasibility_dual_workspace,
                                  state->num_variables);
    double primal_magnitude =
        global_magnitude(state, state->infeasibility_dual_workspace, state->num_variables, PDHCG_SCOPE_ROW);
    state->primal_ray_linear_objective = without_rounding_error(state->primal_ray_linear_objective, primal_magnitude) /
        (state->constraint_bound_rescaling * state->objective_vector_rescaling);
    if (primal_ray_inf_norm <= negligible_size)
        state->primal_ray_linear_objective = 0.0;

    pdhcg_device_dual_solution_dual_objective_contribution(state->constraint_lower_bound_finite_val,
                                                           state->constraint_upper_bound_finite_val,
                                                           state->affine_cone_offset,
                                                           state->delta_dual_solution,
                                                           state->num_constraints,
                                                           state->primal_slack);

    compute_variable_support(state);

    double sum_primal_slack =
        get_vector_sum(state->blas_handle, state->num_constraints, state->ones_dual, state->primal_slack);

    pdhcg_all_reduce_scalar(state->grid_context, &sum_primal_slack, PDHCG_OP_SUM, PDHCG_SCOPE_COL, false);

    double sum_dual_slack =
        get_vector_sum(state->blas_handle, state->num_variables, state->ones_primal, state->infeasibility_dual_workspace);

    pdhcg_all_reduce_scalar(state->grid_context, &sum_dual_slack, PDHCG_OP_SUM, PDHCG_SCOPE_ROW, false);

    double dual_magnitude = global_magnitude(state, state->primal_slack, state->num_constraints, PDHCG_SCOPE_COL) +
        global_magnitude(state, state->infeasibility_dual_workspace, state->num_variables, PDHCG_SCOPE_ROW);
    state->dual_ray_objective = without_rounding_error(sum_primal_slack + sum_dual_slack, dual_magnitude) /
        (state->constraint_bound_rescaling * state->objective_vector_rescaling);

    if (conic_rows)
    {
        /* Offsets disappear in rec(D). Compare Ad to its recession projection. */
        DEVICE_CHECK(pdhcg_device_copy(state->primal_slack,
                                       state->primal_product,
                                       state->num_constraints * sizeof(double),
                                       PDHCG_COPY_DEVICE_TO_DEVICE));
        project_row_recession(state, state->primal_slack);
        pdhcg_device_projection_residual(
            state->primal_slack, state->primal_product, state->constraint_rescaling, state->num_constraints);
    }
    else
        pdhcg_device_compute_primal_infeasibility(state->primal_product,
                                                  state->constraint_lower_bound,
                                                  state->constraint_upper_bound,
                                                  state->num_constraints,
                                                  state->primal_slack,
                                                  state->constraint_rescaling);
    if (!state->has_variable_cones)
        pdhcg_device_compute_dual_infeasibility(state->dual_product,
                                                state->variable_lower_bound,
                                                state->variable_upper_bound,
                                                state->num_variables,
                                                state->infeasibility_dual_workspace,
                                                state->variable_rescaling);

    /* The kernels restore diagonal row/column scaling. Restore the global
       bound/objective factors too, so residuals and objectives use the same
       original-problem units. */
    state->max_primal_ray_infeasibility =
        global_inf_norm(state, state->primal_slack, state->num_constraints, PDHCG_SCOPE_COL) /
        state->constraint_bound_rescaling;
    double dual_slack_norm =
        global_inf_norm(state,
                        state->has_variable_cones ? state->dual_product : state->infeasibility_dual_workspace,
                        state->num_variables,
                        PDHCG_SCOPE_ROW);
    state->max_dual_ray_infeasibility = dual_slack_norm / state->objective_vector_rescaling;

    if (state->problem_type != LP && state->quadratic_objective_term->quad_obj_type != PDHCG_NON_Q)
    {
        update_obj_product(state, state->delta_primal_solution);
        /* Q_hat = (objective_scale / bound_scale) V^-1 Q V^-1 and
           d = V^-1 d_hat / bound_scale, hence Qd = V Q_hat d_hat / objective_scale. */
        pdhcg_device_element_wise_mul(state->quadratic_objective_term->primal_obj_product,
                                      state->variable_rescaling,
                                      state->infeasibility_dual_workspace,
                                      state->num_variables);
        double q_ray_norm =
            global_inf_norm(state, state->infeasibility_dual_workspace, state->num_variables, PDHCG_SCOPE_ROW) /
            state->objective_vector_rescaling;
        state->max_primal_ray_infeasibility = fmax(state->max_primal_ray_infeasibility, q_ray_norm);
    }

    /* A common ray normalization cancels in the certificate ratio. Keep its
       raw norm separate from the residual expressed in original units. */
    double scaling_factor = fmax(dual_ray_inf_norm, dual_slack_norm);
    if (scaling_factor > negligible_size)
    {
        state->max_dual_ray_infeasibility /= scaling_factor;
        state->dual_ray_objective /= scaling_factor;
    }
    else
    {
        state->max_dual_ray_infeasibility = 0.0;
        state->dual_ray_objective = 0.0;
    }

    /* The collectives inside run on every rank: the reduced tests are global. */
    const double accuracy = fmax(tolerance, RAY_ACCURACY);
    if (certificate_meets_tolerance(state->max_dual_ray_infeasibility, state->dual_ray_objective, tolerance) &&
        (dual_slack_norm > accuracy * scaling_factor || !dual_ray_in_dual_cones(state, conic_rows)))
        state->max_dual_ray_infeasibility = INFINITY;
    if (certificate_meets_tolerance(
            state->max_primal_ray_infeasibility, -state->primal_ray_linear_objective, tolerance) &&
        (state->max_primal_ray_infeasibility * state->constraint_bound_rescaling > accuracy ||
         !primal_ray_in_cones(state, conic_rows, primal_ray_inf_norm)))
        state->max_primal_ray_infeasibility = INFINITY;
}

static double certificate_ratio(double residual, double objective)
{
    return isfinite(residual) && residual >= 0.0 && isfinite(objective) && objective > 0.0 ? residual / objective
                                                                                           : INFINITY;
}

void compute_infeasibility_information(pdhg_solver_state_t *state, double tolerance)
{
    evaluate_candidates(state, tolerance);
    if (!state->has_variable_cones && !has_affine_cones(state))
        return;

    double primal_residual = state->max_primal_ray_infeasibility;
    double primal_objective = state->primal_ray_linear_objective;
    double dual_residual = state->max_dual_ray_infeasibility;
    double dual_objective = state->dual_ray_objective;

    /* On divergent conic problems, subtracting large neighboring iterates can
       lose the certificate direction. The iterates themselves are independent
       candidates: accept them only through the same complete certificate tests. */
    DEVICE_CHECK(pdhcg_device_copy(state->delta_primal_solution,
                                   state->pdhg_primal_solution,
                                   state->num_variables * sizeof(double),
                                   PDHCG_COPY_DEVICE_TO_DEVICE));
    DEVICE_CHECK(pdhcg_device_copy(state->delta_dual_solution,
                                   state->pdhg_dual_solution,
                                   state->num_constraints * sizeof(double),
                                   PDHCG_COPY_DEVICE_TO_DEVICE));
    evaluate_candidates(state, tolerance);

    if (certificate_ratio(primal_residual, -primal_objective) <=
        certificate_ratio(state->max_primal_ray_infeasibility, -state->primal_ray_linear_objective))
    {
        state->max_primal_ray_infeasibility = primal_residual;
        state->primal_ray_linear_objective = primal_objective;
    }
    if (certificate_ratio(dual_residual, dual_objective) <=
        certificate_ratio(state->max_dual_ray_infeasibility, state->dual_ray_objective))
    {
        state->max_dual_ray_infeasibility = dual_residual;
        state->dual_ray_objective = dual_objective;
    }
}
