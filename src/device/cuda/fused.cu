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

#include "checks.h"
#include "cone_dispatch.h"
#include "device_fused.h"
#include "pdhcg_kernels.h"
#include "utils.h"

#include <limits.h>
#include <math.h>
#include <stdint.h>
#include <stdlib.h>

/* [Q, -A'; R, 0] in CSR, with Q and R in the columns from q_offset and A' in those from y_offset. */
static __global__ void concatenate_primal_matrix_kernel(device_sparse_matrix_csr_t Q,
                                                        device_sparse_matrix_csr_t AT,
                                                        device_sparse_matrix_csr_t R,
                                                        device_sparse_matrix_csr_t result,
                                                        int q_offset,
                                                        int y_offset)
{
    int n = AT.num_rows;
    int r_start = result.num_rows - R.num_rows;
    int offset = Q.num_nonzeros + AT.num_nonzeros;
    int64_t thread = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t stride = (int64_t)gridDim.x * blockDim.x;
    /* R is appended after Q and A'; distribute its entries across all threads. */
    for (int64_t entry = thread; entry < R.num_nonzeros; entry += stride)
    {
        result.col_ind[offset + entry] = q_offset + R.col_ind[entry];
        result.val[offset + entry] = R.val[entry];
    }

    int64_t row = thread / warpSize;
    int lane = thread % warpSize;
    if (row > result.num_rows)
        return;
    if (row >= n)
    {
        if (lane == 0)
            result.row_ptr[row] = offset + (row >= r_start && R.row_ptr ? R.row_ptr[row - r_start] : 0);
        return;
    }

    int q_start = Q.row_ptr ? Q.row_ptr[row] : 0;
    int q_end = Q.row_ptr ? Q.row_ptr[row + 1] : 0;
    int a_start = AT.row_ptr[row];
    int a_end = AT.row_ptr[row + 1];
    if (lane == 0)
        result.row_ptr[row] = q_start + a_start;
    for (int64_t entry = (int64_t)q_start + lane; entry < q_end; entry += warpSize)
    {
        int64_t out = a_start + entry;
        result.col_ind[out] = q_offset + Q.col_ind[entry];
        result.val[out] = Q.val[entry];
    }
    for (int64_t entry = (int64_t)a_start + lane; entry < a_end; entry += warpSize)
    {
        int64_t out = q_end + entry;
        result.col_ind[out] = y_offset + AT.col_ind[entry];
        result.val[out] = -AT.val[entry];
    }
}

/* The exact prox of an LP or diagonal-Q objective, before the box projection. */
static __device__ __forceinline__ double direct_primal_point(double current,
                                                             double gradient,
                                                             const double *q_diag,
                                                             int row,
                                                             double step)
{
    if (!q_diag)
        return current - step * gradient;
    return (current - step * gradient) / (1.0 + step * q_diag[row]);
}

static __device__ __forceinline__ double halpern_weight(const int *base_count, int iteration)
{
    double current_k = (double)*base_count + iteration;
    return current_k / (current_k + 1.0);
}

static __device__ __forceinline__ double halpern_combine(double current,
                                                         double reflected,
                                                         double initial,
                                                         double weight,
                                                         double reflection)
{
    return weight * (reflection * reflected + (1.0 - reflection) * current) + (1.0 - weight) * initial;
}

static __device__ __forceinline__ double fused_halpern_update(double current,
                                                              double reflected,
                                                              double initial,
                                                              const int *base_count,
                                                              int iteration,
                                                              double reflection)
{
    return halpern_combine(current, reflected, initial, halpern_weight(base_count, iteration), reflection);
}

static __global__ void direct_primal_box_kernel(int n,
                                                double *x,
                                                const double *initial_x,
                                                const double *gradient,
                                                const double *objective,
                                                const double *q_diag,
                                                const double *variable_lower,
                                                const double *variable_upper,
                                                double *reflected_x,
                                                double *pdhg_x,
                                                double *dual_slack,
                                                const double *primal_step_size,
                                                const int *base_count,
                                                int iteration,
                                                double reflection)
{
    int64_t row = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= n)
        return;

    double current = x[row];
    double step = *primal_step_size;
    double point = direct_primal_point(current, gradient[row] + objective[row], q_diag, row, step);
    double next = fmax(variable_lower[row], fmin(point, variable_upper[row]));
    if (dual_slack)
        dual_slack[row] = (next - point) / step;
    if (pdhg_x)
        pdhg_x[row] = next;
    double reflected = 2.0 * next - current;
    reflected_x[row] = reflected;
    x[row] = fused_halpern_update(current, reflected, initial_x[row], base_count, iteration, reflection);
}

static __global__ void direct_primal_cone_prepare_kernel(int n,
                                                         const double *x,
                                                         const double *gradient,
                                                         const double *objective,
                                                         const double *q_diag,
                                                         const double *variable_lower,
                                                         const double *variable_upper,
                                                         double *pdhg_x,
                                                         double *dual_slack,
                                                         const double *primal_step_size)
{
    int64_t row = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= n)
        return;

    double step = *primal_step_size;
    double point = direct_primal_point(x[row], gradient[row] + objective[row], q_diag, row, step);
    double next = fmax(variable_lower[row], fmin(point, variable_upper[row]));
    if (dual_slack)
        dual_slack[row] = (next - point) / step;
    pdhg_x[row] = next;
}

static __global__ void fused_dual_box_kernel(int m,
                                             const double *primal_product,
                                             double *y,
                                             double *reflected_y,
                                             double *pdhg_y,
                                             const double *initial_y,
                                             const double *constraint_lower,
                                             const double *constraint_upper,
                                             const double *constraint_offset,
                                             const double *dual_step_size,
                                             const int *base_count,
                                             int iteration,
                                             double reflection)
{
    int64_t row = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= m)
        return;
    double dual_step = *dual_step_size;
    double current = y[row];
    double value = primal_product[row] + constraint_offset[row];
    double projected = fmax(constraint_lower[row],
                            fmin(value - current / dual_step, constraint_upper[row]));
    double next = current - dual_step * value + dual_step * projected;
    double reflected = 2.0 * next - current;
    reflected_y[row] = reflected;
    if (pdhg_y)
        pdhg_y[row] = next;
    y[row] = fused_halpern_update(current, reflected, initial_y[row], base_count, iteration, reflection);
}

static __global__ void fused_dual_cone_prepare_kernel(int m,
                                                      const double *primal_product,
                                                      const double *y,
                                                      double *projection_point,
                                                      const double *constraint_lower,
                                                      const double *constraint_upper,
                                                      const double *constraint_offset,
                                                      const double *dual_step_size)
{
    int64_t row = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= m)
        return;

    double value = primal_product[row] + constraint_offset[row];
    projection_point[row] = fmax(constraint_lower[row],
                                 fmin(value - y[row] / *dual_step_size, constraint_upper[row]));
}

/* Projection must finish before reflection and Halpern overwrite the old iterate. */
static __global__ void direct_primal_cone_update_kernel(int n,
                                                        double *x,
                                                        const double *initial_x,
                                                        const double *pdhg_x,
                                                        double *reflected_x,
                                                        const int *base_count,
                                                        int iteration,
                                                        double reflection)
{
    int64_t row = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= n)
        return;
    double current = x[row];
    double reflected = 2.0 * pdhg_x[row] - current;
    reflected_x[row] = reflected;
    x[row] = fused_halpern_update(current, reflected, initial_x[row], base_count, iteration, reflection);
}

static __global__ void fused_dual_cone_update_kernel(int m,
                                                     const double *primal_product,
                                                     const double *constraint_offset,
                                                     double *y,
                                                     const double *initial_y,
                                                     double *pdhg_y,
                                                     double *reflected_y,
                                                     const double *dual_step_size,
                                                     const int *base_count,
                                                     int iteration,
                                                     double reflection)
{
    int64_t row = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= m)
        return;
    double current = y[row];
    double value = primal_product[row] + constraint_offset[row];
    double next = current - *dual_step_size * value + *dual_step_size * pdhg_y[row];
    pdhg_y[row] = next;
    double reflected = 2.0 * next - current;
    reflected_y[row] = reflected;
    y[row] = fused_halpern_update(current, reflected, initial_y[row], base_count, iteration, reflection);
}

/* The split step of pdhg_core_op.c, with rule = fused_context_t.split_rule. */
struct split_primal_args_t
{
    const double *objective;
    const double *gradient;        /* Q w - A'y, or -A'y for diagonal Q */
    const double *q_diagonal;      /* diagonal nonconvex Q, else NULL */
    const double *lifted_diagonal; /* G for diagonal convex Q, else NULL */
    const double *prox_diagonal;   /* D */
    const double *lower;
    const double *upper;
    const double *rule;
    const double *step;
    const int *base_count;
    const double *initial_x;
    double *x;
    double *reflected_x;
    double *pdhg_x; /* NULL: not stored */
    const double *initial_w;
    double *w; /* NULL: nothing is lifted */
    double *reflected_w;
    double *pdhg_w; /* NULL: not stored */
    double reflection;
    int n;
    bool nonconvex;
};

static __device__ __forceinline__ double split_primal_point(const split_primal_args_t &a,
                                                            int64_t row,
                                                            double current,
                                                            double step)
{
    double gradient = a.objective[row] + a.gradient[row];
    if (a.w)
    {
        double w = a.w[row];
        if (a.lifted_diagonal)
            gradient += a.lifted_diagonal[row] * w;
        else
            gradient += (a.q_diagonal ? a.q_diagonal[row] * w : 0.0) - a.rule[3] * w;
    }
    return (current - step * gradient) / (1.0 + step * a.prox_diagonal[row]);
}

static __device__ __forceinline__ void split_w_step(const split_primal_args_t &a,
                                                    int64_t row,
                                                    double current_x,
                                                    double reflected_x,
                                                    double weight)
{
    double w = a.w[row];
    double next = a.rule[0] * w + a.rule[1] * reflected_x + a.rule[2] * current_x;
    if (a.pdhg_w)
        a.pdhg_w[row] = next;
    double reflected = 2.0 * next - w;
    a.reflected_w[row] = reflected;
    a.w[row] = a.nonconvex ? halpern_combine(w, reflected, a.initial_w[row], 1.0, 0.5)
                           : halpern_combine(w, reflected, a.initial_w[row], weight, a.reflection);
}

static __global__ void split_primal_box_kernel(split_primal_args_t a, int iteration)
{
    int64_t row = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= a.n)
        return;
    double current = a.x[row];
    double point = split_primal_point(a, row, current, *a.step);
    double next = fmax(a.lower[row], fmin(point, a.upper[row]));
    if (a.pdhg_x)
        a.pdhg_x[row] = next;
    double reflected = 2.0 * next - current;
    a.reflected_x[row] = reflected;
    double weight = halpern_weight(a.base_count, iteration);
    a.x[row] = halpern_combine(current, reflected, a.initial_x[row], weight, a.reflection);
    if (a.w)
        split_w_step(a, row, current, reflected, weight);
}

static __global__ void split_primal_cone_prepare_kernel(split_primal_args_t a)
{
    int64_t row = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= a.n)
        return;
    double point = split_primal_point(a, row, a.x[row], *a.step);
    a.pdhg_x[row] = fmax(a.lower[row], fmin(point, a.upper[row]));
}

static __global__ void split_primal_cone_update_kernel(split_primal_args_t a, int iteration)
{
    int64_t row = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= a.n)
        return;
    double current = a.x[row];
    double reflected = 2.0 * a.pdhg_x[row] - current;
    a.reflected_x[row] = reflected;
    double weight = halpern_weight(a.base_count, iteration);
    a.x[row] = halpern_combine(current, reflected, a.initial_x[row], weight, a.reflection);
    if (a.w)
        split_w_step(a, row, current, reflected, weight);
}

static int blocks_for(int count)
{
    return count / THREADS_PER_BLOCK + (count % THREADS_PER_BLOCK != 0);
}

/* Q w + R'D R w - A'y into dual_product. */
static void split_combined_product(pdhg_solver_state_t *state, cudaStream_t stream)
{
    fused_context_t *context = state->inner_solver->fused_context;
    quadratic_objective_term_t *term = state->quadratic_objective_term;
    pdhcg_spmv_execute(state->sparse_handle, context->spmv_ctx, &HOST_ONE, &HOST_ZERO,
                       state->current_primal_solution, state->dual_product);
    if (!quadratic_type_has_lowrank_component(term->quad_obj_type))
        return;
    int rank = term->num_rank_lowrank_obj;
    const double *middle = term->Rx_product;
    if (rank > 0 && term->lowrank_middle_type == PDHCG_D_DIAG)
    {
        element_wise_mul_inplace_kernel<<<blocks_for(rank), THREADS_PER_BLOCK, 0, stream>>>(
            term->Rx_product, term->d_middle_diag, rank);
    }
    else if (rank > 0 && term->lowrank_middle_type == PDHCG_D_DENSE)
    {
        DEVICE_CHECK(pdhcg_device_symv(state->blas_handle, PDHCG_TRIANGLE_LOWER, rank, &HOST_ONE,
                                       term->d_middle_dense, rank, term->Rx_product, 1, &HOST_ZERO,
                                       term->Rx_buffer, 1));
        middle = term->Rx_buffer;
    }
    pdhcg_spmv_execute(state->sparse_handle, term->spmv_ctx_Rt, &HOST_ONE, &HOST_ONE, middle, state->dual_product);
}

/* A x-reflection, then the dual step with its reflection and Halpern step; shared by both updates. */
static void fused_dual_step(pdhg_solver_state_t *state,
                            const pdhg_parameters_t *params,
                            int iteration,
                            bool last,
                            cudaStream_t stream)
{
    int m = state->num_constraints;
    bool dual_cones = state->affine_cones.num_blocks > 0;
    double *pdhg_y = dual_cones || last ? state->pdhg_dual_solution : NULL;
    pdhcg_spmv_execute(state->sparse_handle, state->spmv_ctx_A, &HOST_ONE, &HOST_ZERO,
                       state->reflected_primal_solution, state->primal_product);
    if (m <= 0)
        return;
    if (dual_cones)
    {
        fused_dual_cone_prepare_kernel<<<blocks_for(m), THREADS_PER_BLOCK, 0, stream>>>(
            m, state->primal_product, state->current_dual_solution, pdhg_y,
            state->constraint_lower_bound, state->constraint_upper_bound,
            state->affine_cone_offset, state->d_dual_step_size);
        project_cone_runtime(
            state, &state->affine_cones, pdhg_y, NULL, state->affine_cones.projection_workspace, stream);
        fused_dual_cone_update_kernel<<<blocks_for(m), THREADS_PER_BLOCK, 0, stream>>>(
            m, state->primal_product, state->affine_cone_offset,
            state->current_dual_solution, state->initial_dual_solution, pdhg_y,
            state->reflected_dual_solution, state->d_dual_step_size, state->d_inner_count,
            iteration, params->reflection_coefficient);
    }
    else
    {
        fused_dual_box_kernel<<<blocks_for(m), THREADS_PER_BLOCK, 0, stream>>>(
            m, state->primal_product, state->current_dual_solution, state->reflected_dual_solution,
            pdhg_y, state->initial_dual_solution, state->constraint_lower_bound,
            state->constraint_upper_bound, state->affine_cone_offset,
            state->d_dual_step_size, state->d_inner_count, iteration, params->reflection_coefficient);
    }
}

static void direct_iterations(pdhg_solver_state_t *state, const pdhg_parameters_t *params, int iterations)
{
    fused_context_t *context = state->inner_solver->fused_context;
    cudaStream_t stream = (cudaStream_t)context->stream;
    quadratic_objective_term_t *term = state->quadratic_objective_term;
    int n = state->num_variables;
    int primal_blocks = blocks_for(n);
    bool primal_cones = state->has_variable_cones;
    const double minus_one = -1.0;

    for (int iteration = 1; iteration <= iterations; ++iteration)
    {
        bool last = iteration == iterations;
        double *pdhg_x = primal_cones || last ? state->pdhg_primal_solution : NULL;
        double *dual_slack = term->quad_obj_type == PDHCG_NON_Q && pdhg_x ? state->dual_slack : NULL;
        pdhcg_spmv_execute(state->sparse_handle, state->spmv_ctx_At, &minus_one, &HOST_ZERO,
                           state->current_dual_solution, state->dual_product);
        if (primal_cones)
        {
            direct_primal_cone_prepare_kernel<<<primal_blocks, THREADS_PER_BLOCK, 0, stream>>>(
                n, state->current_primal_solution, state->dual_product, state->objective_vector,
                term->diagonal_objective_matrix, state->variable_lower_bound, state->variable_upper_bound,
                pdhg_x, dual_slack, state->d_primal_step_size);
            if (term->diagonal_objective_matrix)
                project_cone_runtime_diag_q(state, &state->cones, term->diagonal_objective_matrix, NULL, stream);
            else
                project_cone_runtime(state, &state->cones, pdhg_x, NULL, state->cones.projection_workspace, stream);
            direct_primal_cone_update_kernel<<<primal_blocks, THREADS_PER_BLOCK, 0, stream>>>(
                n, state->current_primal_solution, state->initial_primal_solution, pdhg_x,
                state->reflected_primal_solution, state->d_inner_count, iteration, params->reflection_coefficient);
        }
        else
        {
            direct_primal_box_kernel<<<primal_blocks, THREADS_PER_BLOCK, 0, stream>>>(
                n, state->current_primal_solution, state->initial_primal_solution,
                state->dual_product, state->objective_vector, term->diagonal_objective_matrix,
                state->variable_lower_bound, state->variable_upper_bound, state->reflected_primal_solution,
                pdhg_x, dual_slack, state->d_primal_step_size, state->d_inner_count,
                iteration, params->reflection_coefficient);
        }
        fused_dual_step(state, params, iteration, last, stream);
    }
}

static void split_iterations(pdhg_solver_state_t *state, const pdhg_parameters_t *params, int iterations)
{
    fused_context_t *context = state->inner_solver->fused_context;
    cudaStream_t stream = (cudaStream_t)context->stream;
    quadratic_objective_term_t *term = state->quadratic_objective_term;
    split_context_t *split = state->inner_solver->split;
    int primal_blocks = blocks_for(state->num_variables);
    bool primal_cones = state->has_variable_cones;
    bool lifted = split->lifted;

    split_primal_args_t a = {};
    a.objective = state->objective_vector;
    a.gradient = state->dual_product;
    a.lifted_diagonal = lifted ? split->lifted_diagonal : NULL;
    a.q_diagonal = lifted && !split->lifted_diagonal && term->quad_obj_type == PDHCG_DIAG_Q
        ? term->diagonal_objective_matrix : NULL;
    bool combined = lifted && !a.lifted_diagonal && !a.q_diagonal;
    const double minus_one = -1.0;
    a.prox_diagonal = split->prox_diagonal;
    a.lower = state->variable_lower_bound;
    a.upper = state->variable_upper_bound;
    a.rule = context->split_rule;
    a.step = state->d_primal_step_size;
    a.base_count = state->d_inner_count;
    a.initial_x = state->initial_primal_solution;
    a.x = state->current_primal_solution;
    a.reflected_x = state->reflected_primal_solution;
    a.initial_w = lifted ? split->initial_w : NULL;
    a.w = lifted ? split->current_w : NULL;
    a.reflected_w = lifted ? split->reflected_w : NULL;
    a.reflection = params->reflection_coefficient;
    a.n = state->num_variables;
    a.nonconvex = split->nonconvex;

    for (int iteration = 1; iteration <= iterations; ++iteration)
    {
        bool last = iteration == iterations;
        a.pdhg_x = primal_cones || last ? state->pdhg_primal_solution : NULL;
        a.pdhg_w = lifted && last ? split->pdhg_w : NULL;
        if (combined)
            split_combined_product(state, stream);
        else
            pdhcg_spmv_execute(state->sparse_handle, state->spmv_ctx_At, &minus_one, &HOST_ZERO,
                               state->current_dual_solution, state->dual_product);
        if (primal_cones)
        {
            split_primal_cone_prepare_kernel<<<primal_blocks, THREADS_PER_BLOCK, 0, stream>>>(a);
            if (split->weighted_projection)
                project_cone_runtime_diag_q(state, &state->cones, split->prox_diagonal, NULL, stream);
            else
                project_cone_runtime(state, &state->cones, a.pdhg_x, NULL, state->cones.projection_workspace, stream);
            split_primal_cone_update_kernel<<<primal_blocks, THREADS_PER_BLOCK, 0, stream>>>(a, iteration);
        }
        else
        {
            split_primal_box_kernel<<<primal_blocks, THREADS_PER_BLOCK, 0, stream>>>(a, iteration);
        }
        fused_dual_step(state, params, iteration, last, stream);
    }
}

static void fused_iterations(pdhg_solver_state_t *state, const pdhg_parameters_t *params, int iterations)
{
    if (state->inner_solver->mode == INNER_SOLVER_SPLIT)
        split_iterations(state, params, iterations);
    else
        direct_iterations(state, params, iterations);
}

static void *capture_iterations(pdhg_solver_state_t *state,
                                const pdhg_parameters_t *params,
                                int iterations)
{
    fused_context_t *context = state->inner_solver->fused_context;
    cudaStream_t stream = (cudaStream_t)context->stream;
    CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
    fused_iterations(state, params, iterations);
    cudaGraph_t graph = NULL;
    cudaGraphExec_t executable = NULL;
    CUDA_CHECK(cudaStreamEndCapture(stream, &graph));
    CUDA_CHECK(cudaGraphInstantiate(&executable, graph, NULL, NULL, 0));
    CUDA_CHECK(cudaGraphDestroy(graph));
    return executable;
}

extern "C" fused_context_t *pdhcg_device_fused_create(const pdhg_solver_state_t *state)
{
    const quadratic_objective_term_t *term = state->quadratic_objective_term;
    inner_solver_mode_t mode = state->inner_solver->mode;
    if (state->grid_context || state->cones.split || state->affine_cones.split || state->num_variables <= 0)
        return NULL;
    if (mode == INNER_SOLVER_DIRECT ? !isfinite(term->nonconvexity) || term->nonconvexity < 0
                                    : mode != INNER_SOLVER_SPLIT)
        return NULL;

    /* The combined matrix must fit cuSPARSE's 32-bit indices; otherwise the split keeps its ordinary steps. */
    const device_sparse_matrix_csr_t *Q = term->objective_sparse_matrix;
    const device_sparse_matrix_csr_t *R = term->objective_lowrank_matrix;
    const device_sparse_matrix_csr_t *AT = state->constraint_matrix_t;
    bool combined = mode == INNER_SOLVER_SPLIT && term->quad_obj_type != PDHCG_NON_Q &&
        term->quad_obj_type != PDHCG_DIAG_Q;
    int64_t rows = 0, columns = 0, nonzeros = 0, q_offset = 0, y_offset = 0;
    if (combined)
    {
        if (!AT || !state->current_lifted_solution || !state->inner_solver->split->shared_w)
            return NULL;
        int rank = R ? R->num_rows : 0;
        rows = rank > 0 ? (int64_t)(term->Rx_product - state->dual_product) + rank : state->num_variables;
        q_offset = (int64_t)(state->current_lifted_solution - state->current_primal_solution);
        y_offset = (int64_t)(state->current_dual_solution - state->current_primal_solution);
        columns = q_offset + state->num_variables;
        nonzeros = (int64_t)(Q ? Q->num_nonzeros : 0) + AT->num_nonzeros + (R ? R->num_nonzeros : 0);
        if (rows > INT_MAX || columns > INT_MAX || nonzeros > INT_MAX)
            return NULL;
    }

    fused_context_t *context =
        (fused_context_t *)safe_calloc(1, sizeof(fused_context_t));
    if (combined)
    {
        device_sparse_matrix_csr_t *matrix = &context->primal_matrix;
        matrix->num_rows = (int)rows;
        matrix->num_cols = (int)columns;
        matrix->num_nonzeros = (int)nonzeros;
        DEVICE_CHECK(pdhcg_device_allocate((void **)&matrix->row_ptr, ((size_t)matrix->num_rows + 1) * sizeof(int)));
        DEVICE_CHECK(pdhcg_device_allocate((void **)&matrix->col_ind, (size_t)matrix->num_nonzeros * sizeof(int)));
        DEVICE_CHECK(pdhcg_device_allocate((void **)&matrix->val, (size_t)matrix->num_nonzeros * sizeof(double)));
        /* An empty row aligns R w with Rx_product; empty columns cover x and the padding. */
        const device_sparse_matrix_csr_t empty = {};
        concatenate_primal_matrix_kernel<<<matrix->num_rows / (THREADS_PER_BLOCK / 32) + 1, THREADS_PER_BLOCK>>>(
            Q ? *Q : empty, *AT, R ? *R : empty, *matrix, (int)q_offset, (int)y_offset);
        CUDA_CHECK(cudaGetLastError());
        DEVICE_CHECK(pdhcg_device_vector_create(
            &context->vec_primal_dual_solution, matrix->num_cols, state->current_primal_solution));
        DEVICE_CHECK(pdhcg_device_vector_create(&context->vec_product, matrix->num_rows, state->dual_product));
        context->spmv_ctx = pdhcg_spmv_ctx_create(state->sparse_handle,
                                                 matrix->num_rows,
                                                 matrix->num_cols,
                                                 matrix->num_nonzeros,
                                                 matrix->row_ptr,
                                                 matrix->col_ind,
                                                 matrix->val,
                                                 context->vec_primal_dual_solution,
                                                 context->vec_product);
    }
    cudaStream_t stream = NULL;
    cudaEvent_t ready = NULL;
    CUDA_CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    CUDA_CHECK(cudaEventCreateWithFlags(&ready, cudaEventDisableTiming));
    context->stream = stream;
    context->ready = ready;
    if (mode == INNER_SOLVER_SPLIT)
    {
        DEVICE_CHECK(pdhcg_device_allocate((void **)&context->split_rule, 4 * sizeof(double)));
        CUDA_CHECK(cudaMemset(context->split_rule, 0, 4 * sizeof(double)));
    }
    return context;
}

extern "C" void pdhcg_device_fused_execute(pdhg_solver_state_t *state,
                                           const pdhg_parameters_t *params,
                                           int iterations)
{
    fused_context_t *context = state->inner_solver->fused_context;
    if (!context || iterations <= 0)
        return;
    if (iterations > params->termination_evaluation_frequency)
        CUDA_CHECK(cudaErrorInvalidValue);

    cudaStream_t stream = (cudaStream_t)context->stream;
    cudaEvent_t ready = (cudaEvent_t)context->ready;
    cusparseHandle_t sparse_handle = (cusparseHandle_t)state->sparse_handle;
    cudaStream_t previous_stream = NULL;
    CUSPARSE_CHECK(cusparseGetStream(sparse_handle, &previous_stream));
    CUDA_CHECK(cudaEventRecord(ready, 0));
    CUDA_CHECK(cudaStreamWaitEvent(stream, ready, 0));
    CUSPARSE_CHECK(cusparseSetStream(sparse_handle, stream));
    cublasHandle_t blas_handle = (cublasHandle_t)state->blas_handle;
    bool dense_middle = state->inner_solver->mode == INNER_SOLVER_SPLIT &&
        state->quadratic_objective_term->d_middle_dense != NULL;
    cudaStream_t previous_blas_stream = NULL;
    cublasPointerMode_t previous_pointer_mode = CUBLAS_POINTER_MODE_HOST;
    if (dense_middle)
    {
        CUBLAS_CHECK(cublasGetStream(blas_handle, &previous_blas_stream));
        CUBLAS_CHECK(cublasGetPointerMode(blas_handle, &previous_pointer_mode));
        CUBLAS_CHECK(cublasSetStream(blas_handle, stream));
        CUBLAS_CHECK(cublasSetPointerMode(blas_handle, CUBLAS_POINTER_MODE_HOST));
    }
    CUDA_CHECK(cudaMemcpyAsync(state->d_inner_count,
                               &state->inner_count,
                               sizeof(int),
                               cudaMemcpyHostToDevice,
                               stream));

    /* Keep PSD projections through cuSOLVER outside CUDA Graphs. */
    void **graph = NULL;
    if (!state->cones.psd && !state->affine_cones.psd)
    {
        if (iterations == params->termination_evaluation_frequency - 1)
            graph = &context->graph;
        else if (iterations == check_interval(0, params->termination_evaluation_frequency) - 1)
            graph = &context->early_graph;
    }
    if (graph)
    {
        if (*graph == NULL)
            *graph = capture_iterations(state, params, iterations);
        CUDA_CHECK(cudaGraphLaunch((cudaGraphExec_t)*graph, stream));
    }
    else
        fused_iterations(state, params, iterations);

    /* Complete before the caller advances inner_count or evaluates the iterates. */
    CUDA_CHECK(cudaStreamSynchronize(stream));
    CUSPARSE_CHECK(cusparseSetStream(sparse_handle, previous_stream));
    if (dense_middle)
    {
        CUBLAS_CHECK(cublasSetPointerMode(blas_handle, previous_pointer_mode));
        CUBLAS_CHECK(cublasSetStream(blas_handle, previous_blas_stream));
    }
}

extern "C" void pdhcg_device_fused_destroy(fused_context_t *context)
{
    if (!context)
        return;
    if (context->graph != NULL)
        CUDA_CHECK(cudaGraphExecDestroy((cudaGraphExec_t)context->graph));
    if (context->early_graph != NULL)
        CUDA_CHECK(cudaGraphExecDestroy((cudaGraphExec_t)context->early_graph));
    if (context->split_rule)
        DEVICE_CHECK(pdhcg_device_free(context->split_rule));
    if (context->spmv_ctx)
    {
        pdhcg_spmv_ctx_destroy(context->spmv_ctx);
        DEVICE_CHECK(pdhcg_device_vector_destroy(context->vec_primal_dual_solution));
        DEVICE_CHECK(pdhcg_device_vector_destroy(context->vec_product));
        DEVICE_CHECK(pdhcg_device_free(context->primal_matrix.row_ptr));
        DEVICE_CHECK(pdhcg_device_free(context->primal_matrix.col_ind));
        DEVICE_CHECK(pdhcg_device_free(context->primal_matrix.val));
    }
    CUDA_CHECK(cudaEventDestroy((cudaEvent_t)context->ready));
    CUDA_CHECK(cudaStreamDestroy((cudaStream_t)context->stream));
    free(context);
}
