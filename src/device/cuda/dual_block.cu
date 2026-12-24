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
#include "device_dual_block.h"
#include "device_kernels.h"
#include "dual_block_rules.h"
#include "spmv_backend.h"
#include "utils.h"

#include <cusolverDn.h>
#include <math.h>
#include <stdint.h>
#include <string.h>

#define PANEL_ENTRIES (1 << 22)
#define PAIR_COST 500.0 /* of an atomic addition, in entries of a dense update */

/* The iteration of the CPU version. Triangular solves are slow on a GPU, so C^-1 is formed with each factorization
   S = C C', and a step takes two dense products. The kernels receive the context by value. */
struct dual_block_context_s
{
    int variables;
    int rows;
    int rank;
    int size;    /* rank + rows */
    int longest; /* of variables, rows and rank */
    double tau;
    device_sparse_matrix_csr_t Rt;
    device_sparse_matrix_csr_t At;

    /* Arrays of the solver state. */
    const double *objective;
    const double *lower;
    const double *upper;
    const double *row_lower;
    const double *row_upper;
    double *x;
    double *next_x;
    double *reflected_x;
    double *delta_x;
    double *y;
    double *next_y;
    double *delta_y;
    double *activity;     /* A x */
    double *dual_product; /* A'y */

    /* Named as on the CPU, with u in lifted. */
    double *diagonal;
    double *root;
    bool dense_root;
    double *lifted;
    double *direction;
    double *slack;
    double *next_slack;
    double *weight;
    double *slack_weight;
    double *scale;
    double *slack_scale;
    double *change;
    double *gram;
    double *factor;

    double *inverse; /* C^-1 */
    double *half;    /* C^-1 direction */
    double *product; /* R x */
    double *rooted;  /* L R x or L u */
    double *pull;    /* R'L u */
    double *primal_motion;
    double *dual_motion;
    double *panel;
    double *scaled_panel;
    int panel_columns;
    int *selection;

    int *host_entries; /* of each column of K */
    int *host_selection;
    double *host_change;
    cusolverDnHandle_t solver;
    double *solver_work;
    int solver_work_size;
    int *solver_info;
    double interval;
    int iteration;
    int next_update;
};

static int blocks_for(size_t count)
{
    return count > 0 ? (int)((count + THREADS_PER_BLOCK - 1) / THREADS_PER_BLOCK) : 1;
}

static cublasHandle_t blas(const pdhg_solver_state_t *state)
{
    return reinterpret_cast<cublasHandle_t>(state->blas_handle);
}

static double *device_vector(size_t count)
{
    double *vector = NULL;
    size_t bytes = (count > 0 ? count : 1) * sizeof(double);
    CUDA_CHECK(cudaMalloc(&vector, bytes));
    CUDA_CHECK(cudaMemset(vector, 0, bytes));
    return vector;
}

static void upload(void *device, const void *host, size_t bytes)
{
    if (bytes > 0)
        CUDA_CHECK(cudaMemcpy(device, host, bytes, cudaMemcpyHostToDevice));
}

static void *download(const void *device, size_t bytes)
{
    void *host = safe_malloc(bytes > 0 ? bytes : 1);
    if (bytes > 0)
        CUDA_CHECK(cudaMemcpy(host, device, bytes, cudaMemcpyDeviceToHost));
    return host;
}

__global__ static void primal_kernel(dual_block_context_t b)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= b.variables)
        return;
    double step = b.tau * b.weight[i];
    double gradient = b.objective[i] + b.pull[i] - b.dual_product[i];
    double next = fmax(b.lower[i], fmin((b.x[i] - step * gradient) / (1.0 + step * b.diagonal[i]), b.upper[i]));
    b.next_x[i] = next;
    b.reflected_x[i] = 2.0 * next - b.x[i];
}

/* s+, and K (2 (x, s)+ - (x, s)) - (u, 0) in direction. */
__global__ static void right_side_kernel(dual_block_context_t b, const double *rooted)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < b.rank)
        b.direction[i] = rooted[i] - b.lifted[i];
    if (i < b.rows)
    {
        double next = fmax(b.row_lower[i], fmin(b.slack[i] - b.tau * b.slack_weight[i] * b.y[i], b.row_upper[i]));
        b.next_slack[i] = next;
        b.direction[b.rank + i] = 2.0 * next - b.slack[i] - b.activity[i];
    }
}

/* y+ with the sign its row allows, and the last step. */
__global__ static void candidate_kernel(dual_block_context_t b)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < b.variables)
        b.delta_x[i] = b.next_x[i] - b.x[i];
    if (i < b.rows)
    {
        double step = b.direction[b.rank + i], y = b.y[i] + step;
        b.next_y[i] = (y > 0.0 ? isfinite(b.row_lower[i]) : isfinite(b.row_upper[i])) ? y : 0.0;
        b.delta_y[i] = step;
    }
}

__global__ static void relax_kernel(dual_block_context_t b)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < b.variables)
        b.x[i] += DUAL_BLOCK_RELAXATION * (b.next_x[i] - b.x[i]);
    if (i < b.rank)
        b.lifted[i] += DUAL_BLOCK_RELAXATION * b.direction[i];
    if (i < b.rows)
    {
        b.y[i] += DUAL_BLOCK_RELAXATION * b.direction[b.rank + i];
        b.slack[i] += DUAL_BLOCK_RELAXATION * (b.next_slack[i] - b.slack[i]);
    }
}

/* The motion of the last step, then the new weights. */
__global__ static void metric_kernel(dual_block_context_t b)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < b.variables)
    {
        double next = b.next_x[i], root = sqrt(b.weight[i]);
        b.primal_motion[i] = (next - b.x[i]) / root;
        b.dual_motion[i] = root * (b.pull[i] - b.dual_product[i]);
        double weight = b.scale[i] * (next <= b.lower[i] || next >= b.upper[i] ? DUAL_BLOCK_CLAMPED_STEP : 1.0);
        b.change[i] = weight - b.weight[i];
        b.weight[i] = weight;
    }
    if (i < b.rows)
    {
        bool equality = b.slack_scale[i] == 0.0;
        double next = b.next_slack[i], root = sqrt(b.slack_weight[i]);
        bool clamped = next <= b.row_lower[i] || next >= b.row_upper[i];
        b.primal_motion[b.variables + i] = equality ? 0.0 : (next - b.slack[i]) / root;
        b.dual_motion[b.variables + i] = equality ? 0.0 : root * b.direction[b.rank + i];
        b.slack_weight[i] = b.slack_scale[i] * (clamped ? DUAL_BLOCK_CLAMPED_STEP : 1.0);
    }
}

__device__ static int column_length(const dual_block_context_t &b, int i)
{
    return b.Rt.row_ptr[i + 1] - b.Rt.row_ptr[i] + b.At.row_ptr[i + 1] - b.At.row_ptr[i];
}

/* Entry k of column i of [R; -A]. */
__device__ static double column_entry(const dual_block_context_t &b, int i, int k, int *row)
{
    int start = b.Rt.row_ptr[i], lifted = b.Rt.row_ptr[i + 1] - start;
    if (k < lifted)
    {
        *row = b.Rt.col_ind[start + k];
        return b.Rt.val[start + k];
    }
    int p = b.At.row_ptr[i] + k - lifted;
    *row = b.rank + b.At.col_ind[p];
    return -b.At.val[p];
}

/* gram += change_i K_i K_i' for the columns in selection, entry by entry. */
__global__ static void pair_kernel(dual_block_context_t b, const int *selection, int count)
{
    int p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= count)
        return;
    int i = selection[p], length = column_length(b, i);
    for (int k = 0; k < length; ++k)
    {
        int column;
        double scaled = b.change[i] * column_entry(b, i, k, &column);
        for (int q = 0; q < length; ++q)
        {
            int row;
            double value = column_entry(b, i, q, &row);
            if (row >= column)
                atomicAdd(b.gram + (size_t)column * b.size + row, scaled * value);
        }
    }
}

/* The columns in selection as a dense panel, and the panel times change. */
__global__ static void panel_kernel(dual_block_context_t b, const int *selection, int count)
{
    int p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= count)
        return;
    int i = selection[p], length = column_length(b, i);
    for (int k = 0; k < length; ++k)
    {
        int row;
        double value = column_entry(b, i, k, &row);
        b.panel[(size_t)p * b.size + row] += value;
        b.scaled_panel[(size_t)p * b.size + row] += b.change[i] * value;
    }
}

/* The lower triangle of S. With a dense root, the first columns of factor hold their part of K T K' already. */
__global__ static void assemble_kernel(dual_block_context_t b, double shift)
{
    size_t entry = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (entry >= (size_t)b.size * b.size)
        return;
    int column = (int)(entry / b.size), row = (int)(entry % b.size);
    double value = b.tau * (b.dense_root && column < b.rank ? b.factor[entry] : b.gram[entry]);
    if (b.root && !b.dense_root)
        value *= (row < b.rank ? b.root[row] : 1.0) * (column < b.rank ? b.root[column] : 1.0);
    if (row == column)
    {
        value = value * (1.0 + shift) + (row < b.rank ? 1.0 : b.tau * b.slack_weight[row - b.rank]);
        if (!(value > 0.0)) /* an empty equality row */
            value = 1.0;
    }
    b.factor[entry] = row >= column ? value : 0.0;
}

__global__ static void identity_kernel(double *matrix, int size)
{
    size_t entry = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (entry < (size_t)size * size)
        matrix[entry] = entry % size == entry / size ? 1.0 : 0.0;
}

static const double *apply_root(const pdhg_solver_state_t *state, const dual_block_context_t *block, const double *in)
{
    int k = block->rank;
    if (!block->root)
        return in;
    if (block->dense_root)
        CUBLAS_CHECK(cublasDsymv(
            blas(state), CUBLAS_FILL_MODE_LOWER, k, &HOST_ONE, block->root, k, in, 1, &HOST_ZERO, block->rooted, 1));
    else
        pdhcg_device_element_wise_mul(block->root, in, block->rooted, k);
    return block->rooted;
}

static void multiply(const pdhg_solver_state_t *state, pdhcg_spmv_ctx_t *matrix, const double *in, double *out)
{
    pdhcg_spmv_execute(state->sparse_handle, matrix, &HOST_ONE, &HOST_ZERO, in, out);
}

/* gram += K diag(change, 0) K', lower triangle. */
static void add_gram(const pdhg_solver_state_t *state, dual_block_context_t *block)
{
    int n = block->variables, size = block->size, few = 0, dense = 0;
    CUDA_CHECK(cudaMemcpy(block->host_change, block->change, (size_t)n * sizeof(double), cudaMemcpyDeviceToHost));
    /* Columns with few entries fill the list from the front, the others from the back. */
    for (int i = 0; i < n; ++i)
    {
        double entries = block->host_entries[i];
        if (block->host_change[i] == 0.0 || entries == 0.0)
            continue;
        if (PAIR_COST * entries * entries < (double)size * size)
            block->host_selection[few++] = i;
        else
            block->host_selection[n - ++dense] = i;
    }
    upload(block->selection, block->host_selection, (size_t)n * sizeof(int));
    if (few > 0)
        pair_kernel<<<blocks_for(few), THREADS_PER_BLOCK>>>(*block, block->selection, few);
    for (int first = 0; first < dense; first += block->panel_columns)
    {
        int width = dense - first < block->panel_columns ? dense - first : block->panel_columns;
        size_t bytes = (size_t)size * width * sizeof(double);
        CUDA_CHECK(cudaMemset(block->panel, 0, bytes));
        CUDA_CHECK(cudaMemset(block->scaled_panel, 0, bytes));
        panel_kernel<<<blocks_for(width), THREADS_PER_BLOCK>>>(*block, block->selection + n - dense + first, width);
        CUBLAS_CHECK(cublasDsyrkx(blas(state),
                                  CUBLAS_FILL_MODE_LOWER,
                                  CUBLAS_OP_N,
                                  size,
                                  width,
                                  &HOST_ONE,
                                  block->scaled_panel,
                                  size,
                                  block->panel,
                                  size,
                                  &HOST_ONE,
                                  block->gram,
                                  size));
    }
}

/* The first columns of factor = [L G11 L; G21 L]. */
static void apply_dense_root(const pdhg_solver_state_t *state, dual_block_context_t *block)
{
    int k = block->rank, n = block->size;
    double *product = block->inverse;
    CUBLAS_CHECK(cublasDsymm(blas(state),
                             CUBLAS_SIDE_LEFT,
                             CUBLAS_FILL_MODE_LOWER,
                             k,
                             k,
                             &HOST_ONE,
                             block->gram,
                             n,
                             block->root,
                             k,
                             &HOST_ZERO,
                             product,
                             n));
    if (block->rows > 0)
        CUBLAS_CHECK(cublasDgemm(blas(state),
                                 CUBLAS_OP_N,
                                 CUBLAS_OP_N,
                                 block->rows,
                                 k,
                                 k,
                                 &HOST_ONE,
                                 block->gram + k,
                                 n,
                                 block->root,
                                 k,
                                 &HOST_ZERO,
                                 block->factor + k,
                                 n));
    CUBLAS_CHECK(cublasDgemm(blas(state),
                             CUBLAS_OP_N,
                             CUBLAS_OP_N,
                             k,
                             k,
                             k,
                             &HOST_ONE,
                             block->root,
                             k,
                             product,
                             n,
                             &HOST_ZERO,
                             block->factor,
                             n));
}

/* Dependent rows of A make S singular up to the shift. */
static void factorize(const pdhg_solver_state_t *state, dual_block_context_t *block)
{
    int n = block->size, info = 1, blocks = blocks_for((size_t)n * n);
    for (double shift = DUAL_BLOCK_DIAGONAL_SHIFT; info != 0 && shift < 1.0; shift *= 100.0)
    {
        if (block->dense_root)
            apply_dense_root(state, block);
        assemble_kernel<<<blocks, THREADS_PER_BLOCK>>>(*block, shift);
        CUSOLVER_CHECK(cusolverDnDpotrf(block->solver,
                                        CUBLAS_FILL_MODE_LOWER,
                                        n,
                                        block->factor,
                                        n,
                                        block->solver_work,
                                        block->solver_work_size,
                                        block->solver_info));
        CUDA_CHECK(cudaMemcpy(&info, block->solver_info, sizeof(int), cudaMemcpyDeviceToHost));
    }
    if (info != 0)
    {
        fprintf(stderr, "Error: the dual block could not be factorized (info=%d).\n", info);
        exit(EXIT_FAILURE);
    }
    identity_kernel<<<blocks, THREADS_PER_BLOCK>>>(block->inverse, n);
    CUBLAS_CHECK(cublasDtrsm(blas(state),
                             CUBLAS_SIDE_LEFT,
                             CUBLAS_FILL_MODE_LOWER,
                             CUBLAS_OP_N,
                             CUBLAS_DIAG_NON_UNIT,
                             n,
                             n,
                             &HOST_ONE,
                             block->factor,
                             n,
                             block->inverse,
                             n));
}

/* pull = R'L u, dual_product = A'y */
static void apply_transpose(const pdhg_solver_state_t *state, dual_block_context_t *block, const double *u, double *y)
{
    multiply(state, state->quadratic_objective_term->spmv_ctx_Rt, apply_root(state, block, u), block->pull);
    if (block->rows > 0)
        multiply(state, state->spmv_ctx_At, y, block->dual_product);
}

static void step(pdhg_solver_state_t *state, dual_block_context_t *block)
{
    int n = block->size;
    apply_transpose(state, block, block->lifted, block->y);
    primal_kernel<<<blocks_for(block->variables), THREADS_PER_BLOCK>>>(*block);
    multiply(state, state->quadratic_objective_term->spmv_ctx_R, block->reflected_x, block->product);
    if (block->rows > 0)
        multiply(state, state->spmv_ctx_A, block->reflected_x, block->activity);
    right_side_kernel<<<blocks_for(n), THREADS_PER_BLOCK>>>(*block, apply_root(state, block, block->product));
    CUBLAS_CHECK(cublasDgemv(
        blas(state), CUBLAS_OP_N, n, n, &HOST_ONE, block->inverse, n, block->direction, 1, &HOST_ZERO, block->half, 1));
    CUBLAS_CHECK(cublasDgemv(
        blas(state), CUBLAS_OP_T, n, n, &HOST_ONE, block->inverse, n, block->half, 1, &HOST_ZERO, block->direction, 1));
}

/* Balances the primal and dual motion of the last step, then refreshes the weights and S. */
static void update_metric(pdhg_solver_state_t *state, dual_block_context_t *block)
{
    int64_t entries = (int64_t)block->variables + block->rows;
    double primal, dual;
    /* cuSPARSE wants an aligned vector. */
    CUDA_CHECK(cudaMemcpy(block->delta_y,
                          block->direction + block->rank,
                          (size_t)block->rows * sizeof(double),
                          cudaMemcpyDeviceToDevice));
    apply_transpose(state, block, block->direction, block->delta_y);
    metric_kernel<<<blocks_for(block->longest), THREADS_PER_BLOCK>>>(*block);
    DEVICE_CHECK(pdhcg_device_nrm2(state->blas_handle, entries, block->primal_motion, 1, &primal));
    DEVICE_CHECK(pdhcg_device_nrm2(state->blas_handle, entries, block->dual_motion, 1, &dual));
    block->tau = dual_block_next_tau(block->tau, primal, dual);
    state->step_size = block->tau;
    add_gram(state, block);
    factorize(state, block);
}

extern "C" void pdhcg_device_dual_block_execute(pdhg_solver_state_t *state, int iterations)
{
    dual_block_context_t *block = state->inner_solver->dual_block;
    int blocks = blocks_for(block->longest);
    for (int k = 1; k <= iterations; ++k)
    {
        step(state, block);
        if (++block->iteration == block->next_update)
        {
            update_metric(state, block);
            block->interval *= DUAL_BLOCK_UPDATE_GROWTH;
            block->next_update += (int)block->interval;
        }
        if (k == iterations)
            candidate_kernel<<<blocks, THREADS_PER_BLOCK>>>(*block);
        relax_kernel<<<blocks, THREADS_PER_BLOCK>>>(*block);
    }
    CUDA_CHECK(cudaGetLastError());
}

/* D on the host; NULL when the sparse part of H is not a nonnegative diagonal. */
static double *host_diagonal(const quadratic_objective_term_t *q, int n)
{
    double *diagonal = (double *)safe_calloc((size_t)n + 1, sizeof(double));
    if (!quadratic_type_has_sparse_component(q->quad_obj_type))
        return diagonal;
    const device_sparse_matrix_csr_t *Q = q->objective_sparse_matrix;
    int *row_ptr = (int *)download(Q->row_ptr, ((size_t)n + 1) * sizeof(int));
    int *col_ind = (int *)download(Q->col_ind, (size_t)Q->num_nonzeros * sizeof(int));
    double *val = (double *)download(Q->val, (size_t)Q->num_nonzeros * sizeof(double));
    bool valid = true;
    for (int i = 0; i < n; ++i)
        for (int k = row_ptr[i]; k < row_ptr[i + 1]; ++k)
        {
            valid = valid && val[k] >= 0.0 && (col_ind[k] == i || val[k] == 0.0);
            diagonal[i] += val[k];
        }
    free(row_ptr);
    free(col_ind);
    free(val);
    if (valid)
        return diagonal;
    free(diagonal);
    return NULL;
}

/* Symmetric square root of a dense M; false when M has a negative eigenvalue. */
static bool initialize_dense_root(pdhg_solver_state_t *state, dual_block_context_t *block, const double *middle)
{
    int k = block->rank, work_size = 0, info = 0;
    size_t bytes = (size_t)k * k * sizeof(double);
    double *vectors = device_vector((size_t)k * k), *scaled = device_vector((size_t)k * k), *values = device_vector(k);
    CUDA_CHECK(cudaMemcpy(vectors, middle, bytes, cudaMemcpyDeviceToDevice));
    CUSOLVER_CHECK(cusolverDnDsyevd_bufferSize(
        block->solver, CUSOLVER_EIG_MODE_VECTOR, CUBLAS_FILL_MODE_LOWER, k, vectors, k, values, &work_size));
    double *work = device_vector((size_t)work_size);
    CUSOLVER_CHECK(cusolverDnDsyevd(block->solver,
                                    CUSOLVER_EIG_MODE_VECTOR,
                                    CUBLAS_FILL_MODE_LOWER,
                                    k,
                                    vectors,
                                    k,
                                    values,
                                    work,
                                    work_size,
                                    block->solver_info));
    CUDA_CHECK(cudaMemcpy(&info, block->solver_info, sizeof(int), cudaMemcpyDeviceToHost));
    double *host = (double *)download(values, (size_t)k * sizeof(double));
    bool semidefinite = info == 0 && host[0] >= -1e-12 * fabs(host[k - 1]);
    if (semidefinite)
    {
        for (int j = 0; j < k; ++j)
            host[j] = sqrt(fmax(host[j], 0.0));
        upload(values, host, (size_t)k * sizeof(double));
        block->dense_root = true;
        block->root = device_vector((size_t)k * k);
        CUBLAS_CHECK(cublasDdgmm(blas(state), CUBLAS_SIDE_RIGHT, k, k, vectors, k, values, 1, scaled, k));
        CUBLAS_CHECK(cublasDgemm(blas(state),
                                 CUBLAS_OP_N,
                                 CUBLAS_OP_T,
                                 k,
                                 k,
                                 k,
                                 &HOST_ONE,
                                 scaled,
                                 k,
                                 vectors,
                                 k,
                                 &HOST_ZERO,
                                 block->root,
                                 k));
    }
    free(host);
    CUDA_CHECK(cudaFree(vectors));
    CUDA_CHECK(cudaFree(scaled));
    CUDA_CHECK(cudaFree(values));
    CUDA_CHECK(cudaFree(work));
    return semidefinite;
}

static bool initialize_root(pdhg_solver_state_t *state, dual_block_context_t *block)
{
    const quadratic_objective_term_t *q = state->quadratic_objective_term;
    if (q->lowrank_middle_type == PDHCG_D_DENSE)
        return initialize_dense_root(state, block, q->d_middle_dense);
    if (q->lowrank_middle_type != PDHCG_D_DIAG)
        return true;
    size_t bytes = (size_t)block->rank * sizeof(double);
    double *host = (double *)download(q->d_middle_diag, bytes);
    bool semidefinite = true;
    for (int j = 0; j < block->rank; ++j)
    {
        semidefinite = semidefinite && host[j] >= 0.0;
        host[j] = sqrt(fmax(host[j], 0.0));
    }
    block->root = device_vector((size_t)block->rank);
    upload(block->root, host, bytes);
    free(host);
    return semidefinite;
}

/* The scales of dual_block_rules.h, slack_scale = diag(A diag(scale) A'), and tau, 0 without a curved variable. */
static void initialize_scales(const pdhg_solver_state_t *state, dual_block_context_t *block, const double *diagonal)
{
    const quadratic_objective_term_t *q = state->quadratic_objective_term;
    const device_sparse_matrix_csr_t *Rt = &block->Rt, *At = &block->At, *A = state->constraint_matrix;
    int n = block->variables, rows = block->rows;
    size_t bytes = (size_t)n * sizeof(double), row_bytes = (size_t)rows * sizeof(double);
    if (q->lowrank_middle_type == PDHCG_D_DIAG)
        pdhcg_device_compute_csr_row_sq_norm_weighted(
            Rt->row_ptr, Rt->col_ind, Rt->val, q->d_middle_diag, block->scale, n);
    else if (q->lowrank_middle_type == PDHCG_D_DENSE)
        pdhcg_device_compute_csr_row_quad_form_dense(
            Rt->row_ptr, Rt->col_ind, Rt->val, q->d_middle_dense, block->rank, block->scale, n);
    else
        pdhcg_device_compute_csr_row_sq_norm(Rt->row_ptr, Rt->val, block->scale, n);
    pdhcg_device_compute_csr_row_sq_norm(At->row_ptr, At->val, block->change, n);
    double *scale = (double *)download(block->scale, bytes);
    double *column_norms = (double *)download(block->change, bytes);
    dual_block_scales(n, diagonal, column_norms, scale);
    block->tau = dual_block_curvature_tau(n, diagonal, scale);
    upload(block->diagonal, diagonal, bytes);
    upload(block->scale, scale, bytes);
    upload(block->weight, scale, bytes);
    upload(block->change, scale, bytes);
    free(scale);
    free(column_norms);

    pdhcg_device_compute_csr_row_sq_norm_weighted(
        A->row_ptr, A->col_ind, A->val, block->scale, block->slack_scale, rows);
    double *slack_scale = (double *)download(block->slack_scale, row_bytes);
    double *lower = (double *)download(block->row_lower, row_bytes);
    double *upper = (double *)download(block->row_upper, row_bytes);
    for (int r = 0; r < rows; ++r)
        slack_scale[r] = lower[r] == upper[r] ? 0.0 : (slack_scale[r] > 0.0 ? slack_scale[r] : 1.0);
    upload(block->slack_scale, slack_scale, row_bytes);
    upload(block->slack_weight, slack_scale, row_bytes);
    free(slack_scale);
    free(lower);
    free(upper);
}

/* Without a curved variable, 1 / the largest row norm of K. */
static double gram_tau(const pdhg_solver_state_t *state, const dual_block_context_t *block)
{
    int stride = block->size + 1, largest = 1;
    double value = 0.0;
    CUBLAS_CHECK(cublasIdamax(blas(state), block->size, block->gram, stride, &largest));
    CUDA_CHECK(
        cudaMemcpy(&value, block->gram + (size_t)(largest - 1) * stride, sizeof(double), cudaMemcpyDeviceToHost));
    return value > 0.0 ? 1.0 / sqrt(value) : 1.0;
}

/* u = L R x and s = the projection of A x. */
static void initialize_iterates(pdhg_solver_state_t *state, dual_block_context_t *block)
{
    multiply(state, state->quadratic_objective_term->spmv_ctx_R, block->x, block->product);
    CUDA_CHECK(cudaMemcpy(block->lifted,
                          apply_root(state, block, block->product),
                          (size_t)block->rank * sizeof(double),
                          cudaMemcpyDeviceToDevice));
    if (block->rows > 0)
        multiply(state, state->spmv_ctx_A, block->x, block->slack);
    pdhcg_device_project_primal_onto_bounds(block->slack, block->row_lower, block->row_upper, block->rows);
}

static int *count_column_entries(const dual_block_context_t *block)
{
    size_t count = (size_t)block->variables + 1;
    int *lifted = (int *)download(block->Rt.row_ptr, count * sizeof(int));
    int *linear = (int *)download(block->At.row_ptr, count * sizeof(int));
    for (int i = 0; i < block->variables; ++i)
        lifted[i] = lifted[i + 1] - lifted[i] + linear[i + 1] - linear[i];
    free(linear);
    return lifted;
}

static void allocate_arrays(dual_block_context_t *block)
{
    size_t n = (size_t)block->variables, m = (size_t)block->rows, k = (size_t)block->rank, size = (size_t)block->size;
    size_t columns = PANEL_ENTRIES / size + 1;
    block->panel_columns = (int)(columns < n ? columns : n);
    const struct
    {
        double **vector;
        size_t count;
    } arrays[] = {{&block->diagonal, n},
                  {&block->lifted, k},
                  {&block->direction, size},
                  {&block->slack, m},
                  {&block->next_slack, m},
                  {&block->weight, n},
                  {&block->slack_weight, m},
                  {&block->scale, n},
                  {&block->slack_scale, m},
                  {&block->change, n},
                  {&block->gram, size * size},
                  {&block->factor, size * size},
                  {&block->inverse, size * size},
                  {&block->half, size},
                  {&block->product, k},
                  {&block->rooted, k},
                  {&block->pull, n},
                  {&block->primal_motion, n + m},
                  {&block->dual_motion, n + m},
                  {&block->panel, size * block->panel_columns},
                  {&block->scaled_panel, size * block->panel_columns}};
    for (size_t i = 0; i < sizeof(arrays) / sizeof(arrays[0]); ++i)
        *arrays[i].vector = device_vector(arrays[i].count);
    CUDA_CHECK(cudaMalloc(&block->selection, (n + 1) * sizeof(int)));
    block->host_selection = (int *)safe_malloc((n + 1) * sizeof(int));
    block->host_change = (double *)safe_malloc((n + 1) * sizeof(double));
    CUSOLVER_CHECK(cusolverDnDpotrf_bufferSize(
        block->solver, CUBLAS_FILL_MODE_LOWER, block->size, block->factor, block->size, &block->solver_work_size));
    block->solver_work = device_vector((size_t)block->solver_work_size);
}

extern "C" dual_block_context_t *pdhcg_device_dual_block_create(pdhg_solver_state_t *state)
{
    const quadratic_objective_term_t *q = state->quadratic_objective_term;
    double *diagonal = host_diagonal(q, state->num_variables);
    if (!diagonal)
        return NULL;
    dual_block_context_t *block = (dual_block_context_t *)safe_calloc(1, sizeof(*block));
    block->variables = state->num_variables;
    block->rows = state->num_constraints;
    block->rank = q->num_rank_lowrank_obj;
    block->size = block->rank + block->rows;
    block->longest = block->size > block->variables ? block->size : block->variables;
    block->Rt = *q->objective_lowrank_matrix_t;
    block->At = *state->constraint_matrix_t;
    block->objective = state->objective_vector;
    block->lower = state->variable_lower_bound;
    block->upper = state->variable_upper_bound;
    block->row_lower = state->constraint_lower_bound;
    block->row_upper = state->constraint_upper_bound;
    block->x = state->current_primal_solution;
    block->next_x = state->pdhg_primal_solution;
    block->reflected_x = state->reflected_primal_solution;
    block->delta_x = state->delta_primal_solution;
    block->y = state->current_dual_solution;
    block->next_y = state->pdhg_dual_solution;
    block->delta_y = state->delta_dual_solution;
    block->activity = state->primal_product;
    block->dual_product = state->dual_product;
    CUSOLVER_CHECK(cusolverDnCreate(&block->solver));
    CUDA_CHECK(cudaMalloc(&block->solver_info, sizeof(int)));
    if (!initialize_root(state, block))
    {
        free(diagonal);
        pdhcg_device_dual_block_destroy(block);
        return NULL;
    }
    allocate_arrays(block);
    block->host_entries = count_column_entries(block);
    initialize_scales(state, block, diagonal);
    free(diagonal);
    initialize_iterates(state, block);
    add_gram(state, block);
    if (!(block->tau > 0.0))
        block->tau = gram_tau(state, block);
    factorize(state, block);
    block->interval = DUAL_BLOCK_FIRST_UPDATE;
    block->next_update = DUAL_BLOCK_FIRST_UPDATE;
    state->step_size = block->tau;
    state->primal_weight = 1.0;
    return block;
}

extern "C" void pdhcg_device_dual_block_destroy(dual_block_context_t *block)
{
    if (!block)
        return;
    void *buffers[] = {
        block->diagonal,   block->root,         block->lifted,       block->direction,     block->slack,
        block->next_slack, block->weight,       block->slack_weight, block->scale,         block->slack_scale,
        block->change,     block->gram,         block->factor,       block->inverse,       block->half,
        block->product,    block->rooted,       block->pull,         block->primal_motion, block->dual_motion,
        block->panel,      block->scaled_panel, block->selection,    block->solver_work,   block->solver_info};
    for (size_t i = 0; i < sizeof(buffers) / sizeof(buffers[0]); ++i)
        CUDA_CHECK(cudaFree(buffers[i]));
    free(block->host_entries);
    free(block->host_selection);
    free(block->host_change);
    CUSOLVER_CHECK(cusolverDnDestroy(block->solver));
    free(block);
}
