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

#include "device_dual_block.h"
#include "device_kernels.h"
#include "dual_block_rules.h"
#include "utils.h"
#include <math.h>
#include <string.h>

/* LP64 BLAS and LAPACK. */
extern void dgemm_(const char *,
                   const char *,
                   const int *,
                   const int *,
                   const int *,
                   const double *,
                   const double *,
                   const int *,
                   const double *,
                   const int *,
                   const double *,
                   double *,
                   const int *);
extern void dpotrf_(const char *, const int *, double *, const int *, int *);
extern void dpotrs_(const char *, const int *, const int *, const double *, const int *, double *, const int *, int *);
extern void
dsyev_(const char *, const char *, const int *, double *, const int *, double *, double *, const int *, int *);

#define PANEL_COLUMNS 256
#define TILE_COLUMNS 64

/* H = D + R'MR, M = L^2. The primal block is (x, s) with A x = s, the dual block (u, y) with u = L R x at a solution.
   K = [L R, 0; -A, I], T = tau diag(weight, slack_weight), S = diag(I, 0) + K T K'. */
struct dual_block_context_s
{
    const device_sparse_matrix_csr_t *R, *Rt, *A, *At;
    int variables;
    int rows;
    int rank;
    int size;         /* rank + rows */
    double *diagonal; /* D */
    double *root;     /* L: NULL for the identity, its diagonal, or a dense matrix */
    bool dense_root;
    double *dual;      /* (u, y) */
    double *direction; /* right-hand side, then the step of (u, y) */
    double *slack;
    double *next_slack;
    double *weight;       /* of x */
    double *slack_weight; /* of s; 0 on equality rows */
    double *scale;        /* weights away from the bounds (initialize_scales) */
    double *slack_scale;
    double *change;
    double *gram;   /* K diag(weight, 0) K' with R in place of L R, lower triangle */
    double *factor; /* Cholesky factor of S */
    double *work;
    double tau;
    double interval;
    int iteration;
    int next_update;
};

static double row_product(const device_sparse_matrix_csr_t *matrix, int row, const double *x)
{
    double sum = 0.0;
    for (int k = matrix->row_ptr[row]; k < matrix->row_ptr[row + 1]; ++k)
        sum += matrix->val[k] * x[matrix->col_ind[k]];
    return sum;
}

static double clip(double value, double lower, double upper)
{
    return fmax(lower, fmin(value, upper));
}

static void apply_root(const dual_block_context_t *block, const double *in, double *out)
{
    int k = block->rank;
#pragma omp parallel for schedule(static) if (block->dense_root && k >= 64)
    for (int i = 0; i < k; ++i)
    {
        double value = block->root && !block->dense_root ? block->root[i] * in[i] : in[i];
        if (block->dense_root)
        {
            value = 0.0;
            for (int j = 0; j < k; ++j)
                value += block->root[(size_t)i * k + j] * in[j];
        }
        out[i] = value;
    }
}

/* gram += K diag(change, 0) K' over the sparse rows of K. */
static void add_sparse_gram(dual_block_context_t *block)
{
    const device_sparse_matrix_csr_t *Rt = block->Rt, *At = block->At;
    int rank = block->rank;
#pragma omp parallel for schedule(dynamic, 8)
    for (int row = 0; row < block->size; ++row)
    {
        const device_sparse_matrix_csr_t *matrix = row < rank ? block->R : block->A;
        int local = row < rank ? row : row - rank;
        double *column = block->gram + (size_t)row * block->size;
        for (int k = matrix->row_ptr[local]; k < matrix->row_ptr[local + 1]; ++k)
        {
            int i = matrix->col_ind[k];
            double scaled = (row < rank ? matrix->val[k] : -matrix->val[k]) * block->change[i];
            if (scaled == 0.0)
                continue;
            if (row < rank)
                for (int p = Rt->row_ptr[i]; p < Rt->row_ptr[i + 1]; ++p)
                    if (Rt->col_ind[p] >= row)
                        column[Rt->col_ind[p]] += scaled * Rt->val[p];
            for (int p = At->row_ptr[i]; p < At->row_ptr[i + 1]; ++p)
                if (rank + At->col_ind[p] >= row)
                    column[rank + At->col_ind[p]] -= scaled * At->val[p];
        }
    }
}

/* The same over dense panels of columns of K. */
static void add_dense_gram(dual_block_context_t *block, const int *changed, int count)
{
    const device_sparse_matrix_csr_t *Rt = block->Rt, *At = block->At;
    const double one = 1.0;
    int size = block->size;
    size_t panel_entries = (size_t)size * PANEL_COLUMNS;
    double *panel = (double *)safe_malloc(2 * panel_entries * sizeof(double));
    double *scaled = panel + panel_entries;
    for (int first = 0; first < count; first += PANEL_COLUMNS)
    {
        int width = count - first < PANEL_COLUMNS ? count - first : PANEL_COLUMNS;
        memset(panel, 0, (size_t)size * width * sizeof(double));
#pragma omp parallel for schedule(static)
        for (int p = 0; p < width; ++p)
        {
            int i = changed[first + p];
            double *column = panel + (size_t)p * size;
            for (int k = Rt->row_ptr[i]; k < Rt->row_ptr[i + 1]; ++k)
                column[Rt->col_ind[k]] += Rt->val[k];
            for (int k = At->row_ptr[i]; k < At->row_ptr[i + 1]; ++k)
                column[block->rank + At->col_ind[k]] -= At->val[k];
            for (int j = 0; j < size; ++j)
                scaled[(size_t)p * size + j] = block->change[i] * column[j];
        }
#pragma omp parallel for schedule(dynamic)
        for (int start = 0; start < size; start += TILE_COLUMNS)
        {
            int columns = size - start < TILE_COLUMNS ? size - start : TILE_COLUMNS, rows = size - start;
            dgemm_("N",
                   "T",
                   &rows,
                   &columns,
                   &width,
                   &one,
                   panel + start,
                   &size,
                   scaled + start,
                   &size,
                   &one,
                   block->gram + start + (size_t)start * size,
                   &size);
        }
    }
    free(panel);
}

static void add_gram(dual_block_context_t *block)
{
    const int *lifted = block->Rt->row_ptr, *linear = block->At->row_ptr;
    int *changed = (int *)safe_malloc((size_t)block->variables * sizeof(int));
    int count = 0;
    double pairs = 0.0;
    for (int i = 0; i < block->variables; ++i)
    {
        if (block->change[i] == 0.0)
            continue;
        double entries = lifted[i + 1] - lifted[i] + linear[i + 1] - linear[i];
        pairs += entries * entries;
        changed[count++] = i;
    }
    /* An indexed update costs about eight times a dgemm one. */
    if (8.0 * pairs < (double)count * block->size * block->size)
        add_sparse_gram(block);
    else
        add_dense_gram(block, changed, count);
    free(changed);
}

/* factor = [L G11 L, .; G21 L, G22], lower triangle. */
static void copy_gram_with_root(dual_block_context_t *block)
{
    int k = block->rank, n = block->size, rows = n - k;
    const double one = 1.0, zero = 0.0;
    memcpy(block->factor, block->gram, (size_t)n * n * sizeof(double));
    if (!block->root)
        return;
    if (!block->dense_root)
    {
        for (int j = 0; j < k; ++j)
            for (int i = j; i < n; ++i)
                block->factor[(size_t)j * n + i] *= block->root[j] * (i < k ? block->root[i] : 1.0);
        return;
    }
    double *product = (double *)safe_malloc((size_t)n * k * sizeof(double));
    for (int j = 0; j < k; ++j)
        for (int i = 0; i < j; ++i)
            block->factor[(size_t)j * n + i] = block->factor[(size_t)i * n + j];
    dgemm_("N", "N", &n, &k, &k, &one, block->factor, &n, block->root, &k, &zero, product, &n);
    dgemm_("N", "N", &k, &k, &k, &one, block->root, &k, product, &n, &zero, block->factor, &n);
    for (int j = 0; j < k; ++j)
        memcpy(block->factor + (size_t)j * n + k, product + (size_t)j * n + k, (size_t)rows * sizeof(double));
    free(product);
}

/* Dependent rows of A make S singular up to the shift. */
static void factorize(dual_block_context_t *block)
{
    int n = block->size, info = 1;
    for (double shift = DUAL_BLOCK_DIAGONAL_SHIFT; info != 0 && shift < 1.0; shift *= 100.0)
    {
        copy_gram_with_root(block);
#pragma omp parallel for schedule(static) if (n >= 128)
        for (int j = 0; j < n; ++j)
        {
            double *column = block->factor + (size_t)j * n;
            for (int i = j; i < n; ++i)
                column[i] *= block->tau;
            column[j] *= 1.0 + shift;
            if (j < block->rank)
                column[j] += 1.0;
            else
                column[j] += block->tau * block->slack_weight[j - block->rank];
            if (!(column[j] > 0.0)) /* an empty equality row */
                column[j] = 1.0;
        }
        dpotrf_("L", &n, block->factor, &n, &info);
    }
    if (info != 0)
    {
        fprintf(stderr, "Error: the dual block could not be factorized (info=%d).\n", info);
        exit(EXIT_FAILURE);
    }
}

static void primal_step(pdhg_solver_state_t *state, dual_block_context_t *block)
{
    const double *x = state->current_primal_solution, *y = block->dual + block->rank;
    apply_root(block, block->dual, block->work);
#pragma omp parallel for schedule(static) if (block->variables >= 1024)
    for (int i = 0; i < block->variables; ++i)
    {
        double gradient =
            state->objective_vector[i] + row_product(block->Rt, i, block->work) - row_product(block->At, i, y);
        double step = block->tau * block->weight[i];
        double next = clip((x[i] - step * gradient) / (1.0 + step * block->diagonal[i]),
                           state->variable_lower_bound[i],
                           state->variable_upper_bound[i]);
        state->pdhg_primal_solution[i] = next;
        state->reflected_primal_solution[i] = 2.0 * next - x[i];
    }
}

/* Solves S (dual+ - dual) = K (2 (x, s)+ - (x, s)) - (u, 0). */
static void dual_step(pdhg_solver_state_t *state, dual_block_context_t *block)
{
    const double *point = state->reflected_primal_solution, *y = block->dual + block->rank;
    double *row_step = block->direction + block->rank;
    int one = 1, info = 0;
#pragma omp parallel for schedule(static) if (block->R->num_nonzeros >= 1024)
    for (int j = 0; j < block->rank; ++j)
        block->work[j] = row_product(block->R, j, point);
    apply_root(block, block->work, block->direction);
    for (int j = 0; j < block->rank; ++j)
        block->direction[j] -= block->dual[j];
#pragma omp parallel for schedule(static) if (block->A->num_nonzeros >= 1024)
    for (int r = 0; r < block->rows; ++r)
    {
        double next = clip(block->slack[r] - block->tau * block->slack_weight[r] * y[r],
                           state->constraint_lower_bound[r],
                           state->constraint_upper_bound[r]);
        block->next_slack[r] = next;
        row_step[r] = 2.0 * next - block->slack[r] - row_product(block->A, r, point);
    }
    dpotrs_("L", &block->size, &one, block->factor, &block->size, block->direction, &block->size, &info);
}

/* Balances the primal and dual motion of the last step, then refreshes the weights and S. */
static void update_metric(pdhg_solver_state_t *state, dual_block_context_t *block)
{
    const double *next = state->pdhg_primal_solution, *row_step = block->direction + block->rank;
    double primal = 0.0, dual = 0.0;
    apply_root(block, block->direction, block->work);
#pragma omp parallel for schedule(static) reduction(+ : primal, dual) if (block->variables >= 1024)
    for (int i = 0; i < block->variables; ++i)
    {
        double step = next[i] - state->current_primal_solution[i];
        double force = row_product(block->Rt, i, block->work) - row_product(block->At, i, row_step);
        primal += step * step / block->weight[i];
        dual += block->weight[i] * force * force;
        bool clamped = next[i] <= state->variable_lower_bound[i] || next[i] >= state->variable_upper_bound[i];
        double weight = block->scale[i] * (clamped ? DUAL_BLOCK_CLAMPED_STEP : 1.0);
        block->change[i] = weight - block->weight[i];
        block->weight[i] = weight;
    }
    for (int r = 0; r < block->rows; ++r)
    {
        if (block->slack_scale[r] == 0.0)
            continue;
        double slack = block->next_slack[r], step = slack - block->slack[r];
        primal += step * step / block->slack_weight[r];
        dual += block->slack_weight[r] * row_step[r] * row_step[r];
        bool clamped = slack <= state->constraint_lower_bound[r] || slack >= state->constraint_upper_bound[r];
        block->slack_weight[r] = block->slack_scale[r] * (clamped ? DUAL_BLOCK_CLAMPED_STEP : 1.0);
    }
    block->tau = dual_block_next_tau(block->tau, sqrt(primal), sqrt(dual));
    state->step_size = block->tau;
    add_gram(block);
    factorize(block);
}

/* x+, y+ with the sign its row allows, and the last step. */
static void store_candidate(pdhg_solver_state_t *state, const dual_block_context_t *block)
{
    for (int r = 0; r < block->rows; ++r)
    {
        double step = block->direction[block->rank + r], y = block->dual[block->rank + r] + step;
        bool allowed =
            y > 0.0 ? isfinite(state->constraint_lower_bound[r]) : isfinite(state->constraint_upper_bound[r]);
        state->pdhg_dual_solution[r] = allowed ? y : 0.0;
        state->delta_dual_solution[r] = step;
    }
    pdhcg_device_vector_sub(
        state->delta_primal_solution, state->pdhg_primal_solution, state->current_primal_solution, block->variables);
}

static void relax(pdhg_solver_state_t *state, dual_block_context_t *block)
{
    double *x = state->current_primal_solution;
#pragma omp parallel for schedule(static) if (block->variables >= 1024)
    for (int i = 0; i < block->variables; ++i)
        x[i] += DUAL_BLOCK_RELAXATION * (state->pdhg_primal_solution[i] - x[i]);
    for (int r = 0; r < block->rows; ++r)
        block->slack[r] += DUAL_BLOCK_RELAXATION * (block->next_slack[r] - block->slack[r]);
    for (int j = 0; j < block->size; ++j)
        block->dual[j] += DUAL_BLOCK_RELAXATION * block->direction[j];
}

void pdhcg_device_dual_block_execute(pdhg_solver_state_t *state, int iterations)
{
    dual_block_context_t *block = state->inner_solver->dual_block;
    for (int k = 1; k <= iterations; ++k)
    {
        primal_step(state, block);
        dual_step(state, block);
        if (k == iterations)
            store_candidate(state, block);
        if (++block->iteration == block->next_update)
        {
            update_metric(state, block);
            block->interval *= DUAL_BLOCK_UPDATE_GROWTH;
            block->next_update += (int)block->interval;
        }
        relax(state, block);
    }
}

/* False when the sparse part of H is not a nonnegative diagonal. */
static bool initialize_diagonal(dual_block_context_t *block, const quadratic_objective_term_t *q)
{
    if (!quadratic_type_has_sparse_component(q->quad_obj_type))
        return true;
    const device_sparse_matrix_csr_t *Q = q->objective_sparse_matrix;
    for (int i = 0; i < Q->num_rows; ++i)
        for (int k = Q->row_ptr[i]; k < Q->row_ptr[i + 1]; ++k)
        {
            if (Q->val[k] < 0.0 || (Q->col_ind[k] != i && Q->val[k] != 0.0))
                return false;
            block->diagonal[i] += Q->val[k];
        }
    return true;
}

/* Symmetric square root of a dense M; false when M has a negative eigenvalue. */
static bool initialize_dense_root(dual_block_context_t *block, const double *middle)
{
    const double one = 1.0, zero = 0.0;
    int k = block->rank, info = 0, lwork = -1;
    size_t entries = (size_t)k * k;
    double query, *values = (double *)safe_malloc((size_t)k * sizeof(double));
    double *vectors = (double *)safe_malloc(2 * entries * sizeof(double)), *scaled = vectors + entries;
    memcpy(vectors, middle, entries * sizeof(double));
    dsyev_("V", "L", &k, vectors, &k, values, &query, &lwork, &info);
    lwork = (int)query;
    double *work = (double *)safe_malloc((size_t)lwork * sizeof(double));
    dsyev_("V", "L", &k, vectors, &k, values, work, &lwork, &info);
    free(work);
    bool semidefinite = info == 0 && values[0] >= -1e-12 * fabs(values[k - 1]);
    if (semidefinite)
    {
        for (int j = 0; j < k; ++j)
            for (int i = 0; i < k; ++i)
                scaled[(size_t)j * k + i] = vectors[(size_t)j * k + i] * sqrt(fmax(values[j], 0.0));
        block->dense_root = true;
        block->root = (double *)safe_malloc(entries * sizeof(double));
        dgemm_("N", "T", &k, &k, &k, &one, scaled, &k, vectors, &k, &zero, block->root, &k);
    }
    free(values);
    free(vectors);
    return semidefinite;
}

static bool initialize_root(dual_block_context_t *block, const quadratic_objective_term_t *q)
{
    if (q->lowrank_middle_type == PDHCG_D_DENSE)
        return initialize_dense_root(block, q->d_middle_dense);
    if (q->lowrank_middle_type != PDHCG_D_DIAG)
        return true;
    block->root = (double *)safe_malloc((size_t)block->rank * sizeof(double));
    for (int i = 0; i < block->rank; ++i)
    {
        if (!(q->d_middle_diag[i] >= 0.0))
            return false;
        block->root[i] = sqrt(q->d_middle_diag[i]);
    }
    return true;
}

/* The scales of dual_block_rules.h, and slack_scale = diag(A diag(scale) A'). */
static void initialize_scales(const pdhg_solver_state_t *state, dual_block_context_t *block)
{
    const quadratic_objective_term_t *q = state->quadratic_objective_term;
    const device_sparse_matrix_csr_t *Rt = block->Rt, *A = block->A, *At = block->At;
    int n = block->variables;
    if (q->lowrank_middle_type == PDHCG_D_DIAG)
        pdhcg_device_compute_csr_row_sq_norm_weighted(
            Rt->row_ptr, Rt->col_ind, Rt->val, q->d_middle_diag, block->scale, n);
    else if (q->lowrank_middle_type == PDHCG_D_DENSE)
        pdhcg_device_compute_csr_row_quad_form_dense(
            Rt->row_ptr, Rt->col_ind, Rt->val, q->d_middle_dense, block->rank, block->scale, n);
    else
        pdhcg_device_compute_csr_row_sq_norm(Rt->row_ptr, Rt->val, block->scale, n);
    pdhcg_device_compute_csr_row_sq_norm(At->row_ptr, At->val, block->change, n);
    dual_block_scales(n, block->diagonal, block->change, block->scale);
    for (int i = 0; i < n; ++i)
        block->change[i] = block->weight[i] = block->scale[i];
    for (int r = 0; r < block->rows; ++r)
    {
        double norm = 0.0;
        for (int k = A->row_ptr[r]; k < A->row_ptr[r + 1]; ++k)
            norm += A->val[k] * A->val[k] * block->scale[A->col_ind[k]];
        bool equality = state->constraint_lower_bound[r] == state->constraint_upper_bound[r];
        block->slack_scale[r] = equality ? 0.0 : norm > 0.0 ? norm : 1.0;
        block->slack_weight[r] = block->slack_scale[r];
    }
}

/* Without a curved variable, 1 / the largest row norm of K. */
static double initial_tau(const dual_block_context_t *block)
{
    double tau = dual_block_curvature_tau(block->variables, block->diagonal, block->scale), largest = 0.0;
    if (tau > 0.0)
        return tau;
    for (int j = 0; j < block->size; ++j)
        largest = fmax(largest, block->gram[(size_t)j * block->size + j]);
    return largest > 0.0 ? 1.0 / sqrt(largest) : 1.0;
}

static void initialize_iterates(const pdhg_solver_state_t *state, dual_block_context_t *block)
{
    const double *x = state->current_primal_solution;
    for (int j = 0; j < block->rank; ++j)
        block->work[j] = row_product(block->R, j, x);
    apply_root(block, block->work, block->dual);
    memcpy(block->dual + block->rank, state->current_dual_solution, (size_t)block->rows * sizeof(double));
    for (int r = 0; r < block->rows; ++r)
        block->slack[r] =
            clip(row_product(block->A, r, x), state->constraint_lower_bound[r], state->constraint_upper_bound[r]);
}

dual_block_context_t *pdhcg_device_dual_block_create(pdhg_solver_state_t *state)
{
    const quadratic_objective_term_t *q = state->quadratic_objective_term;
    dual_block_context_t *block = (dual_block_context_t *)safe_calloc(1, sizeof(*block));
    block->R = q->objective_lowrank_matrix;
    block->Rt = q->objective_lowrank_matrix_t;
    block->A = state->constraint_matrix;
    block->At = state->constraint_matrix_t;
    block->variables = state->num_variables;
    block->rows = state->num_constraints;
    block->rank = q->num_rank_lowrank_obj;
    block->size = block->rank + block->rows;
    size_t n = (size_t)block->variables, m = (size_t)block->rows, size = (size_t)block->size;
    block->diagonal = (double *)safe_calloc(n, sizeof(double));
    if (!initialize_diagonal(block, q) || !initialize_root(block, q))
    {
        pdhcg_device_dual_block_destroy(block);
        return NULL;
    }
    block->dual = (double *)safe_calloc(size, sizeof(double));
    block->direction = (double *)safe_calloc(size, sizeof(double));
    block->slack = (double *)safe_calloc(m, sizeof(double));
    block->next_slack = (double *)safe_calloc(m, sizeof(double));
    block->weight = (double *)safe_calloc(n, sizeof(double));
    block->slack_weight = (double *)safe_calloc(m, sizeof(double));
    block->scale = (double *)safe_calloc(n, sizeof(double));
    block->slack_scale = (double *)safe_calloc(m, sizeof(double));
    block->change = (double *)safe_calloc(n, sizeof(double));
    block->gram = (double *)safe_calloc(size * size, sizeof(double));
    block->factor = (double *)safe_malloc(size * size * sizeof(double));
    block->work = (double *)safe_calloc((size_t)block->rank, sizeof(double));

    initialize_scales(state, block);
    initialize_iterates(state, block);
    add_gram(block);
    block->tau = initial_tau(block);
    factorize(block);
    block->interval = DUAL_BLOCK_FIRST_UPDATE;
    block->next_update = DUAL_BLOCK_FIRST_UPDATE;
    state->step_size = block->tau;
    state->primal_weight = 1.0;
    return block;
}

void pdhcg_device_dual_block_destroy(dual_block_context_t *block)
{
    if (!block)
        return;
    double *buffers[] = {block->diagonal,
                         block->root,
                         block->dual,
                         block->direction,
                         block->slack,
                         block->next_slack,
                         block->weight,
                         block->slack_weight,
                         block->scale,
                         block->slack_scale,
                         block->change,
                         block->gram,
                         block->factor,
                         block->work};
    for (size_t i = 0; i < sizeof(buffers) / sizeof(buffers[0]); ++i)
        free(buffers[i]);
    free(block);
}
