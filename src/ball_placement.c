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

#include "ball_placement.h"
#include "cone_utils.h"
#include "pdhcg.h"
#include "permute.h"
#include "utils.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>

/* The entries of all balls, one ball after the other: a variable j, or num_variables + i for constant i. */
typedef struct
{
    int num_balls, num_entries, num_constants;
    int *entries;
    double *constants;
    int *new_row; /* -1 on the rows of the balls, 0 on the others */
} balls_t;

static int row_length(const CsrComponent *matrix, int row)
{
    return matrix->row_ptr[row + 1] - matrix->row_ptr[row];
}

/* The affine cone holds available variables in a ball if its last entries are positive constants and the others are
   constants or a * x_j with one |a|. Returns |a| and makes the variables unavailable, or returns 0. */
static double claim_ball(const qp_problem_t *problem, int cone, bool *available)
{
    const cone_blocks_t *cones = &problem->affine_cones;
    const CsrComponent *A = problem->constraint_matrix;
    const double *g = problem->affine_cone_offset;
    const bool rotated = cones->type[cone] == CONE_ROTATED_SOC;
    if (!rotated && cones->type[cone] != CONE_STANDARD_SOC)
        return 0.0;
    const int start = cones->start_idx[cone], last = start + cone_block_length(cones, cone) - 1;
    const int end = rotated ? last - 1 : last;
    if (row_length(A, end) > 0 || row_length(A, last) > 0 || g[end] <= 0.0 || g[last] <= 0.0)
        return 0.0;

    double size = 0.0, radius2 = rotated ? 2.0 * g[end] * g[last] : g[last] * g[last];
    int row = start;
    for (; row < end; ++row)
    {
        const int length = row_length(A, row), k = A->row_ptr[row];
        if (length == 0)
        {
            radius2 -= g[row] * g[row];
            continue;
        }
        const double a = fabs(A->val[k]);
        if (length > 1 || g[row] != 0.0 || a == 0.0 || (size > 0.0 && a != size) || !available[A->col_ind[k]])
            break;
        size = a;
        available[A->col_ind[k]] = false;
    }
    if (row == end && radius2 > 0.0)
        return size;
    while (--row >= start)
        if (row_length(A, row) > 0)
            available[A->col_ind[A->row_ptr[row]]] = true;
    return 0.0;
}

static balls_t find_balls(const qp_problem_t *problem)
{
    const int n = problem->num_variables;
    const size_t m = (size_t)problem->num_constraints;
    const cone_blocks_t *cones = &problem->affine_cones;
    const CsrComponent *A = problem->constraint_matrix;
    balls_t balls = {.entries = (int *)safe_malloc(m * sizeof(int)),
                     .constants = (double *)safe_malloc(m * sizeof(double)),
                     .new_row = (int *)safe_calloc(m, sizeof(int))};

    bool *available = (bool *)safe_malloc((size_t)n * sizeof(bool));
    for (int j = 0; j < n; ++j)
        available[j] = !isfinite(problem->variable_lower_bound[j]) && !isfinite(problem->variable_upper_bound[j]);
    for (int cone = 0; cone < problem->cones.num_cones; ++cone)
        memset(available + problem->cones.start_idx[cone], 0, (size_t)cone_block_length(&problem->cones, cone));

    for (int cone = 0; cone < cones->num_cones; ++cone)
    {
        const double size = claim_ball(problem, cone, available);
        if (size == 0.0)
            continue;
        ++balls.num_balls;
        const int start = cones->start_idx[cone], end = start + cone_block_length(cones, cone);
        for (int row = start; row < end; ++row)
        {
            const bool constant = row_length(A, row) == 0;
            balls.entries[balls.num_entries++] = constant ? n + balls.num_constants : A->col_ind[A->row_ptr[row]];
            if (constant)
                balls.constants[balls.num_constants++] = problem->affine_cone_offset[row] / size;
            balls.new_row[row] = -1;
        }
    }
    free(available);
    return balls;
}

static void append_values(double **values, int size, int count, double value)
{
    *values = (double *)safe_realloc(*values, (size_t)(size + count) * sizeof(double));
    for (int i = size; i < size + count; ++i)
        (*values)[i] = value;
}

static void append_fixed_columns(qp_problem_t *problem, const double *values, int count)
{
    const int n = problem->num_variables;
    append_values(&problem->objective_vector, n, count, 0.0);
    append_values(&problem->variable_lower_bound, n, count, -INFINITY);
    append_values(&problem->variable_upper_bound, n, count, INFINITY);
    if (!problem->primal_start)
        append_values(&problem->primal_start, 0, n, 0.0);
    append_values(&problem->primal_start, n, count, 0.0);
    memcpy(problem->primal_start + n, values, (size_t)count * sizeof(double));

    CsrComponent *Q = problem->objective_sparse_matrix;
    if (Q && Q->row_ptr)
    {
        Q->row_ptr = (int *)safe_realloc(Q->row_ptr, ((size_t)(n + count) + 1) * sizeof(int));
        for (int j = n; j < n + count; ++j)
            Q->row_ptr[j + 1] = Q->row_ptr[n];
    }

    cone_blocks_t *cones = &problem->cones;
    if (!cones->is_fixed)
        cones->is_fixed = (char *)safe_calloc((size_t)n, sizeof(char));
    cones->is_fixed = (char *)safe_realloc(cones->is_fixed, (size_t)(n + count) * sizeof(char));
    memset(cones->is_fixed + n, 1, (size_t)count * sizeof(char));
    cones->fixed_mask_size = problem->num_variables = n + count;
}

/* Move the cones whose rows have new_row < 0 to the variables, where they take the columns from `column` on. */
static void move_cones(qp_problem_t *problem, const int *new_row, int num_moved, int column)
{
    cone_blocks_t *rows = &problem->affine_cones, *variables = &problem->cones;
    int next = cone_blocks_grow(variables, num_moved), kept = 0;
    for (int cone = 0; cone < rows->num_cones; ++cone)
    {
        if (new_row[rows->start_idx[cone]] < 0)
        {
            variables->start_idx[next] = column;
            variables->v_dim[next] = rows->v_dim[cone];
            variables->type[next++] = rows->type[cone];
            column += cone_block_length(rows, cone);
            continue;
        }
        rows->start_idx[kept] = rows->start_idx[cone];
        rows->v_dim[kept] = rows->v_dim[cone];
        rows->type[kept] = rows->type[cone];
        if (rows->power_alpha)
            rows->power_alpha[kept] = rows->power_alpha[cone];
        ++kept;
    }
    rows->num_cones = kept;
    if (kept == 0)
        cone_blocks_free(rows);
}

ball_placement_t *place_balls_on_variables(const qp_problem_t *original)
{
    if (original->affine_cones.num_cones == 0)
        return NULL;
    balls_t balls = find_balls(original);
    ball_placement_t *placement = NULL;
    if (balls.num_balls > 0)
    {
        qp_problem_t *problem = deepcopy_problem(original);
        append_fixed_columns(problem, balls.constants, balls.num_constants);

        /* The balls come after all other columns. */
        const int num_columns = problem->num_variables, first = num_columns - balls.num_entries;
        int *new_column = (int *)safe_malloc((size_t)num_columns * sizeof(int));
        int *order = (int *)safe_malloc((size_t)num_columns * sizeof(int));
        memset(new_column, -1, (size_t)num_columns * sizeof(int));
        for (int i = 0; i < balls.num_entries; ++i)
            new_column[balls.entries[i]] = first + i;
        for (int j = 0, next = 0; j < num_columns; ++j)
        {
            if (new_column[j] < 0)
                new_column[j] = next++;
            order[new_column[j]] = j;
        }
        permute_problem_data(problem, NULL, order);
        free(order);
        for (int cone = 0; cone < problem->cones.num_cones; ++cone)
            problem->cones.start_idx[cone] = new_column[problem->cones.start_idx[cone]];
        move_cones(problem, balls.new_row, balls.num_balls, first);
        remove_rows(problem, balls.new_row);

        placement = (ball_placement_t *)safe_malloc(sizeof(ball_placement_t));
        placement->problem = problem;
        placement->new_column = new_column;
        placement->new_row = balls.new_row;
        balls.new_row = NULL;
    }
    free(balls.entries);
    free(balls.constants);
    free(balls.new_row);
    return placement;
}

void restore_placed_balls(pdhcg_result_t *result, const qp_problem_t *original, const ball_placement_t *placement)
{
    if (!result || !result->primal_solution || !placement)
        return;
    const int n = original->num_variables, m = original->num_constraints;
    const cone_blocks_t *cones = &original->affine_cones;
    const CsrComponent *A = original->constraint_matrix;
    const double *g = original->affine_cone_offset;
    double *x = (double *)safe_malloc((size_t)n * sizeof(double));
    double *y = (double *)safe_malloc((size_t)m * sizeof(double));
    double *reduced_cost = (double *)safe_malloc((size_t)n * sizeof(double));
    for (int j = 0; j < n; ++j)
    {
        x[j] = result->primal_solution[placement->new_column[j]];
        reduced_cost[j] = result->reduced_cost[placement->new_column[j]];
    }
    for (int row = 0; row < m; ++row)
        if (placement->new_row[row] >= 0)
            y[row] = result->dual_solution[placement->new_row[row]];

    /* At a point (v, s, t) of the boundary the multiplier is mu * (-v, t, s), at (v, z) it is mu * (-v, z). Its entries
       for the variables are their reduced costs. */
    for (int cone = 0; cone < cones->num_cones; ++cone)
    {
        const int start = cones->start_idx[cone], last = start + cone_block_length(cones, cone) - 1;
        const int end = cones->type[cone] == CONE_ROTATED_SOC ? last - 1 : last;
        if (placement->new_row[start] >= 0)
            continue;
        double product = 0.0, norm2 = 0.0;
        for (int row = start; row < end; ++row)
        {
            if (row_length(A, row) == 0)
                continue;
            const int j = A->col_ind[A->row_ptr[row]];
            const double a = A->val[A->row_ptr[row]], v = a * x[j];
            y[row] = reduced_cost[j] / a;
            reduced_cost[j] = 0.0;
            product -= y[row] * v;
            norm2 += v * v;
        }
        const double mu = product > 0.0 ? product / norm2 : 0.0;
        for (int row = start; row < end; ++row)
            if (row_length(A, row) == 0)
                y[row] = -mu * g[row];
        y[end] = mu * g[last];
        y[last] = mu * g[end];
    }
    free(result->primal_solution);
    free(result->dual_solution);
    free(result->reduced_cost);
    result->primal_solution = x;
    result->dual_solution = y;
    result->reduced_cost = reduced_cost;
    result->num_variables = n;
    result->num_constraints = m;
    result->num_nonzeros = original->constraint_matrix_num_nonzeros;
}

void ball_placement_free(ball_placement_t *placement)
{
    if (!placement)
        return;
    qp_problem_free(placement->problem);
    free(placement->new_column);
    free(placement->new_row);
    free(placement);
}
