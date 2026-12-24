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

#include "presolve_wrapper.h"
#include "cone_utils.h"
#include "pdhcg.h"
#include "solver.h"
#include "utils.h"
#include <stdio.h>

#ifdef PDHCG_WITH_SPRUCE

#include <float.h>
#include <limits.h>
#include <math.h>
#include <spruce/spruce.h>
#include <stdlib.h>
#include <string.h>

/* The problem in Spruce's form, with the arrays built for it. */
typedef struct
{
    SpruceProblem problem;
    void *owned[32];
    int num_owned;
} spruce_input_t;

static void *own(spruce_input_t *input, size_t count, size_t size)
{
    void *array = safe_calloc(count > 0 ? count : 1, size);
    input->owned[input->num_owned++] = array;
    return array;
}

static void free_input(spruce_input_t *input)
{
    for (int i = 0; i < input->num_owned; ++i)
        free(input->owned[i]);
}

static double absent_if_huge(double bound)
{
    return fabs(bound) >= 1e20 ? copysign(INFINITY, bound) : bound;
}

/* Entry i of a cone in Spruce's order is entry slots[i] of PDHCG's block. */
static void cone_slots(cone_type_t type, int v_dim, int *slots)
{
    int length = cone_length(type, v_dim);
    /* SOC (t, x) and RSOC (u, v, x) end with their heads in PDHCG. */
    int heads = type == CONE_STANDARD_SOC ? 1 : (type == CONE_ROTATED_SOC ? 2 : 0);
    for (int i = 0; i < length; ++i)
        slots[i] = i < heads ? length - heads + i : i - heads;
    if (type == CONE_PSD) /* the lower triangle by rows, against by columns */
        for (int row = 0, i = 0; row < v_dim; ++row)
            for (int column = 0; column <= row; ++column)
                slots[i++] = column * (2 * v_dim - column + 1) / 2 + row - column;
}

/* Rows in Spruce's order: the linear ones, then those of the affine cones, cone by cone. */
static int *spruce_rows(const qp_problem_t *problem, int *num_linear)
{
    const cone_blocks_t *cones = &problem->affine_cones;
    int *order = (int *)safe_malloc(((size_t)problem->num_constraints + 1) * sizeof(int));
    bool *in_cone = (bool *)safe_calloc((size_t)problem->num_constraints + 1, sizeof(bool));
    int next = 0;
    for (int c = 0; c < cones->num_cones; ++c)
        for (int i = 0; i < cone_block_length(cones, c); ++i)
            in_cone[cones->start_idx[c] + i] = true;
    for (int row = 0; row < problem->num_constraints; ++row)
        if (!in_cone[row])
            order[next++] = row;
    *num_linear = next;
    for (int c = 0; c < cones->num_cones; ++c)
    {
        int length = cone_block_length(cones, c);
        cone_slots(cones->type[c], cones->v_dim[c], order + next);
        for (int i = 0; i < length; ++i)
            order[next + i] += cones->start_idx[c];
        next += length;
    }
    free(in_cone);
    return order;
}

static SpruceSparse
selected_rows(spruce_input_t *input, const CsrComponent *matrix, const int *selection, int rows, int columns)
{
    SpruceSparse view = {.rows = rows, .cols = columns};
    if (rows == 0)
        return view;
    int64_t *row_start = (int64_t *)own(input, (size_t)rows + 1, sizeof(int64_t));
    for (int i = 0; i < rows; ++i)
        row_start[i + 1] = row_start[i] + matrix->row_ptr[selection[i] + 1] - matrix->row_ptr[selection[i]];
    int32_t *column_indices = (int32_t *)own(input, (size_t)row_start[rows], sizeof(int32_t));
    double *values = (double *)own(input, (size_t)row_start[rows], sizeof(double));
    for (int i = 0; i < rows; ++i)
    {
        size_t count = (size_t)(row_start[i + 1] - row_start[i]);
        if (count == 0)
            continue;
        memcpy(column_indices + row_start[i], matrix->col_ind + matrix->row_ptr[selection[i]], count * sizeof(int32_t));
        memcpy(values + row_start[i], matrix->val + matrix->row_ptr[selection[i]], count * sizeof(double));
    }
    view.nnz = row_start[rows];
    view.row_start = row_start;
    view.col = column_indices;
    view.val = values;
    return view;
}

static SpruceSparse input_matrix(spruce_input_t *input, const CsrComponent *matrix, int rows, int columns)
{
    SpruceSparse view = {.rows = rows, .cols = columns};
    if (rows == 0)
        return view;
    int64_t *row_start = (int64_t *)own(input, (size_t)rows + 1, sizeof(int64_t));
    for (int i = 0; i <= rows; ++i)
        row_start[i] = matrix->row_ptr[i];
    view.nnz = row_start[rows];
    view.row_start = row_start;
    view.col = matrix->col_ind;
    view.val = matrix->val;
    return view;
}

/* Spruce wants the members of a cone free: a fixed one gets a row x_j = value after the rows of A. */
static void
add_fixed_rows(spruce_input_t *input, const qp_problem_t *source, int num_fixed, double *lower, double *upper)
{
    SpruceSparse *A = &input->problem.A;
    size_t nnz = (size_t)A->nnz;
    int64_t *row_start = (int64_t *)own(input, (size_t)A->rows + num_fixed + 1, sizeof(int64_t));
    int32_t *columns = (int32_t *)own(input, nnz + num_fixed, sizeof(int32_t));
    double *values = (double *)own(input, nnz + num_fixed, sizeof(double));
    if (A->rows > 0)
        memcpy(row_start, A->row_start, ((size_t)A->rows + 1) * sizeof(int64_t));
    if (nnz > 0)
    {
        memcpy(columns, A->col, nnz * sizeof(int32_t));
        memcpy(values, A->val, nnz * sizeof(double));
    }
    for (int j = 0; j < source->num_variables; ++j)
    {
        if (!source->cones.is_fixed[j])
            continue;
        lower[A->rows] = upper[A->rows] = source->primal_start ? source->primal_start[j] : 0.0;
        columns[A->nnz] = j;
        values[A->nnz] = 1.0;
        row_start[++A->rows] = ++A->nnz;
    }
    A->row_start = row_start;
    A->col = columns;
    A->val = values;
}

static void set_upper_triangle(spruce_input_t *input, const CsrComponent *Q, int n)
{
    SpruceSparse *upper = &input->problem.Q;
    int64_t *row_start = (int64_t *)own(input, (size_t)n + 1, sizeof(int64_t));
    int32_t *columns = (int32_t *)own(input, (size_t)Q->row_ptr[n], sizeof(int32_t));
    double *values = (double *)own(input, (size_t)Q->row_ptr[n], sizeof(double));
    for (int i = 0; i < n; ++i)
    {
        int64_t end = row_start[i];
        for (int k = Q->row_ptr[i]; k < Q->row_ptr[i + 1]; ++k)
            if (Q->col_ind[k] >= i)
            {
                columns[end] = Q->col_ind[k];
                values[end++] = Q->val[k];
            }
        row_start[i + 1] = end;
    }
    *upper = (SpruceSparse){n, n, row_start[n], row_start, columns, values};
}

/* False when M is not diagonal. */
static bool set_lowrank_term(spruce_input_t *input, const qp_problem_t *source)
{
    const CsrComponent *M = source->objective_lowrank_middle_matrix;
    int rank = source->num_rank_lowrank_obj;
    double *weights = (double *)own(input, (size_t)rank, sizeof(double));
    for (int i = 0; i < rank; ++i)
    {
        if (!M || !M->row_ptr)
        {
            weights[i] = 1.0;
            continue;
        }
        for (int k = M->row_ptr[i]; k < M->row_ptr[i + 1]; ++k)
        {
            if (M->col_ind[k] == i)
                weights[i] += M->val[k];
            else if (M->val[k] != 0.0)
                return false;
        }
    }
    input->problem.R = input_matrix(input, source->objective_lowrank_matrix, rank, source->num_variables);
    input->problem.D = weights;
    return true;
}

/* The cones of the variables, or with `affine` those of the rows, whose members follow in order. */
static const SpruceCone *input_cones(spruce_input_t *input, const cone_blocks_t *source, bool affine)
{
    static const SpruceConeType types[NUM_CONE_TYPES] = {[CONE_ROTATED_SOC] = SPRUCE_RSOC,
                                                         [CONE_STANDARD_SOC] = SPRUCE_SOC,
                                                         [CONE_EXPONENTIAL] = SPRUCE_EXP,
                                                         [CONE_POWER] = SPRUCE_POW,
                                                         [CONE_PSD] = SPRUCE_PSD};
    size_t members = 0;
    for (int c = 0; c < source->num_cones; ++c)
        members += (size_t)cone_block_length(source, c);
    SpruceCone *cones = (SpruceCone *)own(input, (size_t)source->num_cones, sizeof(SpruceCone));
    int *index = affine ? NULL : (int *)own(input, members, sizeof(int));
    for (int c = 0; c < source->num_cones; ++c)
    {
        cone_type_t type = source->type[c];
        cones[c].type = types[type];
        cones[c].dim = cone_block_length(source, c);
        cones[c].order = type == CONE_PSD ? source->v_dim[c] : 0;
        cones[c].alpha = type == CONE_POWER ? source->power_alpha[c] : 0.0;
        if (affine)
            continue;
        cone_slots(type, source->v_dim[c], index);
        for (int i = 0; i < cones[c].dim; ++i)
            index[i] += source->start_idx[c];
        cones[c].index = index;
        index += cones[c].dim;
    }
    return cones;
}

static bool build_input(const qp_problem_t *source, spruce_input_t *input)
{
    int n = source->num_variables, num_fixed = 0, num_linear;
    SpruceProblem *problem = &input->problem;
    memset(input, 0, sizeof(*input));
    problem->n = n;
    problem->c = source->objective_vector;
    problem->c0 = source->objective_constant;

    double *bounds = (double *)own(input, 2 * (size_t)n, sizeof(double));
    for (int j = 0; j < n; ++j)
    {
        bounds[j] = absent_if_huge(source->variable_lower_bound[j]);
        bounds[n + j] = absent_if_huge(source->variable_upper_bound[j]);
        num_fixed += source->cones.is_fixed && source->cones.is_fixed[j];
    }
    problem->col_lower = bounds;
    problem->col_upper = bounds + n;

    int *order = input->owned[input->num_owned++] = spruce_rows(source, &num_linear);
    int num_affine = source->num_constraints - num_linear;
    size_t rows = (size_t)num_linear + num_fixed;
    double *sides = (double *)own(input, 2 * rows, sizeof(double));
    for (int i = 0; i < num_linear; ++i)
    {
        sides[i] = absent_if_huge(source->constraint_lower_bound[order[i]]);
        sides[rows + i] = absent_if_huge(source->constraint_upper_bound[order[i]]);
    }
    problem->row_lower = sides;
    problem->row_upper = sides + rows;
    if (num_affine == 0)
        problem->A = input_matrix(input, source->constraint_matrix, num_linear, n);
    else
    {
        double *offset = (double *)own(input, (size_t)num_affine, sizeof(double));
        for (int i = 0; i < num_affine; ++i)
            offset[i] = source->affine_cone_offset[order[num_linear + i]];
        problem->A = selected_rows(input, source->constraint_matrix, order, num_linear, n);
        problem->G = selected_rows(input, source->constraint_matrix, order + num_linear, num_affine, n);
        problem->h = offset;
        problem->n_affine = source->affine_cones.num_cones;
        problem->affine = input_cones(input, &source->affine_cones, true);
    }
    if (num_fixed > 0)
        add_fixed_rows(input, source, num_fixed, sides, sides + rows);

    if (source->objective_sparse_matrix_num_nonzeros > 0)
        set_upper_triangle(input, source->objective_sparse_matrix, n);
    if (source->cones.num_cones > 0)
    {
        problem->n_cones = source->cones.num_cones;
        problem->cones = input_cones(input, &source->cones, false);
    }
    return source->num_rank_lowrank_obj == 0 || set_lowrank_term(input, source);
}

static SpruceOptions *create_options(const SpruceProblem *problem, const pdhg_parameters_t *params)
{
    SpruceOptions *options = spruce_options_create(SPRUCE_PRESET_FIRST_ORDER);
    if (!options)
        return NULL;
    bool diagonal = true;
    for (int i = 0; i < problem->Q.rows; ++i)
        for (int64_t k = problem->Q.row_start[i]; k < problem->Q.row_start[i + 1]; ++k)
            diagonal = diagonal && problem->Q.col[k] == i;
    if (diagonal) /* and it stays diagonal, which the solver exploits */
        spruce_options_set(options, "hessian_growth", 1.0);
    if (problem->n_cones + problem->n_affine > 0) /* elimination costs iterations there */
    {
        spruce_options_set(options, "rule_elimination", 0.0);
        spruce_options_set(options, "rule_block_elimination", 0.0);
    }
    if (params && params->num_threads > 0)
        spruce_options_set(options, "threads", fmin(params->num_threads, 64.0));
    return options;
}

/* The entries at their new rows (NULL: the old ones) and columns; a symmetric matrix comes as its upper triangle. */
static matrix_desc_t
moved_matrix(const SpruceSparse *matrix, const int *row_position, const int *column_position, bool symmetric)
{
    size_t capacity = (size_t)matrix->nnz * (symmetric ? 2 : 1) + 1;
    int *rows = (int *)safe_malloc(capacity * sizeof(int));
    int *columns = (int *)safe_malloc(capacity * sizeof(int));
    double *values = (double *)safe_malloc(capacity * sizeof(double));
    int count = 0;
    for (int i = 0; i < matrix->rows; ++i)
        for (int64_t k = matrix->row_start[i]; k < matrix->row_start[i + 1]; ++k)
        {
            int row = row_position ? row_position[i] : i, column = column_position[matrix->col[k]];
            for (int copy = 0; copy < (symmetric && row != column ? 2 : 1); ++copy)
            {
                rows[count] = copy ? column : row;
                columns[count] = copy ? row : column;
                values[count++] = matrix->val[k];
            }
        }
    matrix_desc_t moved = {.m = matrix->rows, .n = matrix->cols, .fmt = matrix_coo};
    moved.data.coo.nnz = count;
    moved.data.coo.row_ind = rows;
    moved.data.coo.col_ind = columns;
    moved.data.coo.vals = values;
    return moved;
}

static void free_moved_matrix(matrix_desc_t *matrix)
{
    free((void *)matrix->data.coo.row_ind);
    free((void *)matrix->data.coo.col_ind);
    free((void *)matrix->data.coo.vals);
}

static cone_spec_t pdhcg_cone(const SpruceCone *cone)
{
    cone_spec_t spec = {.start_idx = -1, .v_dim = cone->dim - 2, .power_alpha = cone->alpha};
    switch (cone->type)
    {
        case SPRUCE_SOC:
            spec.type = CONE_STANDARD_SOC;
            break;
        case SPRUCE_RSOC:
            spec.type = CONE_ROTATED_SOC;
            break;
        case SPRUCE_EXP:
            spec.type = CONE_EXPONENTIAL;
            break;
        case SPRUCE_POW:
            spec.type = CONE_POWER;
            break;
        default:
            spec.type = CONE_PSD;
            spec.v_dim = cone->order;
            break;
    }
    return spec;
}

/* PDHCG keeps the members of a cone together, in its own order; the other columns stay in sequence. */
static void place_columns(const SpruceProblem *reduced, cone_spec_t *cones, int *position)
{
    int n = reduced->n, next = 0;
    int *owner = (int *)safe_malloc((size_t)n * sizeof(int));
    int *slots = (int *)safe_malloc((size_t)n * sizeof(int));
    for (int j = 0; j < n; ++j)
        owner[j] = -1;
    for (int c = 0; c < reduced->n_cones; ++c)
    {
        cones[c] = pdhcg_cone(&reduced->cones[c]);
        for (int i = 0; i < reduced->cones[c].dim; ++i)
            owner[reduced->cones[c].index[i]] = c;
    }
    for (int j = 0; j < n; ++j)
    {
        if (owner[j] < 0)
        {
            position[j] = next++;
            continue;
        }
        cone_spec_t *cone = &cones[owner[j]];
        if (cone->start_idx >= 0)
            continue;
        cone->start_idx = next;
        cone_slots(cone->type, cone->v_dim, slots);
        for (int i = 0; i < reduced->cones[owner[j]].dim; ++i)
            position[reduced->cones[owner[j]].index[i]] = next + slots[i];
        next += reduced->cones[owner[j]].dim;
    }
    free(owner);
    free(slots);
}

static void place_affine_rows(const SpruceProblem *reduced, cone_spec_t *cones, int *position)
{
    for (int c = 0, start = 0; c < reduced->n_affine; ++c)
    {
        cones[c] = pdhcg_cone(&reduced->affine[c]);
        cones[c].start_idx = start;
        cone_slots(cones[c].type, cones[c].v_dim, position + start);
        for (int i = 0; i < reduced->affine[c].dim; ++i)
            position[start + i] += start;
        start += reduced->affine[c].dim;
    }
}

static qp_problem_t *build_reduced(const SpruceProblem *reduced, int *position, int *affine_position)
{
    int n = reduced->n, rank = reduced->R.rows, num_affine = reduced->G.rows;
    if (reduced->A.nnz + reduced->G.nnz > INT_MAX || reduced->Q.nnz > INT_MAX / 2 || reduced->R.nnz > INT_MAX)
        return NULL;
    cone_spec_t *cones =
        (cone_spec_t *)safe_calloc((size_t)reduced->n_cones + reduced->n_affine + 1, sizeof(cone_spec_t));
    cone_spec_t *affine_cones = cones + reduced->n_cones;
    place_columns(reduced, cones, position);
    place_affine_rows(reduced, affine_cones, affine_position);

    double *objective = (double *)safe_malloc(3 * (size_t)n * sizeof(double));
    double *lower = objective + n, *upper = lower + n;
    for (int j = 0; j < n; ++j)
    {
        objective[position[j]] = reduced->c[j];
        lower[position[j]] = reduced->col_lower[j];
        upper[position[j]] = reduced->col_upper[j];
    }
    double *offset = (double *)safe_malloc(((size_t)num_affine + 1) * sizeof(double));
    for (int i = 0; i < num_affine; ++i)
        offset[affine_position[i]] = reduced->h[i];
    int *diagonal = (int *)safe_malloc(((size_t)rank + 1) * sizeof(int));
    for (int i = 0; i <= rank; ++i)
        diagonal[i] = i;
    matrix_desc_t A = moved_matrix(&reduced->A, NULL, position, false);
    matrix_desc_t Q = moved_matrix(&reduced->Q, position, position, true);
    matrix_desc_t R = moved_matrix(&reduced->R, NULL, position, false);
    matrix_desc_t F = moved_matrix(&reduced->G, affine_position, position, false);
    matrix_desc_t M = {.m = rank, .n = rank, .fmt = matrix_csr};
    M.data.csr.nnz = rank;
    M.data.csr.row_ptr = diagonal;
    M.data.csr.col_ind = diagonal;
    M.data.csr.vals = reduced->D;
    A.n = n;
    qp_problem_t *problem = create_qp_problem(objective,
                                              reduced->Q.rows > 0 ? &Q : NULL,
                                              rank > 0 ? &R : NULL,
                                              rank > 0 ? &M : NULL,
                                              &A,
                                              reduced->row_lower,
                                              reduced->row_upper,
                                              lower,
                                              upper,
                                              &reduced->c0,
                                              reduced->n_cones,
                                              reduced->n_cones > 0 ? cones : NULL,
                                              num_affine > 0 ? &F : NULL,
                                              num_affine > 0 ? offset : NULL,
                                              reduced->n_affine,
                                              num_affine > 0 ? affine_cones : NULL);
    free_moved_matrix(&A);
    free_moved_matrix(&Q);
    free_moved_matrix(&R);
    free_moved_matrix(&F);
    free(offset);
    free(diagonal);
    free(objective);
    free(cones);
    return problem;
}

/* Row i of the matrix times x; *size grows to the sum of the magnitudes of the terms. */
static double row_times(const SpruceSparse *matrix, int i, const double *x, double *size)
{
    double sum = 0.0, magnitude = 0.0;
    for (int64_t k = matrix->row_start[i]; k < matrix->row_start[i + 1]; ++k)
    {
        double term = matrix->val[k] * x[matrix->col[k]];
        sum += term;
        magnitude += fabs(term);
    }
    *size = fmax(*size, magnitude);
    return sum;
}

/* The rows are measured against their right-hand side, so when x is much larger, rounding errors can keep them from the
   tolerance. Then `shifted`, empty before, becomes the problem in z = x - r, with r the point of the bounds nearest 0,
   and r is returned. Otherwise it becomes the problem as it is, and NULL is returned. */
static double *shift_to_bounds(const SpruceProblem *problem, double tolerance, spruce_input_t *shifted)
{
    const SpruceSparse *A = &problem->A, *G = &problem->G, *Q = &problem->Q, *R = &problem->R;
    size_t n = (size_t)problem->n, m = (size_t)A->rows;
    shifted->problem = *problem;

    double *r = (double *)safe_malloc((n + 1) * sizeof(double));
    for (size_t j = 0; j < n; ++j)
        r[j] = fmax(problem->col_lower[j], fmin(0.0, problem->col_upper[j]));

    double *sides = (double *)own(shifted, 2 * m, sizeof(double));
    double *offset = (double *)own(shifted, (size_t)G->rows, sizeof(double));
    double largest_row = 0.0, largest_side = 0.0;
    for (size_t i = 0; i < m; ++i)
    {
        double product = row_times(A, (int)i, r, &largest_row);
        double lower = problem->row_lower[i], upper = problem->row_upper[i];
        sides[i] = lower - product;
        sides[m + i] = upper - product;
        largest_side =
            fmax(largest_side, fmax(isfinite(lower) ? fabs(lower) : 0.0, isfinite(upper) ? fabs(upper) : 0.0));
    }
    for (int i = 0; i < G->rows; ++i)
    {
        offset[i] = problem->h[i] + row_times(G, i, r, &largest_row);
        largest_side = fmax(largest_side, fabs(problem->h[i]));
    }
    if (500.0 * DBL_EPSILON * largest_row <= tolerance * (1.0 + largest_side))
    {
        free(r);
        return NULL;
    }

    double *objective = (double *)own(shifted, n, sizeof(double)); /* H r first, then c + H r */
    double *bounds = (double *)own(shifted, 2 * n, sizeof(double));
    for (int i = 0; i < Q->rows; ++i)
        for (int64_t k = Q->row_start[i]; k < Q->row_start[i + 1]; ++k)
        {
            int j = Q->col[k];
            objective[i] += Q->val[k] * r[j];
            if (j != i)
                objective[j] += Q->val[k] * r[i];
        }
    for (int i = 0; i < R->rows; ++i)
    {
        double weight = problem->D[i] * row_times(R, i, r, &largest_row);
        for (int64_t k = R->row_start[i]; k < R->row_start[i + 1]; ++k)
            objective[R->col[k]] += weight * R->val[k];
    }
    for (size_t j = 0; j < n; ++j)
    {
        shifted->problem.c0 += (problem->c[j] + 0.5 * objective[j]) * r[j];
        objective[j] += problem->c[j];
        bounds[j] = problem->col_lower[j] - r[j];
        bounds[n + j] = problem->col_upper[j] - r[j];
    }
    shifted->problem.c = objective;
    shifted->problem.col_lower = bounds;
    shifted->problem.col_upper = bounds + n;
    shifted->problem.row_lower = sides;
    shifted->problem.row_upper = sides + m;
    shifted->problem.h = offset;
    return r;
}

/* Without columns the affine cones that are left hold constants. */
static bool constants_in_cones(const SpruceProblem *problem, double tolerance)
{
    const double none = 0.0;
    const SprucePointView point = {.x = &none};
    SpruceResiduals residuals;
    return spruce_evaluate(problem, SPRUCE_PRIMAL, &point, &residuals) == SPRUCE_OK &&
        residuals.primal_residual <= tolerance;
}

const char *pdhcg_get_presolve_status_str(int status)
{
    static const char *const names[] = {[PDHCG_PRESOLVE_STATUS_UNCHANGED] = "UNCHANGED",
                                        [PDHCG_PRESOLVE_STATUS_REDUCED] = "REDUCED",
                                        [PDHCG_PRESOLVE_STATUS_PRIMAL_INFEASIBLE] = "PRIMAL_INFEASIBLE",
                                        [PDHCG_PRESOLVE_STATUS_DUAL_INFEASIBLE] = "DUAL_INFEASIBLE",
                                        [PDHCG_PRESOLVE_STATUS_NOT_AVAILABLE] = "NOT_AVAILABLE"};
    return status >= 0 && status <= PDHCG_PRESOLVE_STATUS_NOT_AVAILABLE ? names[status] : "UNKNOWN_STATUS";
}

pdhcg_presolve_info_t *pdhcg_presolve(const qp_problem_t *original_problem, const pdhg_parameters_t *params)
{
    if (!original_problem)
        return NULL;
    double start = monotonic_time_seconds();
    int verbose = params ? params->verbose : 1;
    spruce_input_t input;
    if (!build_input(original_problem, &input))
    {
        free_input(&input);
        if (verbose > 0)
            fprintf(stderr, "Presolve skipped: Spruce takes a diagonal middle matrix only.\n");
        return NULL;
    }

    pdhcg_presolve_info_t *info = (pdhcg_presolve_info_t *)safe_calloc(1, sizeof(pdhcg_presolve_info_t));
    info->num_presolver_rows = input.problem.A.rows;
    info->postsolve_tolerance = 1e-8;
    if (params && params->termination_criteria.eps_feasible_relative > 0.0)
        info->postsolve_tolerance = fmax(1e-10, params->termination_criteria.eps_feasible_relative);

    SpruceOptions *options = create_options(&input.problem, params);
    SprucePresolver *presolver = NULL;
    SpruceStatus status = options ? spruce_create(&input.problem, options, &presolver) : SPRUCE_NO_MEMORY;
    spruce_options_free(options);
    free_input(&input);
    if (status == SPRUCE_OK)
        status = spruce_presolve(presolver);
    info->presolver = presolver;
    spruce_input_t shifted = {0};
    if (status == SPRUCE_OK)
        info->shift = shift_to_bounds(spruce_reduced(presolver), info->postsolve_tolerance, &shifted);

    double records = 0.0;
    if (status == SPRUCE_INFEASIBLE || status == SPRUCE_UNBOUNDED_OR_INFEASIBLE)
    {
        info->presolve_status = status == SPRUCE_INFEASIBLE ? PDHCG_PRESOLVE_STATUS_PRIMAL_INFEASIBLE
                                                            : PDHCG_PRESOLVE_STATUS_DUAL_INFEASIBLE;
        info->problem_solved_during_presolve = true;
    }
    else if (status == SPRUCE_OK && spruce_stat(presolver, "records", &records) == SPRUCE_OK &&
             (records > 0.0 || info->shift))
    {
        const SpruceProblem *reduced = &shifted.problem;
        info->presolve_status = PDHCG_PRESOLVE_STATUS_REDUCED;
        info->num_reduced_variables = reduced->n;
        info->num_reduced_constraints = reduced->A.rows + reduced->G.rows;
        info->num_reduced_affine_rows = reduced->G.rows;
        info->num_reduced_nonzeros = (int)(reduced->A.nnz + reduced->G.nnz);
        info->objective_constant = reduced->c0;
        info->problem_solved_during_presolve = reduced->n == 0;
        info->affine_position = (int *)safe_calloc((size_t)reduced->G.rows + 1, sizeof(int));
        if (reduced->n > 0)
        {
            info->position = (int *)safe_malloc((size_t)reduced->n * sizeof(int));
            info->reduced_problem = build_reduced(reduced, info->position, info->affine_position);
            if (!info->reduced_problem)
                status = SPRUCE_INVALID;
        }
        else if (!constants_in_cones(reduced, info->postsolve_tolerance))
            info->presolve_status = PDHCG_PRESOLVE_STATUS_PRIMAL_INFEASIBLE;
        spruce_release_reduced(presolver);
    }
    free_input(&shifted);
    if (status != SPRUCE_OK && !info->problem_solved_during_presolve)
    {
        if (verbose > 0)
            fprintf(stderr, "Presolve failed: %s. Continuing without it.\n", spruce_status_string(status));
        pdhcg_presolve_info_free(info);
        return NULL;
    }

    info->presolve_time = monotonic_time_seconds() - start;
    if (verbose > 1)
    {
        printf("\nRunning presolver (%s)...\n", pdhcg_presolve_version());
        printf("  %-15s : %s\n", "status", pdhcg_get_presolve_status_str(info->presolve_status));
        printf("  %-15s : %.3g sec\n", "presolve time", info->presolve_time);
        if (info->presolve_status == PDHCG_PRESOLVE_STATUS_REDUCED)
            printf("  %-15s : %d rows, %d columns, %d nonzeros\n",
                   "reduced problem",
                   info->num_reduced_constraints,
                   info->num_reduced_variables,
                   info->num_reduced_nonzeros);
        if (info->shift)
            printf("  %-15s : by the point of the bounds nearest 0\n", "shift");
    }
    return info;
}

static void
set_presolve_fields(pdhcg_result_t *result, const pdhcg_presolve_info_t *info, const qp_problem_t *original_problem)
{
    result->num_variables = original_problem->num_variables;
    result->num_constraints = original_problem->num_constraints;
    result->num_nonzeros = original_problem->constraint_matrix_num_nonzeros;
    result->num_reduced_variables = info->num_reduced_variables;
    result->num_reduced_constraints = info->num_reduced_constraints;
    result->num_reduced_nonzeros = info->num_reduced_nonzeros;
    result->presolve_status = (int)info->presolve_status;
    result->presolve_time = info->presolve_time;
}

pdhcg_result_t *pdhcg_create_result_from_presolve(const pdhcg_presolve_info_t *info,
                                                  const qp_problem_t *original_problem)
{
    if (!info || !original_problem)
        return NULL;
    pdhcg_result_t *result = (pdhcg_result_t *)safe_calloc(1, sizeof(pdhcg_result_t));
    set_presolve_fields(result, info, original_problem);
    if (info->presolve_status == PDHCG_PRESOLVE_STATUS_REDUCED)
    {
        result->primal_objective_value = result->dual_objective_value = info->objective_constant;
        result->dual_solution = (double *)safe_calloc((size_t)info->num_reduced_constraints + 1, sizeof(double));
        result->termination_reason = pdhcg_postsolve(info, result, original_problem) ? TERMINATION_REASON_OPTIMAL
                                                                                     : TERMINATION_REASON_UNSPECIFIED;
        return result;
    }
    result->primal_solution = (double *)safe_calloc((size_t)result->num_variables + 1, sizeof(double));
    result->dual_solution = (double *)safe_calloc((size_t)result->num_constraints + 1, sizeof(double));
    result->reduced_cost = (double *)safe_calloc((size_t)result->num_variables + 1, sizeof(double));
    bool infeasible = info->presolve_status == PDHCG_PRESOLVE_STATUS_PRIMAL_INFEASIBLE;
    result->termination_reason = infeasible ? TERMINATION_REASON_PRIMAL_INFEASIBLE : TERMINATION_REASON_DUAL_INFEASIBLE;
    result->absolute_primal_residual = result->relative_primal_residual = INFINITY;
    result->absolute_dual_residual = result->relative_dual_residual = INFINITY;
    result->primal_objective_value = infeasible ? INFINITY : -INFINITY;
    result->dual_objective_value = -INFINITY;
    result->objective_gap = result->relative_objective_gap = INFINITY;
    return result;
}

/* Spruce's normals have the opposite sign: grad f + A'y + z = 0. */
pdhcg_postsolve_status_t pdhcg_postsolve_detailed(const pdhcg_presolve_info_t *info,
                                                  pdhcg_result_t *result,
                                                  const qp_problem_t *original_problem)
{
    if (!info || !info->presolver || !result || !original_problem)
        return PDHCG_POSTSOLVE_FAILED;
    int n = info->num_reduced_variables, m = info->num_reduced_constraints;
    if ((n > 0 && (!result->primal_solution || !result->reduced_cost)) || (m > 0 && !result->dual_solution))
        return PDHCG_POSTSOLVE_FAILED;

    size_t columns = (size_t)original_problem->num_variables, rows = (size_t)original_problem->num_constraints;
    int linear = m - info->num_reduced_affine_rows, num_linear;
    double *reduced = (double *)safe_calloc(2 * (size_t)n + m + 1, sizeof(double));
    double *reduced_z = reduced + n, *reduced_y = reduced_z + n;
    for (int j = 0; j < n; ++j)
    {
        reduced[j] = result->primal_solution[info->position[j]] + (info->shift ? info->shift[j] : 0.0);
        reduced_z[j] = -result->reduced_cost[info->position[j]];
    }
    for (int i = 0; i < m; ++i)
        reduced_y[i] = -result->dual_solution[i < linear ? i : linear + info->affine_position[i - linear]];

    double *x = (double *)safe_calloc(columns + 1, sizeof(double));
    double *z = (double *)safe_calloc(columns + 1, sizeof(double));
    double *y = (double *)safe_calloc(rows + 1, sizeof(double));
    double *spruce_y = (double *)safe_calloc((size_t)info->num_presolver_rows + rows + 1, sizeof(double));
    double *affine_z = spruce_y + info->num_presolver_rows;
    const SprucePresolver *presolver = (const SprucePresolver *)info->presolver;
    SprucePointView point = {.x = reduced, .y = reduced_y, .z = reduced_z, .affine_z = reduced_y + linear};
    SprucePoint recovered = {.x = x, .y = spruce_y, .z = z, .affine_z = affine_z};
    SpruceRequest request = {.kind = SPRUCE_PRIMAL_DUAL, .tolerance = info->postsolve_tolerance};
    pdhcg_postsolve_status_t outcome = PDHCG_POSTSOLVE_OK;
    if (spruce_recover(presolver, &request, &point, &recovered) != SPRUCE_OK)
    {
        /* A cone that presolve restricted to a face may have no multiplier of its own, only one of the face. */
        request.face_normals = 1;
        if (spruce_recover(presolver, &request, &point, &recovered) == SPRUCE_OK)
            fprintf(stderr,
                    "Warning: presolve reduced a cone to a face, and its multiplier holds for that face only.\n");
        else
        {
            request.kind = SPRUCE_PRIMAL;
            outcome = spruce_recover(presolver, &request, &point, &recovered) == SPRUCE_OK ? PDHCG_POSTSOLVE_PRIMAL_ONLY
                                                                                           : PDHCG_POSTSOLVE_FAILED;
        }
    }
    free(reduced);
    if (outcome == PDHCG_POSTSOLVE_FAILED)
    {
        free(x);
        free(y);
        free(z);
        free(spruce_y);
        return outcome;
    }
    if (outcome == PDHCG_POSTSOLVE_PRIMAL_ONLY)
        fprintf(stderr, "Warning: the presolver recovered a primal solution but no dual one.\n");

    int *order = spruce_rows(original_problem, &num_linear);
    for (int i = 0; i < original_problem->num_constraints; ++i)
        y[order[i]] = -(i < num_linear ? spruce_y[i] : affine_z[i - num_linear]);
    free(order);
    free(spruce_y);
    for (size_t j = 0; j < columns; ++j)
    {
        z[j] = -z[j];
        if (original_problem->cones.is_fixed && original_problem->cones.is_fixed[j])
            x[j] = original_problem->primal_start ? original_problem->primal_start[j] : 0.0;
    }
    free(result->primal_solution);
    free(result->dual_solution);
    free(result->reduced_cost);
    result->primal_solution = x;
    result->dual_solution = y;
    result->reduced_cost = z;
    set_presolve_fields(result, info, original_problem);
    return outcome;
}

void pdhcg_presolve_info_free(pdhcg_presolve_info_t *info)
{
    if (!info)
        return;
    qp_problem_free(info->reduced_problem);
    spruce_free((SprucePresolver *)info->presolver);
    free(info->position);
    free(info->affine_position);
    free(info->shift);
    free(info);
}

#define VERSION_TEXT(major, minor, patch) "Spruce " #major "." #minor "." #patch
#define EXPANDED_VERSION_TEXT(major, minor, patch) VERSION_TEXT(major, minor, patch)

const char *pdhcg_presolve_version(void)
{
    return EXPANDED_VERSION_TEXT(SPRUCE_VERSION_MAJOR, SPRUCE_VERSION_MINOR, SPRUCE_VERSION_PATCH);
}

int pdhcg_presolve_available(void)
{
    return 1;
}

#else

const char *pdhcg_get_presolve_status_str(int status)
{
    (void)status;
    return "NOT_AVAILABLE";
}

pdhcg_presolve_info_t *pdhcg_presolve(const qp_problem_t *original_problem, const pdhg_parameters_t *params)
{
    (void)original_problem;
    (void)params;
    fprintf(stderr, "Warning: PDHCG was built without Spruce; presolve is disabled.\n");
    return NULL;
}

pdhcg_result_t *pdhcg_create_result_from_presolve(const pdhcg_presolve_info_t *info,
                                                  const qp_problem_t *original_problem)
{
    (void)info;
    (void)original_problem;
    return NULL;
}

pdhcg_postsolve_status_t pdhcg_postsolve_detailed(const pdhcg_presolve_info_t *info,
                                                  pdhcg_result_t *result,
                                                  const qp_problem_t *original_problem)
{
    (void)info;
    (void)result;
    (void)original_problem;
    return PDHCG_POSTSOLVE_FAILED;
}

void pdhcg_presolve_info_free(pdhcg_presolve_info_t *info)
{
    (void)info;
}

const char *pdhcg_presolve_version(void)
{
    return "Spruce not available";
}

int pdhcg_presolve_available(void)
{
    return 0;
}

#endif

/* Public contract: nonzero only after a complete primal-dual recovery. */
int pdhcg_postsolve(const pdhcg_presolve_info_t *info, pdhcg_result_t *result, const qp_problem_t *original_problem)
{
    return pdhcg_postsolve_detailed(info, result, original_problem) == PDHCG_POSTSOLVE_OK;
}
