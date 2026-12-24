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

#include "qcqp_transform.h"
#include "cone_utils.h"
#include "pdhcg.h"
#include "permute.h"
#include "utils.h"
#include <limits.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define INV_SQRT2 0.70710678118654752440

/* The row sign * (a'x + sum_j q_j x_j^2) <= side with sign * q >= 0 becomes the affine cone
       scale * (sqrt(2 |q|) x, balance, (side - sign * a'x) / balance) in RSOC.
   The solver scales all rows of a cone alike, so the last two entries have to be of similar size here.
   For sum_j q_j x_j^2 <= 0 both are 0: with a positive one there would be no multiplier. */
typedef struct
{
    int row;
    int begin, end; /* the entries of q */
    int sign;       /* 0 if the row is not convex or q not diagonal */
    double balance;
    double scale;
    double heads[2]; /* the constant part of the last two entries */
} quadratic_row_t;

static quadratic_row_t get_quadratic_row(const qp_problem_t *problem, int constraint)
{
    quadratic_row_t quadratic = {.row = problem->quadratic_constraint_row_indices[constraint],
                                 .begin = problem->quadratic_constraint_offsets[constraint],
                                 .end = problem->quadratic_constraint_offsets[constraint + 1]};
    const double lower = problem->constraint_lower_bound[quadratic.row];
    const double upper = problem->constraint_upper_bound[quadratic.row];
    const bool has_lower = isfinite(lower), has_upper = isfinite(upper);
    const int sign = has_upper ? 1 : -1;
    bool valid = has_lower != has_upper;
    double largest_a = 0.0, largest_q = 0.0;
    for (int k = quadratic.begin; k < quadratic.end; ++k)
    {
        const int column = problem->quadratic_constraint_cols[k];
        const double value = sign * problem->quadratic_constraint_values[k];
        valid = valid && column == problem->quadratic_constraint_rows[k] && column >= 0 &&
            column < problem->num_variables && value >= 0.0;
        largest_q = fmax(largest_q, value);
    }
    const CsrComponent *A = problem->constraint_matrix;
    for (int k = A->row_ptr[quadratic.row]; k < A->row_ptr[quadratic.row + 1]; ++k)
        largest_a = fmax(largest_a, fabs(A->val[k]));

    quadratic.sign = valid ? sign : 0;
    const double side = sign > 0 ? upper : -lower;
    const double size = fmax(fabs(side), largest_a);
    quadratic.balance = size > 0.0 ? sqrt(size) : 1.0;
    const double largest = fmax(sqrt(2.0 * largest_q), largest_a / quadratic.balance);
    quadratic.scale = largest > 0.0 ? 1.0 / largest : 1.0;
    quadratic.heads[0] = size > 0.0 ? quadratic.scale * quadratic.balance : 0.0;
    quadratic.heads[1] = quadratic.scale * side / quadratic.balance;
    return quadratic;
}

/* The last two entries of a rotated cone, or their rotation in a standard one. */
static void set_heads(double *heads, double s, double t, bool standard)
{
    heads[0] = standard ? INV_SQRT2 * (t - s) : s;
    heads[1] = standard ? INV_SQRT2 * (t + s) : t;
}

static void append_row(CsrComponent *matrix, int row, const CsrComponent *source, int source_row, double factor)
{
    int nz = matrix->row_ptr[row];
    for (int k = source->row_ptr[source_row]; k < source->row_ptr[source_row + 1]; ++k, ++nz)
    {
        matrix->col_ind[nz] = source->col_ind[k];
        matrix->val[nz] = factor * source->val[k];
    }
    matrix->row_ptr[row + 1] = nz;
}

qp_problem_t *qcqp_to_socp_qp(const qp_problem_t *orig, cone_type_t default_type)
{
    if (!orig)
        return NULL;
    const int num_quadratic = orig->num_quadratic_constraints;
    if (num_quadratic == 0)
    {
        fprintf(stderr, "[qcqp_to_socp_qp] no quadratic constraints; nothing to do.\n");
        return NULL;
    }

    const CsrComponent *A = orig->constraint_matrix;
    const bool standard = default_type == CONE_STANDARD_SOC;
    long long num_rows = orig->num_constraints, num_nonzeros = orig->constraint_matrix_num_nonzeros;
    int *new_row = (int *)safe_calloc((size_t)orig->num_constraints, sizeof(int));
    for (int i = 0; i < num_quadratic; ++i)
    {
        const quadratic_row_t quadratic = get_quadratic_row(orig, i);
        if (quadratic.sign == 0)
        {
            fprintf(stderr,
                    "[qcqp_to_socp_qp] quadratic row %d must be <= with a nonnegative diagonal matrix or >= with a "
                    "nonpositive one.\n",
                    quadratic.row);
            free(new_row);
            return NULL;
        }
        const int v_dim = quadratic.end - quadratic.begin;
        num_rows += v_dim + 1;
        num_nonzeros += v_dim + (standard ? A->row_ptr[quadratic.row + 1] - A->row_ptr[quadratic.row] : 0);
        new_row[quadratic.row] = -1;
    }
    if (num_rows > INT_MAX || num_nonzeros > INT_MAX)
    {
        fprintf(stderr, "[qcqp_to_socp_qp] extended problem size overflows int32.\n");
        free(new_row);
        return NULL;
    }

    qp_problem_t linear = *orig;
    linear.num_quadratic_constraints = 0;
    qp_problem_t *out = deepcopy_problem(&linear);
    remove_rows(out, new_row);
    free(new_row);
    const size_t row_bytes = (size_t)num_rows * sizeof(double);
    double *lower = out->constraint_lower_bound = (double *)safe_realloc(out->constraint_lower_bound, row_bytes);
    double *upper = out->constraint_upper_bound = (double *)safe_realloc(out->constraint_upper_bound, row_bytes);
    double *offset = out->affine_cone_offset = (double *)safe_realloc(out->affine_cone_offset, row_bytes);
    if (out->dual_start)
        out->dual_start = (double *)safe_realloc(out->dual_start, row_bytes);
    double *dual = out->dual_start;
    CsrComponent *matrix = out->constraint_matrix;
    matrix->row_ptr = (int *)safe_realloc(matrix->row_ptr, ((size_t)num_rows + 1) * sizeof(int));
    matrix->col_ind = (int *)safe_realloc(matrix->col_ind, (size_t)num_nonzeros * sizeof(int));
    matrix->val = (double *)safe_realloc(matrix->val, (size_t)num_nonzeros * sizeof(double));

    int row = out->num_constraints;
    for (int i = row; i < num_rows; ++i)
    {
        lower[i] = -INFINITY;
        upper[i] = INFINITY;
        offset[i] = 0.0;
    }

    cone_blocks_t *cones = &out->affine_cones;
    const int first = cone_blocks_grow(cones, num_quadratic);

    for (int i = 0; i < num_quadratic; ++i)
    {
        const quadratic_row_t quadratic = get_quadratic_row(orig, i);
        const double scale = quadratic.scale, balance = quadratic.balance;
        const double multiplier = dual ? fmax(0.0, -quadratic.sign * orig->dual_start[quadratic.row]) : 0.0;
        cones->start_idx[first + i] = row;
        cones->v_dim[first + i] = quadratic.end - quadratic.begin;
        cones->type[first + i] = default_type;

        double squares = 0.0;
        for (int k = quadratic.begin; k < quadratic.end; ++k, ++row)
        {
            const int column = orig->quadratic_constraint_cols[k], nz = matrix->row_ptr[row];
            const double root = sqrt(2.0 * fabs(orig->quadratic_constraint_values[k]));
            const double value = orig->primal_start ? root * orig->primal_start[column] : 0.0;
            matrix->col_ind[nz] = column;
            matrix->val[nz] = scale * root;
            matrix->row_ptr[row + 1] = nz + 1;
            if (dual)
                dual[row] = -multiplier * value / scale;
            squares += 0.5 * value * value;
        }
        const double factor = -quadratic.sign * scale / balance;
        if (standard)
            append_row(matrix, row, A, quadratic.row, INV_SQRT2 * factor);
        else
            matrix->row_ptr[row + 1] = matrix->row_ptr[row];
        append_row(matrix, row + 1, A, quadratic.row, standard ? INV_SQRT2 * factor : factor);
        set_heads(offset + row, quadratic.heads[0], quadratic.heads[1], standard);
        if (dual)
            set_heads(dual + row, multiplier * squares / (scale * balance), multiplier * balance / scale, standard);
        row += 2;
    }
    out->num_constraints = row;
    out->constraint_matrix_num_nonzeros = matrix->row_ptr[row];
    return out;
}

void restore_qcqp_result(pdhcg_result_t *result, const qp_problem_t *original, const qp_problem_t *transformed)
{
    if (!result || !result->primal_solution || !transformed)
        return;
    const double *solution = result->dual_solution;
    const cone_blocks_t *cones = &transformed->affine_cones;
    double *dual = (double *)safe_malloc((size_t)original->num_constraints * sizeof(double));
    bool *is_quadratic = (bool *)safe_calloc((size_t)original->num_constraints, sizeof(bool));
    for (int i = 0; i < original->num_quadratic_constraints; ++i)
    {
        const quadratic_row_t quadratic = get_quadratic_row(original, i);
        const int cone = original->affine_cones.num_cones + i;
        const double *heads = solution + cones->start_idx[cone] + cones->v_dim[cone];
        const double t = cones->type[cone] == CONE_STANDARD_SOC ? INV_SQRT2 * (heads[0] + heads[1]) : heads[1];
        dual[quadratic.row] = -quadratic.sign * t * quadratic.scale / quadratic.balance;
        is_quadratic[quadratic.row] = true;
    }
    for (int row = 0, next = 0; row < original->num_constraints; ++row)
        if (!is_quadratic[row])
            dual[row] = solution[next++];
    free(is_quadratic);
    free(result->dual_solution);
    result->dual_solution = dual;
    result->num_constraints = original->num_constraints;
    result->num_nonzeros = original->constraint_matrix_num_nonzeros;
}
