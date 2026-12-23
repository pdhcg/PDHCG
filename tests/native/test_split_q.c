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

#include "pdhcg.h"

#include <math.h>
#include <stdio.h>

static pdhcg_result_t *solve_with_mode(qp_problem_t *problem, non_diagonal_quadratic_mode_t mode)
{
    pdhg_parameters_t parameters;
    set_default_parameters(&parameters);
    parameters.verbose = 0;
    parameters.non_diagonal_quadratic_mode = mode;
    parameters.exact_dual_block = false;
    parameters.termination_criteria.iteration_limit = 1000000;
    parameters.termination_criteria.eps_optimal_relative = 1e-8;
    parameters.termination_criteria.eps_feasible_relative = 1e-8;
    parameters.termination_criteria.time_sec_limit = 10.0;
    return solve_qp_problem(problem, &parameters);
}

/* min 1/2 x'Qx + c'x, Q tridiagonal positive definite, sum(x) = 1, 0 <= x <= 1. */
static int sparse_q_matches_inner(void)
{
    static const int q_row[] = {0, 2, 5, 7};
    static const int q_col[] = {0, 1, 0, 1, 2, 1, 2};
    static const double q_val[] = {2.0, 1.0, 1.0, 2.0, 1.0, 1.0, 2.0};
    static const int a_row[] = {0, 3};
    static const int a_col[] = {0, 1, 2};
    static const double a_val[] = {1.0, 1.0, 1.0};

    matrix_desc_t Q = {.m = 3, .n = 3, .fmt = matrix_csr};
    Q.data.csr.nnz = 7;
    Q.data.csr.row_ptr = q_row;
    Q.data.csr.col_ind = q_col;
    Q.data.csr.vals = q_val;
    matrix_desc_t A = {.m = 1, .n = 3, .fmt = matrix_csr};
    A.data.csr.nnz = 3;
    A.data.csr.row_ptr = a_row;
    A.data.csr.col_ind = a_col;
    A.data.csr.vals = a_val;

    double c[] = {-1.0, -2.0, -3.0};
    double con_lb[] = {1.0};
    double con_ub[] = {1.0};
    double var_lb[] = {0.0, 0.0, 0.0};
    double var_ub[] = {1.0, 1.0, 1.0};

    int pass = 1;
    double reference[3] = {0.0, 0.0, 0.0};
    double reference_objective = 0.0;
    const non_diagonal_quadratic_mode_t modes[] = {NON_DIAGONAL_QUADRATIC_INNER, NON_DIAGONAL_QUADRATIC_SPLIT};
    for (int k = 0; k < 2 && pass; ++k)
    {
        qp_problem_t *problem = create_qp_problem(
            c, &Q, NULL, NULL, &A, con_lb, con_ub, var_lb, var_ub, NULL, 0, NULL, NULL, NULL, 0, NULL);
        if (!problem)
            return 0;
        pdhcg_result_t *result = solve_with_mode(problem, modes[k]);
        pass = result && result->termination_reason == TERMINATION_REASON_OPTIMAL;
        if (pass && k == 0)
        {
            for (int i = 0; i < 3; ++i)
                reference[i] = result->primal_solution[i];
            reference_objective = result->primal_objective_value;
        }
        else if (pass)
        {
            for (int i = 0; i < 3; ++i)
                pass = pass && fabs(result->primal_solution[i] - reference[i]) < 1e-5;
            pass = pass && fabs(result->primal_objective_value - reference_objective) <
                               1e-6 * (1.0 + fabs(reference_objective));
        }
        if (!pass)
            fprintf(stderr, "split test: sparse case failed in mode %d\n", (int)modes[k]);
        pdhcg_result_free(result);
        qp_problem_free(problem);
    }
    return pass;
}

/* Low-rank objective 1/2 |x1 + x2|^2 - 2(x1 + x2): only the lifted block carries Q. */
static int lowrank_q_solves(void)
{
    static const int a_row[] = {0, 0};
    static const int r_row[] = {0, 2};
    static const int r_col[] = {0, 1};
    static const double r_val[] = {1.0, 1.0};

    matrix_desc_t A = {.m = 1, .n = 2, .fmt = matrix_csr};
    A.data.csr.row_ptr = a_row;
    matrix_desc_t R = {.m = 1, .n = 2, .fmt = matrix_csr};
    R.data.csr.nnz = 2;
    R.data.csr.row_ptr = r_row;
    R.data.csr.col_ind = r_col;
    R.data.csr.vals = r_val;

    double c[] = {-2.0, -2.0};
    double con_lb[] = {-INFINITY};
    double con_ub[] = {INFINITY};
    double var_lb[] = {-1e30, -1e30};
    double var_ub[] = {1e30, 1e30};
    qp_problem_t *problem =
        create_qp_problem(c, NULL, &R, NULL, &A, con_lb, con_ub, var_lb, var_ub, NULL, 0, NULL, NULL, NULL, 0, NULL);
    if (!problem)
        return 0;
    pdhcg_result_t *result = solve_with_mode(problem, NON_DIAGONAL_QUADRATIC_SPLIT);
    int pass = result && result->termination_reason == TERMINATION_REASON_OPTIMAL &&
        fabs(result->primal_solution[0] + result->primal_solution[1] - 2.0) < 1e-4;
    if (!pass)
        fprintf(stderr, "split test: low-rank case failed\n");
    pdhcg_result_free(result);
    qp_problem_free(problem);
    return pass;
}

static double clip(double v, double lo, double hi)
{
    return fmin(fmax(v, lo), hi);
}

/* Indefinite Q = [-1 0.5; 0.5 2] on the box [-1, 1]^2 with the row -2 <= x1 + x2 <= 1.2. There are two local
   minima, so the check is the natural residual of the returned pair. */
static int nonconvex_q_reaches_kkt(void)
{
    static const int q_row[] = {0, 2, 4};
    static const int q_col[] = {0, 1, 0, 1};
    static const double q_val[] = {-1.0, 0.5, 0.5, 2.0};
    static const int a_row[] = {0, 2};
    static const int a_col[] = {0, 1};
    static const double a_val[] = {1.0, 1.0};

    matrix_desc_t Q = {.m = 2, .n = 2, .fmt = matrix_csr};
    Q.data.csr.nnz = 4;
    Q.data.csr.row_ptr = q_row;
    Q.data.csr.col_ind = q_col;
    Q.data.csr.vals = q_val;
    matrix_desc_t A = {.m = 1, .n = 2, .fmt = matrix_csr};
    A.data.csr.nnz = 2;
    A.data.csr.row_ptr = a_row;
    A.data.csr.col_ind = a_col;
    A.data.csr.vals = a_val;

    double c[] = {0.1, -0.5};
    double con_lb[] = {-2.0};
    double con_ub[] = {1.2};
    double var_lb[] = {-1.0, -1.0};
    double var_ub[] = {1.0, 1.0};
    qp_problem_t *problem =
        create_qp_problem(c, &Q, NULL, NULL, &A, con_lb, con_ub, var_lb, var_ub, NULL, 0, NULL, NULL, NULL, 0, NULL);
    if (!problem)
        return 0;
    pdhcg_result_t *result = solve_with_mode(problem, NON_DIAGONAL_QUADRATIC_SPLIT);
    int pass = result && result->termination_reason == TERMINATION_REASON_OPTIMAL;
    if (pass)
    {
        const double *x = result->primal_solution;
        double y = result->dual_solution[0];
        double gradient[2] = {-x[0] + 0.5 * x[1] + c[0] - y, 0.5 * x[0] + 2.0 * x[1] + c[1] - y};
        double row = x[0] + x[1];
        double residual = fabs(row - clip(row - y, con_lb[0], con_ub[0]));
        for (int i = 0; i < 2; ++i)
            residual = fmax(residual, fabs(x[i] - clip(x[i] - gradient[i], var_lb[i], var_ub[i])));
        pass = residual < 1e-5;
        if (!pass)
            fprintf(stderr, "split test: nonconvex natural residual %.3e at (%.6f, %.6f), y %.6f\n", residual, x[0],
                    x[1], y);
    }
    else
        fprintf(stderr, "split test: nonconvex case did not converge\n");
    pdhcg_result_free(result);
    qp_problem_free(problem);
    return pass;
}

/* Projection onto |(v1, v2)| <= v3, PDHCG's slot order for a standard SOC block. */
static void project_soc(const double *v, double *out)
{
    double norm = sqrt(v[0] * v[0] + v[1] * v[1]);
    if (norm <= v[2])
    {
        for (int i = 0; i < 3; ++i)
            out[i] = v[i];
        return;
    }
    if (norm <= -v[2])
    {
        out[0] = out[1] = out[2] = 0.0;
        return;
    }
    double scale = 0.5 * (v[2] + norm);
    out[0] = scale * v[0] / norm;
    out[1] = scale * v[1] / norm;
    out[2] = scale;
}

/* Indefinite Q on the second-order cone x3 >= |(x1, x2)| with the row x3 <= 1, checked the same way. */
static int nonconvex_q_with_soc_reaches_kkt(void)
{
    static const int q_row[] = {0, 2, 5, 7};
    static const int q_col[] = {0, 1, 0, 1, 2, 1, 2};
    static const double q_val[] = {2.0, 0.3, 0.3, 1.5, 0.2, 0.2, -1.0};
    static const int a_row[] = {0, 1};
    static const int a_col[] = {2};
    static const double a_val[] = {1.0};

    matrix_desc_t Q = {.m = 3, .n = 3, .fmt = matrix_csr};
    Q.data.csr.nnz = 7;
    Q.data.csr.row_ptr = q_row;
    Q.data.csr.col_ind = q_col;
    Q.data.csr.vals = q_val;
    matrix_desc_t A = {.m = 1, .n = 3, .fmt = matrix_csr};
    A.data.csr.nnz = 1;
    A.data.csr.row_ptr = a_row;
    A.data.csr.col_ind = a_col;
    A.data.csr.vals = a_val;
    cone_spec_t cone = {.type = CONE_STANDARD_SOC, .start_idx = 0, .v_dim = 1};

    double c[] = {-0.4, 0.3, 0.1};
    double con_lb[] = {-INFINITY};
    double con_ub[] = {1.0};
    qp_problem_t *problem =
        create_qp_problem(c, &Q, NULL, NULL, &A, con_lb, con_ub, NULL, NULL, NULL, 1, &cone, NULL, NULL, 0, NULL);
    if (!problem)
        return 0;
    pdhcg_result_t *result = solve_with_mode(problem, NON_DIAGONAL_QUADRATIC_SPLIT);
    int pass = result && result->termination_reason == TERMINATION_REASON_OPTIMAL && result->total_inner_count == 0;
    if (pass)
    {
        const double *x = result->primal_solution;
        double y = result->dual_solution[0];
        double step[3], projected[3];
        for (int i = 0; i < 3; ++i)
        {
            double gradient = c[i] - (i == 2 ? y : 0.0);
            for (int k = q_row[i]; k < q_row[i + 1]; ++k)
                gradient += q_val[k] * x[q_col[k]];
            step[i] = x[i] - gradient;
        }
        project_soc(step, projected);
        double residual = fabs(x[2] - clip(x[2] - y, con_lb[0], con_ub[0]));
        for (int i = 0; i < 3; ++i)
            residual = fmax(residual, fabs(x[i] - projected[i]));
        pass = residual < 1e-5;
        if (!pass)
            fprintf(stderr, "split test: nonconvex SOC natural residual %.3e at (%.6f, %.6f, %.6f), y %.6f\n",
                    residual, x[0], x[1], x[2], y);
    }
    else
        fprintf(stderr, "split test: nonconvex SOC case did not converge\n");
    pdhcg_result_free(result);
    qp_problem_free(problem);
    return pass;
}

/* Q = 20 z z' + 10 v v' + diag(0.1, ..., 0.6). c comes from the KKT point: Qx* + c - A'y* - lam = 0. */
static int dominant_directions_reach_kkt(void)
{
    enum
    {
        N = 6
    };
    static const double z[N] = {1.0, -0.5, 0.25, 0.8, -1.0, 0.3};
    static const double v[N] = {0.2, 0.9, -0.7, 0.1, 0.4, -0.6};
    int q_row[N + 1];
    int q_col[N * N];
    double q_val[N * N];
    for (int i = 0; i < N; ++i)
    {
        q_row[i] = i * N;
        for (int j = 0; j < N; ++j)
        {
            q_col[i * N + j] = j;
            q_val[i * N + j] = 20.0 * z[i] * z[j] + 10.0 * v[i] * v[j] + (i == j ? 0.1 * (i + 1) : 0.0);
        }
    }
    q_row[N] = N * N;
    static const int a_row[] = {0, 6, 9};
    static const int a_col[] = {0, 1, 2, 3, 4, 5, 0, 2, 4};
    static const double a_val[] = {1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, -1.0, 2.0};

    matrix_desc_t Q = {.m = N, .n = N, .fmt = matrix_csr};
    Q.data.csr.nnz = N * N;
    Q.data.csr.row_ptr = q_row;
    Q.data.csr.col_ind = q_col;
    Q.data.csr.vals = q_val;
    matrix_desc_t A = {.m = 2, .n = N, .fmt = matrix_csr};
    A.data.csr.nnz = 9;
    A.data.csr.row_ptr = a_row;
    A.data.csr.col_ind = a_col;
    A.data.csr.vals = a_val;

    static const double x_star[N] = {0.3, 0.0, 1.0, 0.2, 0.6, -0.4};
    static const double y_star[2] = {0.8, -0.3};
    static const double bound_multiplier[N] = {0.0, 0.5, -0.7, 0.4, 0.0, 0.0};
    double c[N];
    for (int i = 0; i < N; ++i)
    {
        c[i] = bound_multiplier[i];
        for (int j = 0; j < N; ++j)
            c[i] -= q_val[i * N + j] * x_star[j];
    }
    for (int r = 0; r < 2; ++r)
        for (int p = a_row[r]; p < a_row[r + 1]; ++p)
            c[a_col[p]] += a_val[p] * y_star[r];
    double row0 = 0.0;
    double row1 = 0.0;
    for (int p = a_row[0]; p < a_row[1]; ++p)
        row0 += a_val[p] * x_star[a_col[p]];
    for (int p = a_row[1]; p < a_row[2]; ++p)
        row1 += a_val[p] * x_star[a_col[p]];
    double con_lb[] = {row0, -INFINITY};
    double con_ub[] = {row0, row1};
    double var_lb[N] = {-INFINITY, 0.0, -1.0, 0.2, 0.0, -INFINITY};
    double var_ub[N] = {INFINITY, 1.0, 1.0, 0.2, INFINITY, 0.5};

    qp_problem_t *problem = create_qp_problem(
        c, &Q, NULL, NULL, &A, con_lb, con_ub, var_lb, var_ub, NULL, 0, NULL, NULL, NULL, 0, NULL);
    if (!problem)
        return 0;
    pdhcg_result_t *result = solve_with_mode(problem, NON_DIAGONAL_QUADRATIC_SPLIT);
    int pass = result && result->termination_reason == TERMINATION_REASON_OPTIMAL && result->total_inner_count == 0;
    for (int i = 0; i < N && pass; ++i)
        pass = fabs(result->primal_solution[i] - x_star[i]) < 1e-5;
    for (int r = 0; r < 2 && pass; ++r)
        pass = fabs(result->dual_solution[r] - y_star[r]) < 1e-5;
    if (!pass)
        fprintf(stderr, "split test: Q with two dominant directions failed\n");
    pdhcg_result_free(result);
    qp_problem_free(problem);
    return pass;
}

/* An SOC and an exponential block must get the same solution with and without an unrelated PSD block. The PSD part
   has the optimum X* = e1 e1', from c = S* - Q X* with S* = [0 0 0; 0 1 0.2; 0 0.2 1]. */
static int diagonal_q_with_mixed_cones_matches_direct(void)
{
    enum
    {
        OTHER = 7,
        N = 13
    };
    static const double q[N] = {1.0, 30.0, 0.2, 5.0, 0.1, 8.0, 2.0, 1.0, 20.0, 0.5, 6.0, 3.0, 0.1};
    static const double root2 = 1.4142135623730951;
    const double c[N] = {-2.0, 9.0, -0.5, 1.0, -1.0, 2.0, 1.0, -1.0, 0.0, 0.0, 1.0, 0.2 * root2, 1.0};
    static const double psd_solution[N - OTHER] = {1.0, 0.0, 0.0, 0.0, 0.0, 0.0};
    int q_row[N + 1], q_col[N];
    for (int i = 0; i <= N; ++i)
        q_row[i] = i;
    for (int i = 0; i < N; ++i)
        q_col[i] = i;
    /* x0 + x1 + x3 = 2 (SOC block), x4 + x5 + x6 = 3 (exponential block) */
    static const int a_row[] = {0, 3, 6}, a_col[] = {0, 1, 3, 4, 5, 6};
    static const double a_val[] = {1.0, 1.0, 1.0, 1.0, 1.0, 1.0}, rhs[] = {2.0, 3.0};
    const cone_spec_t cones[] = {{.type = CONE_STANDARD_SOC, .start_idx = 0, .v_dim = 2},
                                 {.type = CONE_EXPONENTIAL, .start_idx = 4, .v_dim = 1},
                                 {.type = CONE_PSD, .start_idx = OTHER, .v_dim = 3}};
    pdhcg_result_t *results[2] = {NULL, NULL};
    int pass = 1;
    for (int with_psd = 0; with_psd < 2; ++with_psd)
    {
        int n = with_psd ? N : OTHER;
        matrix_desc_t Q = {.m = n, .n = n, .fmt = matrix_csr};
        Q.data.csr.nnz = n;
        Q.data.csr.row_ptr = q_row;
        Q.data.csr.col_ind = q_col;
        Q.data.csr.vals = q;
        matrix_desc_t A = {.m = 2, .n = n, .fmt = matrix_csr};
        A.data.csr.nnz = 6;
        A.data.csr.row_ptr = a_row;
        A.data.csr.col_ind = a_col;
        A.data.csr.vals = a_val;
        qp_problem_t *problem = create_qp_problem(
            c, &Q, NULL, NULL, &A, rhs, rhs, NULL, NULL, NULL, with_psd ? 3 : 2, cones, NULL, NULL, 0, NULL);
        results[with_psd] = problem ? solve_with_mode(problem, NON_DIAGONAL_QUADRATIC_SPLIT) : NULL;
        qp_problem_free(problem);
        pass = pass && results[with_psd] && results[with_psd]->termination_reason == TERMINATION_REASON_OPTIMAL;
    }
    for (int i = 0; i < N && pass; ++i)
    {
        double expected = i < OTHER ? results[0]->primal_solution[i] : psd_solution[i - OTHER];
        pass = fabs(results[1]->primal_solution[i] - expected) < 1e-5;
        if (!pass)
            fprintf(stderr, "split test: mixed cones x[%d] = %.9g, expected %.9g\n",
                    i, results[1]->primal_solution[i], expected);
    }
    if (!pass)
        fprintf(stderr, "split test: diagonal Q with mixed cones failed\n");
    pdhcg_result_free(results[0]);
    pdhcg_result_free(results[1]);
    return pass;
}

/* HS268: x* = (1, 2, -1, 3, -4) and all but one row stay strictly inactive, so the primal residual can be exactly zero
   while the primal weight still has to adapt. */
static int inactive_rows_keep_adapting(void)
{
    static const double q[] = {20394.0, -24908.0, -2026.0, 3896.0,  658.0,   -24908.0, 41818.0, -3466.0, -9828.0,
                               -372.0,  -2026.0,  -3466.0, 3510.0,  2178.0,  -348.0,   3896.0,  -9828.0, 2178.0,
                               3030.0,  -44.0,    658.0,   -372.0,  -348.0,  -44.0,    54.0};
    static const double a[] = {-1.0, -1.0, -1.0, -1.0, -1.0, 10.0, 10.0, -3.0, 5.0,  4.0,  -8.0, 1.0, -2.0,
                               -5.0, 3.0,  8.0,  -1.0, 2.0,  5.0,  -3.0, -4.0, -2.0, 3.0,  -5.0, 1.0};
    static const double c[] = {18340.0, -34198.0, 4542.0, 8672.0, 86.0};
    static const double row_lower[] = {-5.0, 20.0, -40.0, 11.0, -30.0};
    static const double solution[] = {1.0, 2.0, -1.0, 3.0, -4.0};
    matrix_desc_t Q = {.m = 5, .n = 5, .fmt = matrix_dense};
    matrix_desc_t A = {.m = 5, .n = 5, .fmt = matrix_dense};
    Q.data.dense.A = q;
    A.data.dense.A = a;
    qp_problem_t *problem = create_qp_problem(
        c, &Q, NULL, NULL, &A, row_lower, NULL, NULL, NULL, NULL, 0, NULL, NULL, NULL, 0, NULL);
    if (!problem)
        return 0;
    pdhcg_result_t *result = solve_with_mode(problem, NON_DIAGONAL_QUADRATIC_SPLIT);
    int pass = result && result->termination_reason == TERMINATION_REASON_OPTIMAL;
    for (int i = 0; i < 5 && pass; ++i)
        pass = fabs(result->primal_solution[i] - solution[i]) < 1e-2;
    if (!pass)
        fprintf(stderr, "split test: inactive rows failed after %d iterations\n", result ? result->total_count : -1);
    pdhcg_result_free(result);
    qp_problem_free(problem);
    return pass;
}

int main(void)
{
    int pass = sparse_q_matches_inner() && lowrank_q_solves() && nonconvex_q_reaches_kkt() &&
        nonconvex_q_with_soc_reaches_kkt() && dominant_directions_reach_kkt() &&
        diagonal_q_with_mixed_cones_matches_direct() && inactive_rows_keep_adapting();
    printf("%s\n", pass ? "PASS" : "FAIL");
    return pass ? 0 : 1;
}
