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

#include "mps_parser.h"
#include "pdhcg.h"

#include <math.h>
#include <stdio.h>
#include <string.h>
#include <zlib.h>

#define CHECK(condition)                                                                                               \
    do                                                                                                                 \
    {                                                                                                                  \
        if (!(condition))                                                                                              \
        {                                                                                                              \
            fprintf(stderr, "CHECK failed at %s:%d: %s\n", __FILE__, __LINE__, #condition);                            \
            return 1;                                                                                                  \
        }                                                                                                              \
    } while (0)

static int write_model(const char *path, const char *model)
{
    FILE *file = fopen(path, "w");
    if (!file)
        return 0;
    int write_ok = fputs(model, file) >= 0;
    return fclose(file) == 0 && write_ok;
}

static int check_close(double actual, double expected)
{
    return fabs(actual - expected) <= 1e-12;
}

static int test_missing_file(void)
{
    qp_problem_t *problem = read_mps_file("test_mps_parser_file_that_does_not_exist.mps");
    CHECK(problem == NULL);
    return 0;
}

static int test_set_name_less_sections(void)
{
    static const char model[] = "NAME          NAMELESS\n"
                                "OBJSENS MAX\n"
                                "ROWS\n"
                                " N  COST\n"
                                " L  R1\n"
                                " G  R2\n"
                                " E  R3\n"
                                "COLUMNS\n"
                                "    X1  COST  1.5  R1  1\n"
                                "        R2    2    R3  3\n"
                                "    X2  R1    4    R2  5\n"
                                "RHS\n"
                                "    R1  5  R2  2\n"
                                "    R3  8  COST  -1.5\n"
                                "RANGES\n"
                                "    R3  6\n"
                                "BOUNDS\n"
                                " UP X1 4\n"
                                " LO X2 0.5\n"
                                " MI X1\n"
                                "ENDATA\n";
    const char *path = "test_mps_parser_nameless_tmp.mps";
    CHECK(write_model(path, model));
    qp_problem_t *problem = read_mps_file(path);
    remove(path);
    CHECK(problem != NULL);

    CHECK(problem->num_variables == 2);
    CHECK(problem->num_constraints == 3);
    CHECK(check_close(problem->objective_vector[0], -1.5));
    CHECK(check_close(problem->objective_vector[1], 0.0));
    CHECK(check_close(problem->objective_constant, -1.5));
    CHECK(isinf(problem->variable_lower_bound[0]) && problem->variable_lower_bound[0] < 0.0);
    CHECK(check_close(problem->variable_upper_bound[0], 4.0));
    CHECK(check_close(problem->variable_lower_bound[1], 0.5));
    CHECK(isinf(problem->variable_upper_bound[1]) && problem->variable_upper_bound[1] > 0.0);

    CHECK(isinf(problem->constraint_lower_bound[0]) && problem->constraint_lower_bound[0] < 0.0);
    CHECK(check_close(problem->constraint_upper_bound[0], 5.0));
    CHECK(check_close(problem->constraint_lower_bound[1], 2.0));
    CHECK(isinf(problem->constraint_upper_bound[1]) && problem->constraint_upper_bound[1] > 0.0);
    CHECK(check_close(problem->constraint_lower_bound[2], 8.0));
    CHECK(check_close(problem->constraint_upper_bound[2], 14.0));

    CHECK(problem->constraint_matrix_num_nonzeros == 5);
    CHECK(problem->constraint_matrix->row_ptr[0] == 0);
    CHECK(problem->constraint_matrix->row_ptr[1] == 2);
    CHECK(problem->constraint_matrix->row_ptr[2] == 4);
    CHECK(problem->constraint_matrix->row_ptr[3] == 5);
    CHECK(problem->constraint_matrix->col_ind[0] == 0 && check_close(problem->constraint_matrix->val[0], 1.0));
    CHECK(problem->constraint_matrix->col_ind[1] == 1 && check_close(problem->constraint_matrix->val[1], 4.0));
    CHECK(problem->constraint_matrix->col_ind[2] == 0 && check_close(problem->constraint_matrix->val[2], 2.0));
    CHECK(problem->constraint_matrix->col_ind[3] == 1 && check_close(problem->constraint_matrix->val[3], 5.0));
    CHECK(problem->constraint_matrix->col_ind[4] == 0 && check_close(problem->constraint_matrix->val[4], 3.0));

    qp_problem_free(problem);
    return 0;
}

static int test_integer_bound_defaults(void)
{
    static const char model[] = "NAME          INTBOUNDS\n"
                                "ROWS\n"
                                " N  OBJ\n"
                                " L  R1\n"
                                "COLUMNS\n"
                                "    C0       R1  1\n"
                                "    MARK0000 'MARKER' 'INTORG'\n"
                                "    I1       R1  1\n"
                                "    I2       R1  1\n"
                                "    I3       R1  1\n"
                                "    I4       R1  1\n"
                                "    I5       R1  1\n"
                                "    MARK0001 'MARKER' 'INTEND'\n"
                                "    C6       R1  1\n"
                                "    C7       R1  1\n"
                                "    C8       R1  1\n"
                                "BOUNDS\n"
                                " UI BND I2 5\n"
                                " LI BND I3 2\n"
                                " MI BND I4\n"
                                " UP BND I5 -3\n"
                                " UP BND C6 -3\n"
                                " LO BND C7 -10\n"
                                " UP BND C7 -3\n"
                                " UP BND C8 1e20\n"
                                "ENDATA\n";
    const char *path = "test_mps_parser_integer_tmp.mps";
    CHECK(write_model(path, model));
    qp_problem_t *problem = read_mps_file(path);
    remove(path);
    CHECK(problem != NULL);
    CHECK(problem->num_variables == 9);

    CHECK(check_close(problem->variable_lower_bound[0], 0.0) && isinf(problem->variable_upper_bound[0]));
    CHECK(check_close(problem->variable_lower_bound[1], 0.0) && check_close(problem->variable_upper_bound[1], 1.0));
    CHECK(check_close(problem->variable_lower_bound[2], 0.0) && check_close(problem->variable_upper_bound[2], 5.0));
    CHECK(check_close(problem->variable_lower_bound[3], 2.0) && isinf(problem->variable_upper_bound[3]));
    CHECK(isinf(problem->variable_lower_bound[4]) && problem->variable_lower_bound[4] < 0.0);
    CHECK(isinf(problem->variable_upper_bound[4]) && problem->variable_upper_bound[4] > 0.0);
    CHECK(isinf(problem->variable_lower_bound[5]) && check_close(problem->variable_upper_bound[5], -3.0));
    CHECK(isinf(problem->variable_lower_bound[6]) && check_close(problem->variable_upper_bound[6], -3.0));
    CHECK(check_close(problem->variable_lower_bound[7], -10.0) && check_close(problem->variable_upper_bound[7], -3.0));
    CHECK(check_close(problem->variable_lower_bound[8], 0.0) && check_close(problem->variable_upper_bound[8], 1e20));

    qp_problem_free(problem);
    return 0;
}

static int test_no_objective_row(void)
{
    static const char model[] = "NAME          FEASIBILITY\n"
                                "ROWS\n"
                                " L  R1\n"
                                " G  R2\n"
                                "COLUMNS\n"
                                "    X1  R1  1  R2  2\n"
                                "RHS\n"
                                "    RHS1 R1 3 R2 4\n"
                                "ENDATA\n";
    const char *path = "test_mps_parser_no_objective_tmp.mps";
    CHECK(write_model(path, model));
    qp_problem_t *problem = read_mps_file(path);
    remove(path);
    CHECK(problem != NULL);
    CHECK(problem->num_variables == 1);
    CHECK(problem->num_constraints == 2);
    CHECK(check_close(problem->objective_vector[0], 0.0));
    CHECK(check_close(problem->constraint_upper_bound[0], 3.0));
    CHECK(check_close(problem->constraint_lower_bound[1], 4.0));
    qp_problem_free(problem);
    return 0;
}

static int test_multiline_objective_sense(void)
{
    static const char model[] = "NAME          MAXMODEL\n"
                                "OBJSENSE\n"
                                " MAX\n"
                                "ROWS\n"
                                " N  OBJ\n"
                                "COLUMNS\n"
                                "    X  OBJ  2\n"
                                "ENDATA\n";
    const char *path = "test_mps_parser_objsense_tmp.mps";
    CHECK(write_model(path, model));
    qp_problem_t *problem = read_mps_file(path);
    remove(path);
    CHECK(problem != NULL);
    CHECK(problem->num_variables == 1);
    CHECK(check_close(problem->objective_vector[0], -2.0));
    qp_problem_free(problem);
    return 0;
}

static int test_optional_and_unsupported_sections(void)
{
    static const char quadratic_model[] = "NAME          QUADRATIC\n"
                                          "ROWS\n"
                                          " N  OBJ\n"
                                          "COLUMNS\n"
                                          "    X  OBJ  1\n"
                                          "QUADOBJ\n"
                                          "    X  X  2\n"
                                          "SOS\n"
                                          " S1 SET1\n"
                                          "    X 1\n"
                                          "ENDATA\n";
    const char *quadratic_path = "test_mps_parser_quadratic_tmp.mps";
    CHECK(write_model(quadratic_path, quadratic_model));
    qp_problem_t *problem = read_mps_file(quadratic_path);
    remove(quadratic_path);
    CHECK(problem != NULL);
    CHECK(problem->objective_sparse_matrix_num_nonzeros == 1);
    CHECK(problem->objective_sparse_matrix->row_ptr[0] == 0);
    CHECK(problem->objective_sparse_matrix->row_ptr[1] == 1);
    CHECK(problem->objective_sparse_matrix->col_ind[0] == 0);
    CHECK(check_close(problem->objective_sparse_matrix->val[0], 2.0));
    qp_problem_free(problem);

    static const char unsupported_model[] = "NAME          UNSUPPORTED\n"
                                            "ROWS\n"
                                            " N  OBJ\n"
                                            " L  R1\n"
                                            "COLUMNS\n"
                                            "    X  R1  1\n"
                                            "INDICATORS\n"
                                            " IF X R1 1\n"
                                            "ENDATA\n";
    const char *unsupported_path = "test_mps_parser_unsupported_tmp.mps";
    CHECK(write_model(unsupported_path, unsupported_model));
    problem = read_mps_file(unsupported_path);
    remove(unsupported_path);
    CHECK(problem == NULL);
    return 0;
}

static int test_section_headers_with_arguments(void)
{
    static const char *const headers[] = {
        "QUADOBJ", "QSECTION", "QSECTION      COST", "QSECTION  CAP", "CSECTION  K 0.0 QUAD"};
    for (int i = 0; i < 5; ++i)
    {
        char model[512];
        snprintf(model,
                 sizeof(model),
                 "NAME          HEADERS\n"
                 "ROWS\n"
                 " N  COST\n"
                 " L  CAP\n"
                 "COLUMNS\n"
                 "    X         COST                 1   CAP                  1\n"
                 "    Y         CAP                  1\n"
                 "RHS\n"
                 "    RHS       CAP                  4\n"
                 "%s\n"
                 "    X         X                    2\n"
                 "    X         Y                   -1\n"
                 "ENDATA\n",
                 headers[i]);
        const char *path = "test_mps_parser_header_tmp.mps";
        CHECK(write_model(path, model));
        qp_problem_t *problem = read_mps_file(path);
        remove(path);
        if (i > 2)
        {
            CHECK(problem == NULL);
            continue;
        }
        CHECK(problem != NULL);
        const CsrComponent *Q = problem->objective_sparse_matrix;
        CHECK(problem->objective_sparse_matrix_num_nonzeros == 3 && Q->row_ptr[1] == 2 && Q->row_ptr[2] == 3);
        CHECK(Q->col_ind[0] == 0 && Q->col_ind[1] == 1 && Q->col_ind[2] == 0);
        CHECK(check_close(Q->val[0], 2.0) && check_close(Q->val[1], -1.0) && check_close(Q->val[2], -1.0));
        qp_problem_free(problem);
    }
    return 0;
}

static int test_repeated_qcmatrix_sections(int compressed)
{
    /* More rows than the initial accumulator capacity exercise reallocations.
       Visit rows in reverse order, then append to each in forward order. */
    enum { NUM_ROWS = 24 };
    char model[8192];
    size_t used = (size_t)snprintf(model, sizeof(model), "NAME QCINDEX\nROWS\n N OBJ\n");
    for (int row = 0; row < NUM_ROWS; ++row)
        used += (size_t)snprintf(model + used, sizeof(model) - used, " L R%d\n", row);
    used += (size_t)snprintf(model + used,
                            sizeof(model) - used,
                            "COLUMNS\n X OBJ 1\n Y OBJ 0\nQCMATRIX OBJ\n X X 2\n");
    for (int row = NUM_ROWS - 1; row >= 0; --row)
        used += (size_t)snprintf(model + used,
                                sizeof(model) - used,
                                "QCMATRIX R%d\n X X %d\n",
                                row,
                                row + 1);
    used += (size_t)snprintf(model + used,
                            sizeof(model) - used,
                            "QCMATRIX UNKNOWN\n X X 999\nQCMATRIX OBJ\n Y Y 3\n");
    for (int row = 0; row < NUM_ROWS; ++row)
        used += (size_t)snprintf(model + used,
                                sizeof(model) - used,
                                "QCMATRIX R%d\n Y Y %d\n",
                                row,
                                2 * (row + 1));
    used += (size_t)snprintf(model + used, sizeof(model) - used, "ENDATA\n");
    CHECK(used < sizeof(model));

    const char *path = compressed ? "test_mps_parser_qcmatrix_tmp.mps.gz" : "test_mps_parser_qcmatrix_tmp.mps";
    if (compressed)
    {
        gzFile file = gzopen(path, "wb");
        CHECK(file != NULL);
        int write_ok = gzputs(file, model) >= 0;
        int close_status = gzclose(file);
        CHECK(write_ok && close_status == Z_OK);
    }
    else
        CHECK(write_model(path, model));
    qp_problem_t *problem = read_mps_file(path);
    remove(path);
    CHECK(problem != NULL);
    CHECK(problem->num_variables == 2);
    CHECK(problem->num_constraints == NUM_ROWS);
    CHECK(problem->num_quadratic_constraints == NUM_ROWS);
    CHECK(problem->objective_sparse_matrix_num_nonzeros == 2);
    CHECK(check_close(problem->objective_sparse_matrix->val[0], 2.0));
    CHECK(check_close(problem->objective_sparse_matrix->val[1], 3.0));
    CHECK(problem->quadratic_constraint_offsets[0] == 0);
    for (int qc = 0; qc < NUM_ROWS; ++qc)
    {
        int row = NUM_ROWS - 1 - qc;
        int begin = problem->quadratic_constraint_offsets[qc];
        CHECK(problem->quadratic_constraint_row_indices[qc] == row);
        CHECK(begin == 2 * qc && problem->quadratic_constraint_offsets[qc + 1] == begin + 2);
        CHECK(problem->quadratic_constraint_rows[begin] == 0 && problem->quadratic_constraint_cols[begin] == 0);
        CHECK(problem->quadratic_constraint_rows[begin + 1] == 1 && problem->quadratic_constraint_cols[begin + 1] == 1);
        CHECK(check_close(problem->quadratic_constraint_values[begin], (double)(row + 1)));
        CHECK(check_close(problem->quadratic_constraint_values[begin + 1], 2.0 * (row + 1)));
    }
    qp_problem_free(problem);
    return 0;
}

static int test_quadratic_constraint_entry_order(void)
{
    /* C1 lists its entries out of row order and C2 has only a zero entry. */
    static const char model[] = "NAME QCORDER\n"
                                "ROWS\n"
                                " N OBJ\n"
                                " L C1\n"
                                " L C2\n"
                                " L C3\n"
                                "COLUMNS\n"
                                " X OBJ 1 C1 1\n"
                                " Y OBJ 1 C3 1\n"
                                "RHS\n"
                                " RHS C1 1 C3 1\n"
                                "QCMATRIX C3\n"
                                " Y Y 5\n"
                                "QCMATRIX C1\n"
                                " Y X 1\n"
                                " X Y 2\n"
                                " X X 3\n"
                                " Y Y 4\n"
                                "QCMATRIX C2\n"
                                " X X 0\n"
                                "ENDATA\n";
    const char *path = "test_mps_parser_qcorder_tmp.mps";
    CHECK(write_model(path, model));
    qp_problem_t *problem = read_mps_file(path);
    remove(path);
    CHECK(problem != NULL);
    CHECK(problem->num_quadratic_constraints == 2);
    CHECK(problem->quadratic_constraint_row_indices[0] == 2 && problem->quadratic_constraint_row_indices[1] == 0);
    const int *offsets = problem->quadratic_constraint_offsets;
    CHECK(offsets[0] == 0 && offsets[1] == 1 && offsets[2] == 5);
    const int rows[] = {1, 0, 0, 1, 1}, cols[] = {1, 1, 0, 0, 1};
    const double values[] = {5, 2, 3, 1, 4};
    for (int k = 0; k < 5; ++k)
    {
        CHECK(problem->quadratic_constraint_rows[k] == rows[k]);
        CHECK(problem->quadratic_constraint_cols[k] == cols[k]);
        CHECK(check_close(problem->quadratic_constraint_values[k], values[k]));
    }
    qp_problem_free(problem);
    return 0;
}

static int test_many_names(void)
{
    /* Enough names to grow both name maps several times. Column j has one
       entry in row 7j mod NUM, so every row and column is looked up after
       the maps have been resized. */
    enum { NUM = 3000 };
    static char model[NUM * 48 + 256];
    size_t used = (size_t)snprintf(model, sizeof(model), "NAME MANY\nROWS\n N OBJ\n");
    for (int row = 0; row < NUM; ++row)
        used += (size_t)snprintf(model + used, sizeof(model) - used, " E ROW%d\n", row);
    used += (size_t)snprintf(model + used, sizeof(model) - used, "COLUMNS\n");
    for (int col = 0; col < NUM; ++col)
        used += (size_t)snprintf(model + used, sizeof(model) - used, " COL%d ROW%d %d\n", col, 7 * col % NUM, col + 1);
    used += (size_t)snprintf(model + used, sizeof(model) - used, "ENDATA\n");
    CHECK(used < sizeof(model));

    const char *path = "test_mps_parser_names_tmp.mps";
    CHECK(write_model(path, model));
    qp_problem_t *problem = read_mps_file(path);
    remove(path);
    CHECK(problem != NULL);
    CHECK(problem->num_variables == NUM && problem->num_constraints == NUM);
    const CsrComponent *A = problem->constraint_matrix;
    for (int col = 0; col < NUM; ++col)
    {
        int row = 7 * col % NUM;
        CHECK(A->row_ptr[row + 1] - A->row_ptr[row] == 1);
        CHECK(A->col_ind[A->row_ptr[row]] == col);
        CHECK(check_close(A->val[A->row_ptr[row]], col + 1.0));
    }
    qp_problem_free(problem);
    return 0;
}

static int test_maximize_keeps_quadratic_constraints(void)
{
    /* max x subject to x^2 <= 4: only the objective changes sign. */
    static const char model[] = "NAME MAXQC\n"
                                "OBJSENSE\n"
                                "    MAX\n"
                                "ROWS\n"
                                " N OBJ\n"
                                " L C1\n"
                                "COLUMNS\n"
                                " X OBJ 1\n"
                                "RHS\n"
                                " RHS C1 4\n"
                                "BOUNDS\n"
                                " FR BND X\n"
                                "QCMATRIX C1\n"
                                " X X 1\n"
                                "ENDATA\n";
    const char *path = "test_mps_parser_maxqc_tmp.mps";
    CHECK(write_model(path, model));
    qp_problem_t *problem = read_mps_file(path);
    remove(path);
    CHECK(problem != NULL);
    CHECK(check_close(problem->objective_vector[0], -1.0));
    CHECK(problem->num_quadratic_constraints == 1);
    CHECK(check_close(problem->quadratic_constraint_values[0], 1.0));
    qp_problem_t *socp = qcqp_to_socp_qp(problem, CONE_ROTATED_SOC);
    CHECK(socp != NULL);
    qp_problem_free(socp);
    qp_problem_free(problem);
    return 0;
}

static int test_fixed_format_names_with_spaces(void)
{
    static const char model[] = "NAME          FIXED\n"
                                "ROWS\n"
                                " N  OBJ ROW\n"
                                " L  LIM 1\n"
                                " G  LIM 2\n"
                                " E  BAL 1\n"
                                "COLUMNS\n"
                                "    X 1       OBJ ROW              1   LIM 1                2\n"
                                "    X 1       LIM 2                3\n"
                                "    MARKER                 'MARKER'                 'INTORG'\n"
                                "    Y 2       OBJ ROW           -2.5   BAL 1                1\n"
                                "    MARKER    'MARKER'                 'INTEND'\n"
                                "    Z 3       LIM 1     0.333333333333 BAL 1               -1\n"
                                "RHS\n"
                                "              LIM 1                4   LIM 2                1\n"
                                "    RHS 1     BAL 1                2\n"
                                "RANGES\n"
                                "    RNG 1     LIM 1                3\n"
                                "BOUNDS\n"
                                " UP BND 1     X 1                  8\n"
                                " UP BND 1     Y 2                  7\n"
                                " FR BND 1     Z 3\n"
                                " LO BND 1     X 1       -1.23456789012345\n"
                                "QUADOBJ\n"
                                "    X 1       X 1                  2\n"
                                "    X 1       Z 3                  1\n"
                                "ENDATA\n";
    const char *path = "test_mps_parser_fixed_tmp.mps";
    CHECK(write_model(path, model));
    qp_problem_t *problem = read_mps_file(path);
    remove(path);
    CHECK(problem != NULL);

    CHECK(problem->num_variables == 3);
    CHECK(problem->num_constraints == 3);
    CHECK(check_close(problem->objective_vector[0], 1.0));
    CHECK(check_close(problem->objective_vector[1], -2.5));
    CHECK(check_close(problem->objective_vector[2], 0.0));

    CHECK(check_close(problem->variable_lower_bound[0], -1.23456789012345));
    CHECK(check_close(problem->variable_upper_bound[0], 8.0));
    CHECK(check_close(problem->variable_lower_bound[1], 0.0));
    CHECK(check_close(problem->variable_upper_bound[1], 7.0));
    CHECK(isinf(problem->variable_lower_bound[2]) && problem->variable_lower_bound[2] < 0.0);
    CHECK(isinf(problem->variable_upper_bound[2]) && problem->variable_upper_bound[2] > 0.0);

    CHECK(check_close(problem->constraint_lower_bound[0], 1.0));
    CHECK(check_close(problem->constraint_upper_bound[0], 4.0));
    CHECK(check_close(problem->constraint_lower_bound[1], 1.0));
    CHECK(isinf(problem->constraint_upper_bound[1]) && problem->constraint_upper_bound[1] > 0.0);
    CHECK(check_close(problem->constraint_lower_bound[2], 2.0));
    CHECK(check_close(problem->constraint_upper_bound[2], 2.0));

    const CsrComponent *A = problem->constraint_matrix;
    CHECK(problem->constraint_matrix_num_nonzeros == 5);
    CHECK(A->row_ptr[1] == 2 && A->row_ptr[2] == 3 && A->row_ptr[3] == 5);
    CHECK(A->col_ind[0] == 0 && check_close(A->val[0], 2.0));
    CHECK(A->col_ind[1] == 2 && check_close(A->val[1], 0.333333333333));
    CHECK(A->col_ind[2] == 0 && check_close(A->val[2], 3.0));
    CHECK(A->col_ind[3] == 1 && check_close(A->val[3], 1.0));
    CHECK(A->col_ind[4] == 2 && check_close(A->val[4], -1.0));

    const CsrComponent *Q = problem->objective_sparse_matrix;
    CHECK(problem->objective_sparse_matrix_num_nonzeros == 3);
    CHECK(Q->row_ptr[1] == 2 && Q->row_ptr[2] == 2 && Q->row_ptr[3] == 3);
    CHECK(Q->col_ind[0] == 0 && check_close(Q->val[0], 2.0));
    CHECK(Q->col_ind[1] == 2 && check_close(Q->val[1], 1.0));
    CHECK(Q->col_ind[2] == 0 && check_close(Q->val[2], 1.0));

    qp_problem_free(problem);
    return 0;
}

static int test_fixed_format_qcmatrix_row_with_space(void)
{
    static const char model[] = "NAME          FIXEDQC\n"
                                "ROWS\n"
                                " N  OBJ ROW\n"
                                " L  CAP 1\n"
                                "COLUMNS\n"
                                "    X 1       OBJ ROW              1\n"
                                "RHS\n"
                                "    RHS 1     CAP 1                4\n"
                                "BOUNDS\n"
                                " FR BND 1     X 1\n"
                                "QCMATRIX   CAP 1\n"
                                "    X 1       X 1                  1\n"
                                "ENDATA\n";
    const char *path = "test_mps_parser_fixed_qc_tmp.mps";
    CHECK(write_model(path, model));
    qp_problem_t *problem = read_mps_file(path);
    remove(path);
    CHECK(problem != NULL);
    CHECK(problem->num_quadratic_constraints == 1);
    CHECK(problem->quadratic_constraint_row_indices[0] == 0);
    CHECK(problem->quadratic_constraint_offsets[1] == 1);
    CHECK(check_close(problem->quadratic_constraint_values[0], 1.0));
    CHECK(check_close(problem->constraint_upper_bound[0], 4.0));
    qp_problem_free(problem);
    return 0;
}

static int test_free_rows_and_lenient_fallback(void)
{
    /* Entries for an extra N row are valid and ignored. */
    static const char free_rows[] = "NAME FREEROWS\n"
                                    "ROWS\n"
                                    " N OBJ\n"
                                    " N SPARE\n"
                                    " L R1\n"
                                    "COLUMNS\n"
                                    " X OBJ 1 SPARE 3\n"
                                    " X R1 2\n"
                                    "RHS\n"
                                    " RHS R1 3 SPARE 1\n"
                                    "ENDATA\n";
    /* An undefined row is not fixed format either; it is skipped as before. */
    static const char undefined_row[] = "NAME UNDEFINED\n"
                                        "ROWS\n"
                                        " N OBJ\n"
                                        " L R1\n"
                                        "COLUMNS\n"
                                        " X OBJ 1 R9 5\n"
                                        " X R1 2\n"
                                        "RHS\n"
                                        " RHS R1 3\n"
                                        "ENDATA\n";
    const char *models[] = {free_rows, undefined_row};
    for (int i = 0; i < 2; ++i)
    {
        const char *path = "test_mps_parser_lenient_tmp.mps";
        CHECK(write_model(path, models[i]));
        qp_problem_t *problem = read_mps_file(path);
        remove(path);
        CHECK(problem != NULL);
        CHECK(problem->num_variables == 1);
        CHECK(problem->num_constraints == 1);
        CHECK(check_close(problem->objective_vector[0], 1.0));
        CHECK(problem->constraint_matrix_num_nonzeros == 1);
        CHECK(check_close(problem->constraint_matrix->val[0], 2.0));
        CHECK(check_close(problem->constraint_upper_bound[0], 3.0));
        qp_problem_free(problem);
    }
    return 0;
}

static int test_columns_after_columns_section(void)
{
    /* y, z, w, v, u are missing from COLUMNS and first appear in BOUNDS, QUADOBJ and QCMATRIX. */
    static const char model[] = "NAME          LATE\n"
                                "ROWS\n"
                                " N  obj\n"
                                " L  c1\n"
                                "COLUMNS\n"
                                "    x         obj       1         c1        1\n"
                                "RHS\n"
                                "    RHS       c1        4\n"
                                "BOUNDS\n"
                                " LO BOUND     y         0.5\n"
                                " UP BOUND     y         3\n"
                                " FR BOUND     z\n"
                                " UP w 2\n"
                                "QUADOBJ\n"
                                "    x         y         1\n"
                                "    y         y         2\n"
                                "    z         z         1\n"
                                "    v         v         4\n"
                                "QCMATRIX   c1\n"
                                "    u         u         1\n"
                                "ENDATA\n";
    const char *path = "test_mps_parser_late_tmp.mps";
    CHECK(write_model(path, model));
    qp_problem_t *problem = read_mps_file(path);
    remove(path);
    CHECK(problem != NULL);

    CHECK(problem->num_variables == 6);
    CHECK(problem->num_constraints == 1);
    CHECK(check_close(problem->objective_vector[0], 1.0));
    for (int j = 1; j < 6; ++j)
        CHECK(check_close(problem->objective_vector[j], 0.0));
    CHECK(check_close(problem->variable_lower_bound[1], 0.5) && check_close(problem->variable_upper_bound[1], 3.0));
    CHECK(isinf(problem->variable_lower_bound[2]) && problem->variable_lower_bound[2] < 0.0);
    CHECK(isinf(problem->variable_upper_bound[2]) && problem->variable_upper_bound[2] > 0.0);
    CHECK(check_close(problem->variable_lower_bound[3], 0.0) && check_close(problem->variable_upper_bound[3], 2.0));
    for (int j = 4; j < 6; ++j)
        CHECK(check_close(problem->variable_lower_bound[j], 0.0) && isinf(problem->variable_upper_bound[j]));

    CHECK(problem->constraint_matrix_num_nonzeros == 1);
    CHECK(problem->constraint_matrix->col_ind[0] == 0);
    CHECK(check_close(problem->constraint_upper_bound[0], 4.0));

    const CsrComponent *Q = problem->objective_sparse_matrix;
    CHECK(problem->objective_sparse_matrix_num_nonzeros == 5);
    const int row_ptr[] = {0, 1, 3, 4, 4, 5, 5};
    for (int i = 0; i <= 6; ++i)
        CHECK(Q->row_ptr[i] == row_ptr[i]);
    const int cols[] = {1, 0, 1, 2, 4};
    const double values[] = {1, 1, 2, 1, 4};
    for (int k = 0; k < 5; ++k)
        CHECK(Q->col_ind[k] == cols[k] && check_close(Q->val[k], values[k]));

    CHECK(problem->num_quadratic_constraints == 1);
    CHECK(problem->quadratic_constraint_row_indices[0] == 0);
    CHECK(problem->quadratic_constraint_offsets[1] == 1);
    CHECK(problem->quadratic_constraint_rows[0] == 5 && problem->quadratic_constraint_cols[0] == 5);
    CHECK(check_close(problem->quadratic_constraint_values[0], 1.0));

    qp_problem_free(problem);
    return 0;
}

int main(void)
{
    CHECK(test_missing_file() == 0);
    CHECK(test_set_name_less_sections() == 0);
    CHECK(test_integer_bound_defaults() == 0);
    CHECK(test_no_objective_row() == 0);
    CHECK(test_multiline_objective_sense() == 0);
    CHECK(test_optional_and_unsupported_sections() == 0);
    CHECK(test_section_headers_with_arguments() == 0);
    CHECK(test_repeated_qcmatrix_sections(0) == 0);
    CHECK(test_repeated_qcmatrix_sections(1) == 0);
    CHECK(test_quadratic_constraint_entry_order() == 0);
    CHECK(test_maximize_keeps_quadratic_constraints() == 0);
    CHECK(test_many_names() == 0);
    CHECK(test_fixed_format_names_with_spaces() == 0);
    CHECK(test_fixed_format_qcmatrix_row_with_space() == 0);
    CHECK(test_free_rows_and_lenient_fallback() == 0);
    CHECK(test_columns_after_columns_section() == 0);
    return 0;
}
