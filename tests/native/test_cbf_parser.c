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

#include "cbf_parser.h"
#include "pdhcg.h"

#include <math.h>
#include <stdio.h>
#include <string.h>

#define CHECK(condition)                                                                                               \
    do                                                                                                                 \
    {                                                                                                                  \
        if (!(condition))                                                                                              \
        {                                                                                                              \
            fprintf(stderr, "CHECK failed at %s:%d: %s\n", __FILE__, __LINE__, #condition);                            \
            return 1;                                                                                                  \
        }                                                                                                              \
    } while (0)

enum
{
    NUM_VARS = 80
};

static const char *const path = "test_cbf_parser_tmp.cbf";

static int write_text(const char *text)
{
    FILE *file = fopen(path, "w");
    if (!file)
        return 0;
    int ok = fputs(text, file) >= 0;
    return fclose(file) == 0 && ok;
}

/* Row 0 is longer than the insertion-sort limit and lists its columns in
   descending order, with duplicates on column 5 and a cancellation on column
   7. Row 1 is short and also out of order. */
static int write_sorting_model(void)
{
    FILE *file = fopen(path, "w");
    if (!file)
        return 0;
    fprintf(file, "VER\n3\n\nOBJSENSE\nMIN\n\nVAR\n%d 1\nF %d\n\nCON\n2 1\nL+ 2\n\n", NUM_VARS, NUM_VARS);
    fprintf(file, "ACOORD\n%d\n", NUM_VARS + 3 + 4);
    for (int col = NUM_VARS - 1; col >= 0; --col)
    {
        if (col % 2)
            fprintf(file, "0 %d %.1e\n", col, (double)(col + 1));
        else
            fprintf(file, "0  %d\t%d\n", col, col + 1);
    }
    fprintf(file, "0 5 0.5\n0 5 +.5\n0 7 -8\n");
    fprintf(file, "1 2 2.5e0\n1 0 -1E-1\n1 1 +.75\n1 0 0.1\n");
    return fclose(file) == 0;
}

static int check_sorting(void)
{
    CHECK(write_sorting_model());
    qp_problem_t *problem = read_cbf_file(path);
    remove(path);
    CHECK(problem != NULL);
    CHECK(problem->num_variables == NUM_VARS && problem->num_constraints == 2);
    const CsrComponent *A = problem->constraint_matrix;
    CHECK(problem->constraint_matrix_num_nonzeros == NUM_VARS - 1 + 2);
    CHECK(A->row_ptr[0] == 0 && A->row_ptr[1] == NUM_VARS - 1 && A->row_ptr[2] == NUM_VARS + 1);
    int k = 0;
    for (int col = 0; col < NUM_VARS; ++col)
    {
        if (col == 7)
            continue;
        CHECK(A->col_ind[k] == col);
        CHECK(A->val[k] == (col == 5 ? 7.0 : col + 1.0));
        ++k;
    }
    CHECK(A->col_ind[k] == 1 && A->val[k] == 0.75);
    CHECK(A->col_ind[k + 1] == 2 && A->val[k + 1] == 2.5);
    qp_problem_free(problem);
    return 0;
}

static int check_rejects(const char *entry)
{
    char model[512];
    snprintf(model, sizeof(model), "VER\n3\n\nVAR\n2 1\nF 2\n\nCON\n1 1\nL= 1\n\nACOORD\n1\n%s\n", entry);
    CHECK(write_text(model));
    qp_problem_t *problem = read_cbf_file(path);
    remove(path);
    CHECK(problem == NULL);
    return 0;
}

int main(void)
{
    CHECK(check_sorting() == 0);
    CHECK(check_rejects("0 x 1") == 0);
    CHECK(check_rejects("0 1") == 0);
    CHECK(check_rejects("0 99999999999 1") == 0);
    CHECK(check_rejects("0 1 abc") == 0);
    return 0;
}
