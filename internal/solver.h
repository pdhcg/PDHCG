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

#pragma once

#include "ball_placement.h"
#include "pdhcg_types.h"
#include "presolve_wrapper.h"
#include <stdbool.h>

#ifdef __cplusplus
extern "C"
{
#endif

    typedef enum
    {
        PDHCG_POSTSOLVE_FAILED = 0,  /* result is unchanged and still in reduced space */
        PDHCG_POSTSOLVE_OK,          /* primal and dual solutions are in original space */
        PDHCG_POSTSOLVE_PRIMAL_ONLY, /* primal is in original space; dual fields are zero */
    } pdhcg_postsolve_status_t;

    /* The problem that is solved in place of the given one: quadratic rows are cones, and balls lie on the variables. */
    typedef struct
    {
        const qp_problem_t *given;
        qp_problem_t *conic;         /* NULL without quadratic rows */
        ball_placement_t *placement; /* NULL without balls */
        const qp_problem_t *problem;
    } reformulation_t;

    pdhcg_result_t *optimize(const pdhg_parameters_t *params, const qp_problem_t *original_problem);

    /* Returns false if a quadratic row is not supported. */
    bool pdhcg_reformulate(const qp_problem_t *given, const pdhg_parameters_t *params, reformulation_t *reformulation);
    void pdhcg_restore_result(pdhcg_result_t *result, const reformulation_t *reformulation);
    void pdhcg_reformulation_free(reformulation_t *reformulation);

    int pdhcg_validate_fixed_cone_sections(const qp_problem_t *problem);

    /* pdhcg_postsolve folds both failure kinds into 0; the solver must tell them apart. */
    pdhcg_postsolve_status_t pdhcg_postsolve_detailed(const pdhcg_presolve_info_t *info,
                                                      pdhcg_result_t *result,
                                                      const qp_problem_t *original_problem);

    /* The original problem from a recovered point, with what is left of the limits. */
    void pdhcg_resume_problem(const pdhcg_result_t *recovered,
                              const qp_problem_t *original,
                              const pdhg_parameters_t *params,
                              qp_problem_t *resumed,
                              pdhg_parameters_t *remaining);

    /* The later result with the effort of both; frees the earlier one. */
    pdhcg_result_t *pdhcg_join_results(pdhcg_result_t *recovered, pdhcg_result_t *resumed);

#ifdef __cplusplus
}
#endif
