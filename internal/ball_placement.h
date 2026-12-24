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

#pragma once

#include "pdhcg_types.h"

#ifdef __cplusplus
extern "C"
{
#endif

    typedef struct
    {
        qp_problem_t *problem;
        int *new_column; /* of each variable */
        int *new_row;    /* of each row, -1 in the cones that have moved */
    } ball_placement_t;

    /* Second-order cones on the rows that hold free variables in a ball become cones on the variables themselves,
       where every projection satisfies them exactly. The constants of their rows become fixed variables. Returns
       NULL if there are none. */
    ball_placement_t *place_balls_on_variables(const qp_problem_t *original);

    /* Put the solution back on the variables and rows of the original problem. */
    void restore_placed_balls(pdhcg_result_t *result, const qp_problem_t *original, const ball_placement_t *placement);

    void ball_placement_free(ball_placement_t *placement);

#ifdef __cplusplus
}
#endif
