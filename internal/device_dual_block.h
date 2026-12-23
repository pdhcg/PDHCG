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

#include "internal_types.h"

#ifdef __cplusplus
extern "C"
{
#endif
    /* Exact dual block for H = D + R'MR with D >= 0 diagonal and M >= 0 (docs/algorithm.md).
       NULL when the quadratic term does not have this form. */
    dual_block_context_t *pdhcg_device_dual_block_create(pdhg_solver_state_t *state);

    /* Leaves the candidates in pdhg_*_solution and the last step in delta_*_solution. */
    void pdhcg_device_dual_block_execute(pdhg_solver_state_t *state, int iterations);
    void pdhcg_device_dual_block_destroy(dual_block_context_t *context);
#ifdef __cplusplus
}
#endif
