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
    /* Scale state storage in place; device_problem supplies original structure and cone metadata. */
    void pdhcg_device_rescale_problem(const pdhg_parameters_t *params,
                                      const qp_problem_t *device_problem,
                                      pdhg_solver_state_t *state);
    void pdhcg_device_initialize_finite_bounds(pdhg_solver_state_t *state);
    /* Squared norm of the scaled fixed cone entries, which count like the bounds of the rows. */
    double fixed_cone_entries_norm2(const qp_problem_t *device_problem, const pdhg_solver_state_t *state);
#ifdef __cplusplus
}
#endif
