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
#include "device_general_op.h"

#include "distributed_interface.h"
#include "pdhcg_types.h"
#include "spmv_backend.h"

typedef struct
{
    int num_rows;
    int num_cols;
    int num_nonzeros;
    int *row_ptr;
    int *col_ind;
    double *val;
} device_sparse_matrix_csr_t;

typedef struct
{
    device_sparse_matrix_csr_t *objective_sparse_matrix;
    double *diagonal_objective_matrix;
    quad_obj_type_t quad_obj_type;

    pdhcg_spmv_ctx_t *spmv_ctx_Q;

    double norm;
    double nonconvexity;
    double *primal_obj_product;

    pdhcg_device_vector_t vec_primal_obj_prod;

    device_sparse_matrix_csr_t *objective_lowrank_matrix;
    device_sparse_matrix_csr_t *objective_lowrank_matrix_t;
    pdhcg_spmv_ctx_t *spmv_ctx_R;
    pdhcg_spmv_ctx_t *spmv_ctx_Rt;

    double *Rx_product; /* Tail view of the state's dual_product allocation. */

    pdhcg_device_vector_t vec_Rx_prod;
    int num_rank_lowrank_obj;

    int lowrank_middle_type;
    double *d_middle_diag;
    double *d_middle_dense;
    double *Rx_buffer;

    double *global_primal_obj_product;
    pdhcg_device_vector_t vec_global_primal_obj_prod;
} quadratic_objective_term_t;

typedef struct
{
    double *gradient;
    double *direction;
    double *scalar_buffer;
    bool precond_enabled;
    double *diag_h_static;
    double *m_diag;
    double *m_inv;
    double *Ms_buffer;
    double cached_inv_tau;
    double tol_scale;
} bb_step_size_t;

typedef enum
{
    INNER_SOLVER_DIRECT = 0,
    INNER_SOLVER_INNER_LOOP,
    INNER_SOLVER_SPLIT,
    INNER_SOLVER_DUAL_BLOCK
} inner_solver_mode_t;

typedef struct dual_block_context_s dual_block_context_t;

/* Split update, Q = D + G with D diagonal in the prox and G lifted with w (docs/algorithm.md):
       x+ = proj( (x/tau - (c + G w - A'y)) / (1/tau + D) )
       w+ = (w + beta (2x+ - x)) / (1 + beta),   tau = eta/omega, beta = eta*delta*omega, sigma = eta*omega/delta
   Nonconvex Q starts with this rule and D = 0 (phase 0); phase 1 uses D = d I and w+ = w + theta (x+ - w). */
typedef struct
{
    double *current_w;
    double *initial_w;
    double *reflected_w;
    double *pdhg_w;
    double *delta_w;
    double *effective_objective; /* c + G w for the primal step */
    double *prox_diagonal;       /* D */
    double *lifted_diagonal;     /* G when Q is diagonal, else NULL */
    double *norm_vector;         /* warm start of split_joint_norm */
    double *norm_dual;           /* its scratch, constraint-sized */
    double delta;                /* weight of w against y */
    double lifted_norm;          /* upper bound on ||G|| */
    double constraint_norm;      /* ||A|| */
    double delta_center;         /* delta from the search; adaptation stays near it */
    double center_norm;          /* joint norm at delta_center, 0 when not searched */
    double prox_scalar;          /* d in phase 1, else 0 */
    bool lifted;                 /* false when G = 0: no w */
    bool shared_w;               /* current_w is state->current_lifted_solution */
    bool weighted_projection;    /* D varies inside a cone block */
    bool nonconvex;
    int phase;                   /* nonconvex Q only */
    int expansions;              /* phase 0: weighted count of expansive restarts */
} split_context_t;

/* Fused CUDA iterations of the direct and split updates. */
typedef struct
{
    /* Split with a non-diagonal Q: [Q, -A'; R, 0] applied to [w; y] in one SpMV. */
    device_sparse_matrix_csr_t primal_matrix;
    pdhcg_spmv_ctx_t *spmv_ctx;
    pdhcg_device_vector_t vec_primal_dual_solution;
    pdhcg_device_vector_t vec_product;
    void *stream;
    void *ready;
    void *graph;       /* a full evaluation period */
    void *early_graph; /* a shorter early one (check_interval) */
    /* Split only: {a, b, c, d} in w+ = a w + b (2x+ - x) + c x and G w = Q w - d w. On the device, so a captured
       graph follows restarts. */
    double *split_rule;
} fused_context_t;

typedef struct
{
    inner_solver_mode_t mode;
    split_context_t *split;
    dual_block_context_t *dual_block;
    bb_step_size_t *bb_step_size;
    fused_context_t *fused_context;
    double *primal_buffer;
    double tol;
    double min_tol;
    int iteration_limit;
    int total_count;
} inner_solver_t;

typedef struct distributed_cone_split_s distributed_cone_split_t;
typedef struct psd_projection_runtime_s psd_projection_runtime_t;
struct cone_bucket_s;

typedef enum
{
    CONE_AXIS_VARIABLE = 0,
    CONE_AXIS_CONSTRAINT = 1
} cone_axis_t;

typedef struct
{
    cone_axis_t axis;
    int num_blocks;
    int *start_idx;                       /* permuted by bucket */
    int *v_dim;                           /* permuted by bucket */
    double *power_alpha;                  /* permuted by bucket; NULL if no power cones */
    char *is_fixed;                       /* NULL if no fixes */
    unsigned char *coordinate_type;    /* device [num_variables], variable side: 0 box, 1 cone, 2 fixed section */
    double *projection_workspace;        /* device [PDHCG_CONE_WORKSPACE_STRIDE * num_blocks] */
    double *residual_workspace;          /* device [PDHCG_CONE_WORKSPACE_STRIDE * num_blocks] */
    double *infeasibility_workspace;     /* device [PDHCG_CONE_WORKSPACE_STRIDE * num_blocks] */
    double *complementarity_residual;     /* device [num_blocks] */
    double *power_violation_workspace;    /* device [2 * num_blocks], variable side only */
    double *coordinate_rescaling;         /* device [num_constraints], affine side only */
    double *effective_objective_gradient; /* device [num_variables] */
    double *bb_primal_snapshot;           /* device [num_variables] */
    struct cone_bucket_s *buckets;
    int num_buckets;
    bool has_power_cones;
    bool has_psd_cones;
    psd_projection_runtime_t *psd;
    distributed_cone_split_t *split;
    /* Host copy of the local blocks with no fixed slot, no finite bound and a
       closed-form dual (not PSD), so rec(C)* = C* can be checked analytically. */
    cone_blocks_t plain_blocks;
} cone_runtime_t;

typedef enum
{
    LP,
    CONVEX_QP,
    NONCONVEX_QP,
    CONVEX_QCQP
} problem_type_t;

typedef struct
{
    int num_variables;
    int num_constraints;
    double *variable_lower_bound;
    double *variable_upper_bound;
    double *objective_vector;
    double objective_constant;
    quadratic_objective_term_t *quadratic_objective_term;
    device_sparse_matrix_csr_t *constraint_matrix;
    device_sparse_matrix_csr_t *constraint_matrix_t;
    double *constraint_lower_bound;
    double *constraint_upper_bound;
    double *affine_cone_offset;
    double objective_vector_norm;
    double constraint_bound_norm;
    double *constraint_lower_bound_finite_val;
    double *constraint_upper_bound_finite_val;
    double *variable_lower_bound_finite_val;
    double *variable_upper_bound_finite_val;

    double *initial_primal_solution;
    double *current_primal_solution;
    double *pdhg_primal_solution;
    double *reflected_primal_solution;
    double *dual_product;
    double *initial_dual_solution;
    double *current_dual_solution; /* Tail view of the current_primal_solution allocation. */
    double *current_lifted_solution; /* The split's w, after y in the same allocation; NULL without Q. */
    double *pdhg_dual_solution;
    double *reflected_dual_solution;
    double *primal_product;
    double step_size;
    double *d_primal_step_size;
    double *d_dual_step_size;
    double primal_weight;
    int total_count;
    bool is_this_major_iteration;
    double primal_weight_error_sum;
    double primal_weight_last_error;
    double best_primal_weight;
    double best_primal_dual_residual_gap;

    double *constraint_rescaling;
    double *variable_rescaling;
    double constraint_bound_rescaling;
    double objective_vector_rescaling;
    double *primal_slack;
    double *dual_slack;
    double rescaling_time_sec;
    double cumulative_time_sec;

    double *primal_residual;
    double absolute_primal_residual;
    double relative_primal_residual;
    double *dual_residual;
    double absolute_dual_residual;
    double relative_dual_residual;
    double primal_objective_value;
    double dual_objective_value;
    double objective_gap;
    double relative_objective_gap;
    double *infeasibility_dual_workspace; /* device [num_variables]; preserves the iteration dual_slack */
    double max_primal_ray_infeasibility;
    double max_dual_ray_infeasibility;
    double primal_ray_linear_objective;
    double dual_ray_objective;
    termination_reason_t termination_reason;

    double *delta_primal_solution;
    double *delta_dual_solution;
    double fixed_point_error;
    double initial_fixed_point_error;
    double last_trial_fixed_point_error;
    int inner_count;
    int *d_inner_count;

    pdhcg_device_sparse_t sparse_handle;
    pdhcg_device_blas_t blas_handle;

    pdhcg_spmv_ctx_t *spmv_ctx_A;
    pdhcg_spmv_ctx_t *spmv_ctx_At;
    pdhcg_device_vector_t vec_primal_sol;
    pdhcg_device_vector_t vec_dual_sol;
    pdhcg_device_vector_t vec_primal_prod;
    pdhcg_device_vector_t vec_dual_prod;

    double *ones_primal;
    double *ones_dual;

    double feasibility_polishing_time;
    int feasibility_iteration;

    problem_type_t problem_type;
    inner_solver_t *inner_solver;
    grid_context_t *grid_context;

    bool has_variable_cones;
    bool has_primal_start; /* otherwise SOC and RSOC blocks start from a point of their own */
    cone_runtime_t cones;
    cone_runtime_t affine_cones;
    int num_original_variables;
} pdhg_solver_state_t;

typedef enum
{
    PROJ_METHOD_THREAD = 0,
    PROJ_METHOD_WARP = 1,
    PROJ_METHOD_BLOCK = 2,
    PROJ_METHOD_GRID = 3,
    PROJ_METHOD_GRID_WEIGHTED = 4,
    NUM_PROJ_METHODS = 5
} cone_proj_method_t;

#define PDHCG_LARGE_CONE_MIN_VDIM 32768
#define PDHCG_LARGE_CONE_BLOCKS_PER_CONE 128
#define PDHCG_CONE_WORKSPACE_STRIDE 8
#define PDHCG_CONE_GRID_ROOT_ITERATIONS 40

typedef struct cone_bucket_s
{
    cone_type_t type;
    cone_proj_method_t method;
    int offset; /* start within permuted cone arrays */
    int count;
} cone_bucket_t;

typedef enum
{
    PDHCG_D_NONE = 0,
    PDHCG_D_DIAG = 1,
    PDHCG_D_DENSE = 2
} lowrank_middle_kind_t;

typedef struct
{
    int num_variables;
    int num_constraints;
    int num_rank_lowrank_obj;
    double *variable_lower_bound;
    double *variable_upper_bound;
    double *objective_vector;
    double objective_constant;

    CsrComponent *constraint_matrix;
    int constraint_matrix_num_nonzeros;

    CsrComponent *objective_sparse_matrix;
    int objective_sparse_matrix_num_nonzeros;

    CsrComponent *objective_lowrank_matrix;
    int objective_lowrank_matrix_num_nonzeros;

    lowrank_middle_kind_t objective_lowrank_middle_kind;
    double *objective_lowrank_middle_diag;
    double *objective_lowrank_middle_dense;

    double *diagonal_quad_objective;

    double *constraint_lower_bound;
    double *constraint_upper_bound;

    double *primal_start;
    double *dual_start;
    quad_obj_type_t quad_type;
} processed_qp_problem_t;
