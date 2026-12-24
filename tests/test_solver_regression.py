# Copyright 2026 Hongpei Li
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#         http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Small deterministic problems with independently known solutions/statuses."""

import numpy as np
import pytest
import scipy.sparse as sp

from pdhcg import Model


def configure(model):
    model.setParams(
        Presolve=False, LogLevel=0, TimeLimit=15.0,
        OptimalityTol=1e-7, FeasibilityTol=1e-7,
    )
    return model


@pytest.mark.parametrize("mode", ["inner", "split"])
def test_sparse_constrained_qp(solver_device, mode):
    # Q is SPD and non-diagonal. Choose c using a known KKT point:
    # x* = 1, Ax* = 2, row multipliers = 1, Qx* + c = A^T y*.
    n = 32
    q = sp.diags([-np.ones(n - 1), 4 * np.ones(n), -np.ones(n - 1)],
                 [-1, 0, 1], format="csr")
    a = sp.hstack([sp.eye(n // 2), sp.eye(n // 2)], format="csr")
    expected_x = np.ones(n)
    expected_y = np.ones(n // 2)
    c = np.asarray(a.T @ expected_y - q @ expected_x)
    model = configure(Model(
        objective_vector=c, objective_matrix=q, constraint_matrix=a,
        constraint_lower_bound=2 * np.ones(n // 2),
        variable_lower_bound=np.zeros(n),
    ))
    model.setParam("non_diagonal_quadratic_mode", mode)
    model.optimize(device=solver_device)

    assert model.Status == "OPTIMAL"
    np.testing.assert_allclose(model.X, expected_x, rtol=0, atol=5e-5)
    np.testing.assert_allclose(model.Pi, expected_y, rtol=0, atol=5e-5)
    assert np.min(a @ model.X - 2) >= -5e-5
    assert np.min(model.X) >= -5e-5
    np.testing.assert_allclose(q @ model.X + c - a.T @ model.Pi, 0, atol=5e-5)
    expected_objective = 0.5 * expected_x @ q @ expected_x + c @ expected_x
    actual_objective = 0.5 * model.X @ q @ model.X + c @ model.X
    assert model.ObjVal == pytest.approx(expected_objective, abs=5e-5)
    assert model.ObjVal == pytest.approx(actual_objective, abs=1e-9)
    assert model.RelPrimalResidual <= 1e-7
    assert model.RelDualResidual <= 1e-7
    assert model.RelGap <= 1e-7


@pytest.mark.parametrize("n", [8, 24])
def test_split_dominant_directions(solver_device, n):
    # Q = 50 Z Z' + tridiag(-1, 4, -1). c comes from the KKT point: Qx* + c - A'y* - lam = 0.
    t = np.arange(n)
    z = np.column_stack([np.cos(0.3 * t), np.sin(0.7 * t) + 0.5])
    tridiagonal = sp.diags([-np.ones(n - 1), 4 * np.ones(n), -np.ones(n - 1)], [-1, 0, 1]).toarray()
    q = sp.csr_matrix(50.0 * z @ z.T + tridiagonal)
    active = n // 4
    inside = n - 2 * active
    a = sp.csr_matrix(np.vstack([np.ones(n), np.r_[np.zeros(2 * active), (-1.0) ** np.arange(inside)]]))
    expected_x = np.r_[np.zeros(active), np.ones(active), np.full(inside, 0.5)]
    expected_y = np.array([0.5, -0.25])
    bound_multiplier = np.r_[np.ones(active), -np.ones(active), np.zeros(inside)]
    c = a.T @ expected_y + bound_multiplier - q @ expected_x
    b = a @ expected_x
    model = configure(Model(
        objective_vector=c, objective_matrix=q, constraint_matrix=a,
        constraint_lower_bound=b, constraint_upper_bound=b,
        variable_lower_bound=np.zeros(n), variable_upper_bound=np.ones(n),
    ))
    model.setParams(non_diagonal_quadratic_mode="split")
    model.optimize(device=solver_device)

    assert model.Status == "OPTIMAL"
    np.testing.assert_allclose(model.X, expected_x, rtol=0, atol=5e-5)
    np.testing.assert_allclose(model.Pi, expected_y, rtol=0, atol=5e-5)


def infeasible_lp():
    # Individually valid rows, jointly inconsistent: x >= 1 and x <= 0.
    return configure(Model(
        objective_vector=[0.0], constraint_matrix=sp.csr_matrix([[1.0], [1.0]]),
        constraint_lower_bound=[1.0, -np.inf], constraint_upper_bound=[np.inf, 0.0],
    ))


def test_infeasible_lp(solver_device):
    model = infeasible_lp()
    model.setParams(InfeasibleTol=1e-6, iteration_limit=2000)
    model.optimize(device=solver_device)
    assert model.Status == "PRIMAL_INFEASIBLE"
    assert model.DualRayObj > 0
    assert model.MaxDualRayInfeas / model.DualRayObj <= 1e-6


def test_row_met_only_at_the_bounds(solver_device):
    # The ray of such a row has objective 0 up to rounding error, which certifies nothing.
    rng = np.random.default_rng(0)
    for n in [1, 2, 3, 4, 5] * 2:
        row, upper = rng.uniform(0.1, 3, n).round(1), rng.uniform(0.1, 5, n).round(2)
        for gap, status in [(0.0, "OPTIMAL"), (1e-5, "PRIMAL_INFEASIBLE")]:
            model = configure(Model(
                objective_vector=rng.normal(size=n), constraint_matrix=row[None],
                constraint_lower_bound=[(1 + gap) * (row @ upper)],
                variable_lower_bound=np.zeros(n), variable_upper_bound=upper,
            ))
            model.optimize(device=solver_device)
            assert model.Status == status
            if gap == 0.0:
                np.testing.assert_allclose(model.X, upper, rtol=0, atol=1e-5)


@pytest.mark.parametrize("tolerance", [None, 1e-12], ids=["default", "strict"])
def test_infeasible_lp_certificate_tolerance(solver_device, tolerance):
    model = infeasible_lp()
    model.setParam("iteration_limit", 2000)
    if tolerance is not None:
        model.setParam("InfeasibleTol", tolerance)
    else:
        assert model.getParam("InfeasibleTol") == 1e-10
    model.optimize(device=solver_device)
    assert model.Status == "PRIMAL_INFEASIBLE"
    assert model.DualRayObj > 0
    assert model.MaxDualRayInfeas / model.DualRayObj <= model.getParam("InfeasibleTol")


def test_unbounded_lp(solver_device):
    # min -x, x >= 0.
    model = configure(Model(
        objective_vector=[-1.0], constraint_matrix=sp.csr_matrix([[1.0]]),
        constraint_lower_bound=[0.0],
    ))
    model.setParam("iteration_limit", 2000)
    model.optimize(device=solver_device)
    assert model.Status == "DUAL_INFEASIBLE"
    assert model.PrimalRayLinObj < 0
    assert model.MaxPrimalRayInfeas / -model.PrimalRayLinObj <= model.getParam("InfeasibleTol")


def test_scaled_feasible_lp(solver_device):
    # Both global rescaling factors are far from one. This feasible bounded LP
    # must not be rejected by a certificate measured in the scaled units.
    model = configure(Model(
        objective_vector=[1e4], constraint_matrix=sp.csr_matrix([[1.0]]),
        constraint_lower_bound=[1e4], constraint_upper_bound=[2e4],
    ))
    model.setParam("iteration_limit", 10000)
    model.optimize(device=solver_device)
    assert model.Status == "OPTIMAL"
    np.testing.assert_allclose(model.X, [1e4], rtol=1e-6, atol=0)
    assert model.ObjVal == pytest.approx(1e8, rel=1e-6)
    assert model.RelPrimalResidual <= 1e-7
    assert model.RelDualResidual <= 1e-7
    assert model.RelGap <= 1e-7


def test_infeasible_qp(solver_device):
    # Adding convex curvature cannot make the contradictory rows feasible.
    model = configure(Model(
        objective_vector=[0.0], objective_matrix=sp.csr_matrix([[1.0]]),
        constraint_matrix=sp.csr_matrix([[1.0], [1.0]]),
        constraint_lower_bound=[1.0, -np.inf], constraint_upper_bound=[np.inf, 0.0],
    ))
    model.setParam("iteration_limit", 10000)
    model.optimize(device=solver_device)
    assert model.Status == "PRIMAL_INFEASIBLE"
    assert model.DualRayObj > 0
    assert model.MaxDualRayInfeas / model.DualRayObj <= model.getParam("InfeasibleTol")


def test_unbounded_qp(solver_device):
    # The direction (0, 1) satisfies H d = 0 and c'd = -1.
    model = configure(Model(
        objective_vector=[0.0, -1.0], objective_matrix=sp.diags([2.0, 0.0], format="csr"),
        constraint_matrix=sp.eye(2, format="csr"), constraint_lower_bound=[0.0, 0.0],
    ))
    model.setParam("iteration_limit", 2000)
    model.optimize(device=solver_device)
    assert model.Status == "DUAL_INFEASIBLE"
    assert model.PrimalRayLinObj < 0
    assert model.MaxPrimalRayInfeas / -model.PrimalRayLinObj <= model.getParam("InfeasibleTol")


@pytest.mark.parametrize("feasible", [True, False], ids=["feasible", "infeasible"])
@pytest.mark.parametrize("place", ["bound", "row"])
def test_certificate_with_large_bounds(solver_device, place, feasible):
    # min t with t = x, x >= 2e10, or with t - x >= 2e10, 0 <= x <= 1. The infeasible version adds t <= 1e10.
    size = 2e10
    rows = place == "row"
    model = configure(Model(
        objective_vector=[0.0, 1.0], constraint_matrix=sp.csr_matrix([[-1.0, 1.0]]),
        constraint_lower_bound=[size if rows else 0.0], constraint_upper_bound=[np.inf if rows else 0.0],
        variable_lower_bound=[0.0 if rows else size, -np.inf],
        variable_upper_bound=[1.0 if rows else np.inf, np.inf if feasible else size / 2],
    ))
    model.setParam("iteration_limit", 20000)
    model.optimize(device=solver_device)
    if feasible:
        # A zero row bound makes the tolerance absolute, finer than a double at this size.
        assert model.Status == "OPTIMAL" if rows else model.Status in ("OPTIMAL", "ITERATION_LIMIT")
        assert model.ObjVal == pytest.approx(size, rel=1e-6)
    else:
        assert model.Status == "PRIMAL_INFEASIBLE"


@pytest.mark.parametrize("bounded", [True, False], ids=["bounded", "unbounded"])
def test_lp_certificate_with_large_costs(solver_device, bounded):
    # min -2e10 x over 0 <= x <= 1, or over x >= 0.
    model = configure(Model(
        objective_vector=[-2e10], constraint_matrix=sp.csr_matrix([[1.0]]),
        constraint_lower_bound=[0.0], constraint_upper_bound=[1.0 if bounded else np.inf],
    ))
    model.setParam("iteration_limit", 20000)
    model.optimize(device=solver_device)
    assert model.Status == ("OPTIMAL" if bounded else "DUAL_INFEASIBLE")
    if bounded:
        assert model.ObjVal == pytest.approx(-2e10, rel=1e-6)


def test_qp_certificate_with_large_costs(solver_device):
    # min x^2 + 0.5 x y + y^2 - 2e10 x, with (x, y) = 2e10 (8, -2) / 15.
    model = configure(Model(
        objective_vector=[-2e10, 0.0], objective_matrix=sp.csr_matrix([[2.0, 0.5], [0.5, 2.0]]),
        constraint_matrix=sp.csr_matrix([[1.0, 1.0]]),
    ))
    model.setParam("iteration_limit", 20000)
    model.optimize(device=solver_device)
    assert model.Status == "OPTIMAL"
    np.testing.assert_allclose(model.X, np.array([8.0, -2.0]) * 2e10 / 15, rtol=1e-6)
