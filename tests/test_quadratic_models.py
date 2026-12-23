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

"""Quadratic objectives Q + R^T D R built through the Python API.

The small models have closed-form solutions. The low-rank middle matrix D is
checked against equivalent models without D: folding a PSD D into R, or
expanding an indefinite D into an explicit Q. A diagonal term in Q keeps
those models strongly convex, so each has one solution and both forms must
reach it; without it, the rank-6 objective converges too slowly to compare.
"""

import numpy as np
import pytest
import scipy.sparse as sp

from pdhcg import PDHCG, Model


def configure(model, tolerance=1e-6, iteration_limit=None):
    model.setParams(
        Presolve=False, LogLevel=0, TimeLimit=30.0,
        OptimalityTol=tolerance, FeasibilityTol=tolerance,
    )
    if iteration_limit is not None:
        model.setParam("IterationLimit", iteration_limit)
    return model


def unit_simplex_model(**objective):
    # x1 + x2 = 1, x >= 0
    return configure(Model(
        constraint_matrix=np.array([[1.0, 1.0]]),
        constraint_lower_bound=[1.0], constraint_upper_bound=[1.0],
        variable_lower_bound=[0.0, 0.0], **objective,
    ))


def assert_solution(model, x, objective):
    assert model.Status == "OPTIMAL"
    np.testing.assert_allclose(model.X, x, rtol=0, atol=1e-4)
    assert model.ObjVal == pytest.approx(objective, abs=1e-4)


def test_low_rank_only(solver_device):
    # 0.5 ||x||^2 on the simplex: x = (1/2, 1/2).
    model = unit_simplex_model(
        objective_vector=[0.0, 0.0], objective_matrix_low_rank=sp.eye(2, format="csc"),
    )
    model.optimize(device=solver_device)
    assert_solution(model, [0.5, 0.5], 0.25)


def test_sparse_and_low_rank(solver_device):
    # 0.5 x^T (2I) x + 0.5 ||x||^2 on the simplex: x = (1/2, 1/2).
    model = unit_simplex_model(
        objective_vector=[0.0, 0.0],
        objective_matrix=sp.diags([2.0, 2.0], format="csc"),
        objective_matrix_low_rank=sp.eye(2, format="csc"),
    )
    model.optimize(device=solver_device)
    assert_solution(model, [0.5, 0.5], 0.75)


def test_without_constraint_matrix(solver_device):
    # Unconstrained min x1^2 + x2^2 - 2 x1 - 2 x2: x = (1, 1).
    model = configure(Model(
        objective_vector=[-2.0, -2.0], objective_matrix=sp.diags([2.0, 2.0], format="csc"),
    ))
    model.optimize(device=solver_device)
    assert_solution(model, [1.0, 1.0], -2.0)


def test_sparse_diagonal(solver_device):
    # 2 x1^2 + x2^2 + x1 + x2 on the simplex: x = (1/3, 2/3).
    model = unit_simplex_model(
        objective_vector=[1.0, 1.0], objective_matrix=sp.diags([4.0, 2.0], format="csc"),
    )
    model.optimize(device=solver_device)
    assert_solution(model, [1.0 / 3.0, 2.0 / 3.0], 5.0 / 3.0)


def random_problem(seed, n=40, rank=6, rows=20):
    rng = np.random.default_rng(seed)
    r = rng.standard_normal((rank, n)) * 0.5
    r[np.abs(r) < 0.25] = 0.0
    a = sp.csr_matrix(rng.standard_normal((rows, n)))
    return sp.csr_matrix(r), a, rng.standard_normal(n), rng.standard_normal(rows)


def solve(device, r, a, c, b, *, d=None, shift=1.0, q=None, **params):
    """Solve with objective 0.5 x^T (shift I + Q + R^T D R) x + c^T x."""
    q = shift * sp.identity(c.size, format="csr") + (q if q is not None else 0)
    model = configure(Model(
        objective_vector=c, constraint_matrix=a,
        constraint_lower_bound=b, constraint_upper_bound=b,
        objective_matrix=sp.csr_matrix(q), objective_matrix_low_rank=r,
        objective_matrix_low_rank_middle=d,
        variable_lower_bound=np.full(c.size, -10.0), variable_upper_bound=np.full(c.size, 10.0),
    ), iteration_limit=20000)
    model.ModelSense = PDHCG.MINIMIZE
    model.setParams(**params)
    model.optimize(device=device)
    assert model.Status == "OPTIMAL"
    return model.X, model.ObjVal


def assert_close(x, y):
    np.testing.assert_allclose(x, y, rtol=0, atol=1e-4)


def test_identity_middle_matches_no_middle(solver_device):
    r, a, c, b = random_problem(seed=0)
    assert_close(solve(solver_device, r, a, c, b)[0],
                 solve(solver_device, r, a, c, b, d=np.ones(6))[0])


@pytest.mark.parametrize("exact", [True, False])
def test_zero_middle_drops_the_low_rank_term(solver_device, exact):
    r, a, c, b = random_problem(seed=8)
    assert_close(solve(solver_device, None, a, c, b)[0],
                 solve(solver_device, r, a, c, b, d=np.zeros(6), ExactDualBlock=exact)[0])


def test_diagonal_middle_matches_folded_r(solver_device):
    r, a, c, b = random_problem(seed=1)
    d = np.array([0.3, 1.7, 0.9, 2.4, 0.5, 1.1])
    # R^T D R = (sqrt(D) R)^T (sqrt(D) R) because D is positive.
    folded = sp.diags(np.sqrt(d)) @ r
    assert_close(solve(solver_device, folded, a, c, b)[0],
                 solve(solver_device, r, a, c, b, d=d)[0])


def test_dense_middle_matches_folded_r(solver_device):
    r, a, c, b = random_problem(seed=2)
    m = np.random.default_rng(3).standard_normal((6, 6))
    d = m.T @ m + 0.2 * np.eye(6)
    d = 0.5 * (d + d.T)
    # With D = L L^T, R^T D R = (L^T R)^T (L^T R).
    folded = sp.csr_matrix(np.linalg.cholesky(d).T @ r.toarray())
    assert_close(solve(solver_device, folded, a, c, b)[0],
                 solve(solver_device, r, a, c, b, d=d)[0])


def test_indefinite_middle_matches_explicit_q(solver_device):
    r, a, c, b = random_problem(seed=3)
    m = np.random.default_rng(4).standard_normal((6, 6))
    eigenvalues, eigenvectors = np.linalg.eigh(m.T @ m)
    eigenvalues[0] = -0.3
    d = eigenvectors @ np.diag(eigenvalues) @ eigenvectors.T
    d = 0.5 * (d + d.T)
    assert np.min(np.linalg.eigvalsh(d)) < 0
    # An indefinite D cannot be folded into R; compare with Q = R^T D R. The
    # shift makes 4 I + R^T D R positive definite while D stays indefinite.
    dense_r = r.toarray()
    q = dense_r.T @ d @ dense_r
    q = 0.5 * (q + q.T)
    assert np.min(np.linalg.eigvalsh(q + 4.0 * np.eye(c.size))) > 0
    expected, expected_objective = solve(solver_device, None, a, c, b, q=q, shift=4.0)
    actual, actual_objective = solve(solver_device, r, a, c, b, d=d, shift=4.0)
    assert_close(expected, actual)
    assert actual_objective == pytest.approx(expected_objective, abs=1e-4)


def test_sparse_middle_matches_dense_middle(solver_device):
    r, a, c, b = random_problem(seed=4)
    m = np.random.default_rng(5).standard_normal((6, 6))
    d = m.T @ m + 0.2 * np.eye(6)
    d = 0.5 * (d + d.T)
    mask = np.abs(d) > 0.3
    mask |= mask.T
    np.fill_diagonal(mask, True)
    d = np.where(mask, d, 0.0)
    assert_close(solve(solver_device, r, a, c, b, d=d)[0],
                 solve(solver_device, r, a, c, b, d=sp.csr_matrix(d))[0])


def test_sparse_diagonal_middle_matches_vector(solver_device):
    r, a, c, b = random_problem(seed=6)
    d = np.array([0.3, 1.7, 0.9, 2.4, 0.5, 1.1])
    assert_close(solve(solver_device, r, a, c, b, d=d)[0],
                 solve(solver_device, r, a, c, b, d=sp.diags(d).tocsr())[0])


@pytest.mark.parametrize("features, density", [(8, 1.0), (120, 0.02)])
def test_exact_dual_block_matches_split(solver_device, features, density):
    # L2-SVM dual: 0.5 (|Z x|^2 + |x|^2) - 1^T x, y^T x = 0, x >= 0.
    rng = np.random.default_rng(7)
    labels = np.where(rng.random(1500) < 0.5, 1.0, -1.0)
    z = labels * (rng.standard_normal((features, 1500)) + 0.3 * labels)
    z = sp.csr_matrix(z * (rng.random(z.shape) < density))
    results = []
    for exact in (True, False):
        model = configure(Model(
            objective_vector=-np.ones(1500), constraint_matrix=labels[None, :],
            constraint_lower_bound=[0.0], constraint_upper_bound=[0.0],
            objective_matrix=sp.identity(1500, format="csr"), objective_matrix_low_rank=z,
            variable_lower_bound=np.zeros(1500),
        ), tolerance=1e-7)
        model.setParam("ExactDualBlock", exact)
        model.optimize(device=solver_device)
        assert model.Status == "OPTIMAL"
        results.append(model)
    assert_close(results[0].X, results[1].X)
    assert results[0].IterCount <= 400


@pytest.mark.parametrize("norm", ["linf", "l2"])
@pytest.mark.parametrize("quadratic", [True, False])
def test_relative_residuals(solver_device, quadratic, norm):
    # Sizes for a QP: max(|b|, |Ax|) and max(|p|, |d|); for an LP: |b| and |p| + |d|.
    matrix = np.array([[1.0, 2.0, 0.0], [0.0, 1.0, -1.0]])
    lower, upper = np.array([3.0, -np.inf]), np.array([3.0, 40.0])
    model = configure(Model(
        objective_vector=[1.0, 2.0, -9.0], constraint_matrix=matrix,
        constraint_lower_bound=lower, constraint_upper_bound=upper,
        objective_matrix=sp.diags([0.4, 0.1, 0.01]).tocsr() if quadratic else None,
        variable_lower_bound=np.zeros(3), variable_upper_bound=np.full(3, 100.0),
    ), iteration_limit=30)
    model.setParam("OptimalityNorm", norm)
    model.optimize(device=solver_device)

    def size(vector):
        return np.linalg.norm(vector, np.inf if norm == "linf" else 2)

    activity = matrix @ model.X
    residual = size(activity - np.clip(activity, lower, upper))
    bounds, objectives = size([3.0, 40.0]), [abs(model.ObjVal), abs(model.DualObj)]
    assert residual > 0 and size(activity) > bounds
    rows = max(bounds, size(activity)) if quadratic else bounds
    objective = max(objectives) if quadratic else sum(objectives)
    assert model.RelPrimalResidual == pytest.approx(residual / (1 + rows), rel=1e-6)
    assert model.RelGap == pytest.approx(abs(model.ObjVal - model.DualObj) / (1 + objective), rel=1e-6)


@pytest.mark.parametrize("rows", [0, 1])
@pytest.mark.parametrize("cost, weight", [(1e3, 1.0), (1e6, 1.0), (1.0, 1e-4)])
def test_diagonal_without_active_rows(solver_device, cost, weight, rows):
    # min 0.5 weight x^2 - cost x, with or without the row x >= 0.
    matrix = dict(constraint_matrix=np.ones((1, 1)), constraint_lower_bound=[0.0]) if rows else {}
    model = configure(Model(
        objective_vector=[-cost], objective_matrix=sp.diags([weight]).tocsr(), **matrix,
    ), iteration_limit=1000)
    model.optimize(device=solver_device)
    assert model.Status == "OPTIMAL"
    assert model.X[0] == pytest.approx(cost / weight, rel=1e-5)
