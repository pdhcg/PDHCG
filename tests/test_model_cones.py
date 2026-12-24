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

import numpy as np
import pytest
import scipy.sparse as sp
from pdhcg._core import solve_once

from pdhcg import ConeSpec, ConeType, Model


def _quiet_model(model: Model) -> Model:
    model.setParams(
        TimeLimit=30.0,
        FeasibilityTol=1e-6,
        OptimalityTol=1e-6,
        LogLevel=0,
    )
    return model


def test_model_variable_soc_columnar_input(solver_device) -> None:
    model = _quiet_model(
        Model(
            objective_vector=np.array([0.0, 0.0, 1.0]),
            constraint_matrix=sp.csr_matrix([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]),
            constraint_lower_bound=np.array([3.0, 4.0]),
            constraint_upper_bound=np.array([3.0, 4.0]),
            variable_cones=ConeSpec(
                ConeType.SOC,
                np.array([0], dtype=np.int32),
                v_dims=1,
            ),
        )
    )

    model.optimize(device=solver_device)

    assert model.Status == "OPTIMAL"
    np.testing.assert_allclose(model.X, [3.0, 4.0, 5.0], atol=2e-4)


@pytest.mark.parametrize("cone_type", [ConeType.SOC, ConeType.RSOC])
def test_warm_start_keeps_cone_solution(solver_device, cone_type) -> None:
    # min c'x over a cone block with x[0] = 1, started from its own solution.
    model = Model(
        objective_vector=np.array([0.0, 1.0, 1.0, 2.0]),
        constraint_matrix=np.eye(1, 4), constraint_lower_bound=np.ones(1), constraint_upper_bound=np.ones(1),
        variable_cones=ConeSpec(cone_type, np.array([0], dtype=np.int32), v_dims=2),
    )
    model.setParams(LogLevel=0, OptimalityTol=1e-6, FeasibilityTol=1e-6, TimeLimit=15.0)
    model.optimize(device=solver_device)
    assert model.Status == "OPTIMAL"
    model.setWarmStart(primal=np.array(model.X), dual=np.array(model.Pi))
    model.setParam("iteration_limit", 0)
    model.optimize(device=solver_device)
    assert model.Status == "OPTIMAL"


@pytest.mark.parametrize("sense, sign", [("L", 1), ("G", -1)])
def test_quadratic_constraint_from_file(solver_device, tmp_path, sense, sign) -> None:
    # min -x - y subject to x + x^2 + 2 y^2 <= 1, or its negative with >=.
    path = tmp_path / "ellipse.qps"
    path.write_text(f"""NAME ELLIPSE
ROWS
 N OBJ
 {sense} ROW
COLUMNS
 X OBJ -1 ROW {sign}
 Y OBJ -1
RHS
 RHS ROW {sign}
BOUNDS
 FR BND X
 FR BND Y
QCMATRIX ROW
 X X {sign}
 Y Y {2 * sign}
ENDATA
""")
    model = Model.read_file(str(path))
    assert model.num_vars == 2
    _quiet_model(model).optimize(device=solver_device)
    assert model.Status == "OPTIMAL"
    x = np.sqrt(5.0 / 6.0) - 0.5
    np.testing.assert_allclose(model.X, [x, x / 2 + 0.25], atol=1e-4)


def test_model_rejects_legacy_cone_dicts() -> None:
    with pytest.raises(TypeError, match="ConeSpec"):
        Model(
            objective_vector=np.zeros(3),
            variable_cones=[{"type": "soc", "start_idx": 0, "v_dim": 1}],
        )


def test_low_level_rejects_legacy_cone_dicts(solver_device) -> None:
    with pytest.raises(ValueError, match="ConeSpec"):
        solve_once(
            None,
            None,
            sp.csr_matrix((0, 3)),
            np.zeros(3),
            cones=[{"type": "soc", "start_idx": 0, "v_dim": 1}],
            device=solver_device,
        )


@pytest.mark.parametrize("sparse", [False, True], ids=["dense", "csr"])
def test_model_native_affine_soc_columnar_input(solver_device, sparse: bool) -> None:
    affine_matrix = np.array([[0.0], [0.0], [1.0]])
    if sparse:
        affine_matrix = sp.csr_matrix(affine_matrix)
    model = _quiet_model(
        Model(
            objective_vector=np.array([1.0]),
            affine_cone_matrix=affine_matrix,
            affine_cone_offset=np.array([3.0, 4.0, 0.0]),
            affine_cones=ConeSpec(
                ConeType.SOC,
                np.array([0], dtype=np.int32),
                v_dims=1,
            ),
        )
    )

    model.optimize(device=solver_device)

    assert model.Status == "OPTIMAL"
    np.testing.assert_allclose(model.X, [5.0], atol=2e-4)


def test_model_variable_psd_svec_input(solver_device) -> None:
    sqrt_two = np.sqrt(2.0)
    model = _quiet_model(
        Model(
            objective_vector=np.array([0.0, 0.0, 1.0]),
            constraint_matrix=sp.csr_matrix([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]),
            constraint_lower_bound=np.array([1.0, 2.0 * sqrt_two]),
            constraint_upper_bound=np.array([1.0, 2.0 * sqrt_two]),
            variable_cones=ConeSpec(ConeType.PSD, np.array([0], dtype=np.int32), v_dims=2),
        )
    )

    model.optimize(device=solver_device)

    assert model.Status == "OPTIMAL"
    np.testing.assert_allclose(model.X, [1.0, 2.0 * sqrt_two, 4.0], atol=8e-4)


def test_model_native_affine_psd_svec_input(solver_device) -> None:
    sqrt_two = np.sqrt(2.0)
    model = _quiet_model(
        Model(
            objective_vector=np.array([1.0]),
            affine_cone_matrix=sp.csr_matrix([[1.0], [0.0], [0.0]]),
            affine_cone_offset=np.array([0.0, sqrt_two, 1.0]),
            affine_cones=ConeSpec(ConeType.PSD, np.array([0], dtype=np.int32), v_dims=2),
        )
    )

    model.optimize(device=solver_device)

    assert model.Status == "OPTIMAL"
    np.testing.assert_allclose(model.X, [1.0], atol=8e-4)


def test_cvxpy_constant_exp_rows_use_equalities_instead_of_fixed_slots(solver_device) -> None:
    cp = pytest.importorskip("cvxpy")
    import pdhcg.cvxpy_backend  # noqa: F401

    z = cp.Variable()
    problem = cp.Problem(cp.Minimize(z), [cp.ExpCone(0.0, 1.0, z)])

    value = problem.solve(solver="PDHCG", device=solver_device, eps=1e-6, verbose=False)

    assert problem.status == cp.OPTIMAL
    assert value == pytest.approx(1.0, abs=5e-4)


@pytest.mark.parametrize(
    ("constraint_kind", "expected_dual"),
    [("nonnegative", 1.0), ("equality", -1.0)],
)
def test_cvxpy_linear_dual_signs(solver_device, constraint_kind: str, expected_dual: float) -> None:
    cp = pytest.importorskip("cvxpy")
    import pdhcg.cvxpy_backend  # noqa: F401

    x = cp.Variable()
    constraint = x >= 1.0 if constraint_kind == "nonnegative" else x == 1.0
    problem = cp.Problem(cp.Minimize(x), [constraint])

    problem.solve(solver="PDHCG", device=solver_device, eps=1e-7, verbose=False)

    assert problem.status == cp.OPTIMAL
    assert x.value == pytest.approx(1.0, abs=5e-5)
    assert constraint.dual_value == pytest.approx(expected_dual, abs=5e-5)


def test_cvxpy_soc_dual_sign_and_order(solver_device) -> None:
    cp = pytest.importorskip("cvxpy")
    import pdhcg.cvxpy_backend  # noqa: F401

    u = cp.Variable(2)
    t = cp.Variable()
    fixed = u == np.array([3.0, 4.0])
    cone = cp.SOC(t, u)
    problem = cp.Problem(cp.Minimize(t), [fixed, cone])

    problem.solve(solver="PDHCG", device=solver_device, eps=1e-7, verbose=False)

    assert problem.status == cp.OPTIMAL
    np.testing.assert_allclose(fixed.dual_value, [-0.6, -0.8], atol=5e-5)
    np.testing.assert_allclose(cone.dual_value[0], [1.0], atol=5e-5)
    np.testing.assert_allclose(cone.dual_value[1].ravel(), [-0.6, -0.8], atol=5e-5)


def test_cvxpy_psd_primal_and_dual_svec_order(solver_device) -> None:
    cp = pytest.importorskip("cvxpy")
    import pdhcg.cvxpy_backend  # noqa: F401

    matrix = cp.Variable((2, 2), symmetric=True)
    fixed = [matrix[0, 0] == 1.0, matrix[0, 1] == 2.0]
    cone = matrix >> 0
    problem = cp.Problem(cp.Minimize(matrix[1, 1]), [*fixed, cone])

    problem.solve(solver="PDHCG", device=solver_device, eps=1e-6, verbose=False)

    assert problem.status == cp.OPTIMAL
    np.testing.assert_allclose(matrix.value, [[1.0, 2.0], [2.0, 4.0]], atol=2e-3)
    np.testing.assert_allclose(cone.dual_value, [[4.0, -2.0], [-2.0, 1.0]], atol=3e-3)
