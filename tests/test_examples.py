# Copyright (c) 2026 Maher Ben Abdessalem
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://apache.org
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Smoke tests verifying the computational physics scripts in ``examples/``."""

from __future__ import annotations

import importlib.util
from pathlib import Path
from types import ModuleType

import pytest

EXAMPLES_DIR = Path(__file__).resolve().parent.parent / "examples"


def _load_example(filename: str) -> ModuleType:
    """Dynamically load a script from ``examples/`` by filename."""
    path = EXAMPLES_DIR / filename
    if not path.exists():
        pytest.skip(f"Example script not present at {path}")

    spec = importlib.util.spec_from_file_location(path.stem, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_maxwell_riemann_silberstein_energy_conservation() -> None:
    """Verify 1D C ⊗ O Maxwell pulse conserves energy within 1e-6 relative drift."""
    mod = _load_example("maxwell_riemann_silberstein.py")
    init_energy, final_energy = mod.run_simulation(nx=100, dx=0.1, dt=0.02, steps=50)

    rel_drift = abs(final_energy - init_energy) / init_energy
    assert init_energy > 0.0
    assert rel_drift < 1e-6


def test_dirac_spacetime_algebra_norm_conservation() -> None:
    """Verify 1D Cl(1,3) ≅ H ⊗ H_split Dirac spinor conserves probability norm."""
    mod = _load_example("dirac_spacetime_algebra.py")
    init_norm, final_norm = mod.run_simulation(
        nx=100, dx=0.1, dt=0.02, steps=50, mass=0.5
    )

    rel_drift = abs(final_norm - init_norm) / init_norm
    assert init_norm > 0.0
    assert rel_drift < 1e-6


def test_standard_model_minimal_left_ideal() -> None:
    """Verify C ⊗ O idempotent projector, vacuum annihilation, and Clifford CAR."""
    mod = _load_example("standard_model_ideals.py")
    checks = mod.verify_standard_model_ideal()

    assert checks["idempotent"] is True
    assert checks["orthogonal"] is True
    assert checks["annihilated"] is True
    assert checks["car_satisfied"] is True
    assert checks["all_states_nonzero"] is True


def test_dixon_grand_unification_testbed() -> None:
    """Verify 64D C ⊗ H ⊗ O table resolution, associator dynamics, and norm drift."""
    mod = _load_example("dixon_grand_unification_testbed.py")
    metrics = mod.run_64d_simulation(nx=80, dx=0.1, dt=0.02, steps=40)

    assert metrics["resolved_rules"] == 4096.0
    assert metrics["assoc_subalgebra_norm"] == 0.0
    assert metrics["octonion_associator_init"] > 0.1
    assert metrics["octonion_associator_final"] > 0.1
    assert metrics["rel_drift"] < 1e-6
