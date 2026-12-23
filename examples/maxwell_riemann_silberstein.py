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

"""Relativistic Maxwell Solver in Bioctonions (C ⊗ O) via Tensor Products.

Physics Background
------------------
In classical electrodynamics, the electric field **E** and magnetic field **B**
can be combined into the complex Riemann–Silberstein vector:

    F = E + i B

When embedded in the 16-dimensional bioctonion tensor algebra C ⊗ O
(constructed via ``slots = [("standard", None), ("standard", None)]``):

1. **Hyperbolic Spacetime Operator:** While spatial octonion units satisfy
   ``e_k² = -1`` (Euclidean signature), tensoring with the commuting complex
   unit ``i = e[1,0]`` yields ``(i e_1)² = e[1,1]² = +1``. This converts the
   spatial derivative operator ``e[1,1] ∂_x`` into a genuine Minkowski
   hyperbolic wave operator without external complex-number workarounds.
2. **Unified Maxwell Evolution:** In 1D along the x-axis with transverse fields
   ``E_y`` (channel ``e[0,2]``) and ``i B_z`` (channel ``e[1,3]``), all four
   source-free Maxwell equations collapse into a single first-order evolution
   equation:

       ∂_t F = -e[1,1] ∂_x F

3. **Octonionic Extension:** Embedding inside C ⊗ O (rather than C ⊗ H) leaves
   the upper octonionic channels (``e[0,4..7]`` and ``e[1,4..7]``) available
   for exploring non-associative Proca mass terms, dyonic magnetic sources, or
   associator perturbations while preserving exact vacuum Maxwell behavior on
   the associative quaternionic subalgebra.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from hypercomplex_algebra import multiply_tensor_expressions

SlotSpec = list[tuple[str, int | None]]
ProductRule = tuple[float, int, int]


class TensorMaxwellGrid:
    """1D periodic grid solver driven by ``hypercomplex-algebra`` tensor rules.

    Parameters
    ----------
    slots:
        Tensor algebra specification passed to
        :func:`hypercomplex_algebra.multiply_tensor_expressions`.
    dims:
        Basis dimensions ``(dim_slot_0, dim_slot_1)`` for each tensor slot.
    nx:
        Number of uniform spatial grid points.
    dx:
        Spatial grid spacing.
    """

    def __init__(
        self,
        slots: SlotSpec,
        dims: tuple[int, int] = (2, 8),
        nx: int = 200,
        dx: float = 0.05,
    ) -> None:
        self.slots: SlotSpec = slots
        self.dims: tuple[int, int] = dims
        self.nx: int = nx
        self.dx: float = dx
        self.prod_map: dict[tuple[int, int, int, int], ProductRule] = (
            self._resolve_basis_products()
        )

    def _resolve_basis_products(
        self,
    ) -> dict[tuple[int, int, int, int], ProductRule]:
        """Pre-resolve all basis-element products via ``multiply_tensor_expressions``."""
        prod_map: dict[tuple[int, int, int, int], ProductRule] = {}
        d0, d1 = self.dims

        for i0 in range(d0):
            for i1 in range(d1):
                for j0 in range(d0):
                    for j1 in range(d1):
                        expr_a = f"e[{i0},{i1}]"
                        expr_b = f"e[{j0},{j1}]"
                        res = multiply_tensor_expressions(expr_a, expr_b, self.slots)

                        if res == "0":
                            continue

                        sign = -1.0 if res.startswith("-") else 1.0
                        clean = res.lstrip("-")

                        if clean == "1":
                            k0, k1 = 0, 0
                        else:
                            bracket_content = clean[
                                clean.index("[") + 1 : clean.index("]")
                            ]
                            k0, k1 = map(int, bracket_content.split(","))

                        prod_map[(i0, i1, j0, j1)] = (sign, k0, k1)

        return prod_map

    def mul(
        self,
        field_a: NDArray[np.float64],
        field_b: NDArray[np.float64],
    ) -> NDArray[np.float64]:
        """Multiply two tensor fields of shape ``(nx, dim0, dim1)`` pointwise."""
        out = np.zeros_like(field_a)
        for (i0, i1, j0, j1), (sign, k0, k1) in self.prod_map.items():
            out[:, k0, k1] += sign * field_a[:, i0, i1] * field_b[:, j0, j1]
        return out

    def rhs(self, state: NDArray[np.float64]) -> NDArray[np.float64]:
        """Evaluate ``-e[1,1] * ∂_x F`` using 2nd-order periodic central differences."""
        df_dx = (np.roll(state, -1, axis=0) - np.roll(state, 1, axis=0)) / (
            2.0 * self.dx
        )
        operator = np.zeros_like(state)
        operator[:, 1, 1] = 1.0  # e[1,1] = i * e_1
        return -self.mul(operator, df_dx)


def verify_symbolic_identities(slots: SlotSpec) -> None:
    """Print symbolic tensor checks confirming hyperbolic Maxwell behavior."""
    sq_op = multiply_tensor_expressions("e[1,1]", "e[1,1]", slots)
    act_ey = multiply_tensor_expressions("-e[1,1]", "e[0,2]", slots)
    act_ibz = multiply_tensor_expressions("-e[1,1]", "e[1,3]", slots)

    print("=== Symbolic C ⊗ O Tensor Verification ===")
    print(f"Hyperbolic operator square (i*e1)^2 : {sq_op}")
    print(f"-e[1,1] * e[0,2]  (Ey -> -i*Bz)     : {act_ey}")
    print(f"-e[1,1] * e[1,3]  (i*Bz -> -Ey)     : {act_ibz}")
    print()


def run_simulation(
    nx: int = 200,
    dx: float = 0.05,
    dt: float = 0.02,
    steps: int = 150,
) -> tuple[float, float]:
    """Propagate a Gaussian Riemann–Silberstein EM pulse using 4th-order Runge–Kutta."""
    slots: SlotSpec = [("standard", None), ("standard", None)]
    verify_symbolic_identities(slots)

    x = np.linspace(0.0, nx * dx, nx, endpoint=False)
    solver = TensorMaxwellGrid(slots=slots, dims=(2, 8), nx=nx, dx=dx)

    # Initialize right-moving electromagnetic pulse: F = Ey * e[0,2] + i*Bz * e[1,3]
    field = np.zeros((nx, 2, 8), dtype=np.float64)
    pulse = np.exp(-((x - 3.0) ** 2) / 0.5)
    field[:, 0, 2] = pulse  # E_y
    field[:, 1, 3] = pulse  # i * B_z

    initial_energy = float(np.sum(field**2) * dx)

    # RK4 time integration (stable along the imaginary axis of skew-symmetric spatial stencils)
    for _ in range(steps):
        k1 = solver.rhs(field)
        k2 = solver.rhs(field + 0.5 * dt * k1)
        k3 = solver.rhs(field + 0.5 * dt * k2)
        k4 = solver.rhs(field + dt * k3)
        field += (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)

    final_energy = float(np.sum(field**2) * dx)

    print("=== RK4 Wave Propagation Diagnostics ===")
    print(f"Grid points / dt / steps : {nx} / {dt} / {steps}")
    print(f"Initial Field Energy     : {initial_energy:.10f}")
    print(f"Final Field Energy       : {final_energy:.10f}")
    print(f"Relative Energy Drift    : {abs(final_energy - initial_energy) / initial_energy:.2e}")

    return initial_energy, final_energy


if __name__ == "__main__":
    run_simulation()
