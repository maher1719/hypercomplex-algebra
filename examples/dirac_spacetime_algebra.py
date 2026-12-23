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

"""Relativistic Dirac Equation in Spacetime Algebra Cl(1,3) ≅ H ⊗ H_split.

Physics Background
------------------
The 16-dimensional tensor product of standard quaternions H and split-quaternions
H_split (``slots = [("standard", None), ("split", 2)]``) is algebraically
isomorphic to the Dirac Clifford algebra Cl(1,3) with Minkowski signature
(+1, -1, -1, -1):

    γ⁰ = e[0,2]   (timelike:   (γ⁰)² = +1)
    γ¹ = e[1,3]   (spacelike:  (γ¹)² = -1)
    γ² = e[2,3]   (spacelike:  (γ²)² = -1)
    γ³ = e[3,3]   (spacelike:  (γ³)² = -1)

With the chiral pseudoscalar γ⁵ = γ⁰ γ¹ γ² γ³, the 1D massive Dirac equation
in natural units (ℏ = c = 1):

    (i γ^μ ∂_μ - m) ψ = 0   ⟹   ∂_t ψ = -α¹ ∂_x ψ - m β ψ

maps directly onto algebraic multiplication in H ⊗ H_split, where α¹ = γ⁰ γ¹ = e[1,1]
(satisfying (α¹)² = +1) and the mass-coupling generator rotates spinor phases
without any 4×4 complex matrix libraries.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from hypercomplex_algebra import multiply_tensor_expressions

SlotSpec = list[tuple[str, int | None]]
ProductRule = tuple[float, int, int]


class DiracSpacetimeGrid:
    """1D periodic Dirac spinor solver in Cl(1,3) ≅ H ⊗ H_split."""

    def __init__(
        self,
        slots: SlotSpec,
        dims: tuple[int, int] = (4, 4),
        nx: int = 200,
        dx: float = 0.05,
        mass: float = 0.5,
    ) -> None:
        self.slots: SlotSpec = slots
        self.dims: tuple[int, int] = dims
        self.nx: int = nx
        self.dx: float = dx
        self.mass: float = mass
        self.prod_map: dict[tuple[int, int, int, int], ProductRule] = (
            self._resolve_basis_products()
        )

    def _resolve_basis_products(
        self,
    ) -> dict[tuple[int, int, int, int], ProductRule]:
        """Pre-resolve all 16×16 basis products from ``hypercomplex-algebra``."""
        prod_map: dict[tuple[int, int, int, int], ProductRule] = {}
        d0, d1 = self.dims

        for i0 in range(d0):
            for i1 in range(d1):
                for j0 in range(d0):
                    for j1 in range(d1):
                        res = multiply_tensor_expressions(
                            f"e[{i0},{i1}]", f"e[{j0},{j1}]", self.slots
                        )
                        if res == "0":
                            continue

                        sign = -1.0 if res.startswith("-") else 1.0
                        clean = res.lstrip("-")
                        if clean == "1":
                            k0, k1 = 0, 0
                        else:
                            idx_str = clean[clean.index("[") + 1 : clean.index("]")]
                            k0, k1 = map(int, idx_str.split(","))

                        prod_map[(i0, i1, j0, j1)] = (sign, k0, k1)

        return prod_map

    def mul(
        self,
        field_a: NDArray[np.float64],
        field_b: NDArray[np.float64],
    ) -> NDArray[np.float64]:
        """Multiply two Cl(1,3) spinor fields of shape ``(nx, 4, 4)``."""
        out = np.zeros_like(field_a)
        for (i0, i1, j0, j1), (sign, k0, k1) in self.prod_map.items():
            out[:, k0, k1] += sign * field_a[:, i0, i1] * field_b[:, j0, j1]
        return out

    def rhs(self, psi: NDArray[np.float64]) -> NDArray[np.float64]:
        """Evaluate Dirac time derivative: ∂_t ψ = -α¹ ∂_x ψ - m (e[0,1] ψ)."""
        dpsi_dx = (np.roll(psi, -1, axis=0) - np.roll(psi, 1, axis=0)) / (
            2.0 * self.dx
        )

        # Velocity operator α¹ = γ⁰ γ¹ = e[0,2] * e[1,3] = e[1,1] ((α¹)² = +1)
        alpha_1 = np.zeros_like(psi)
        alpha_1[:, 1, 1] = 1.0

        # Skew-symmetric mass generator e[0,1] ((e[0,1])² = -1)
        mass_gen = np.zeros_like(psi)
        mass_gen[:, 0, 1] = 1.0

        return -self.mul(alpha_1, dpsi_dx) - self.mass * self.mul(mass_gen, psi)


def verify_clifford_algebra(slots: SlotSpec) -> None:
    """Verify Cl(1,3) metric signature, anticommutators, and γ⁵ chirality."""
    gammas = ["e[0,2]", "e[1,3]", "e[2,3]", "e[3,3]"]
    squares = [multiply_tensor_expressions(g, g, slots) for g in gammas]

    print("=== Symbolic Cl(1,3) ≅ H ⊗ H_split Verification ===")
    print(f"Metric signature (γ^μ)²          : {squares}")

    # Verify off-diagonal anticommutators {γ^μ, γ^ν} = 0
    for i in range(4):
        for j in range(i + 1, 4):
            anti = multiply_tensor_expressions(
                f"{gammas[i]} + {gammas[j]}",
                f"{gammas[i]} + {gammas[j]}",
                slots,
            )
            print(f"(γ^{i} + γ^{j})²                     : {anti}")

    # Compute chiral pseudoscalar γ⁵ = γ⁰ γ¹ γ² γ³
    g01 = multiply_tensor_expressions(gammas[0], gammas[1], slots)
    g012 = multiply_tensor_expressions(g01, gammas[2], slots)
    gamma_5 = multiply_tensor_expressions(g012, gammas[3], slots)
    gamma_5_sq = multiply_tensor_expressions(gamma_5, gamma_5, slots)
    anti_g5_g0 = multiply_tensor_expressions(
        f"{gamma_5} + {gammas[0]}", f"{gamma_5} + {gammas[0]}", slots
    )
    print(f"Chiral γ⁵ = γ⁰γ¹γ²γ³             : {gamma_5}")
    print(f"(γ⁵)²                            : {gamma_5_sq}")
    print(f"(γ⁵ + γ⁰)² (anticommutator check): {anti_g5_g0}")
    print()


def run_simulation(
    nx: int = 200,
    dx: float = 0.05,
    dt: float = 0.02,
    steps: int = 150,
    mass: float = 0.5,
) -> tuple[float, float]:
    """Evolve a massive 1D Dirac spinor wave packet with RK4."""
    slots: SlotSpec = [("standard", None), ("split", 2)]
    verify_clifford_algebra(slots)

    x = np.linspace(0.0, nx * dx, nx, endpoint=False)
    solver = DiracSpacetimeGrid(slots=slots, dims=(4, 4), nx=nx, dx=dx, mass=mass)

    # Initialize spinor wave packet in commuting subalgebra span{e[0,0], e[0,1], e[1,0], e[1,1]}
    psi = np.zeros((nx, 4, 4), dtype=np.float64)
    envelope = np.exp(-((x - 3.0) ** 2) / 0.5)
    k0 = 2.0  # Carrier momentum
    psi[:, 0, 0] = envelope * np.cos(k0 * x)
    psi[:, 0, 1] = envelope * np.sin(k0 * x)

    initial_norm = float(np.sum(psi**2) * dx)

    for _ in range(steps):
        k1 = solver.rhs(psi)
        k2 = solver.rhs(psi + 0.5 * dt * k1)
        k3 = solver.rhs(psi + 0.5 * dt * k2)
        k4 = solver.rhs(psi + dt * k3)
        psi += (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)

    final_norm = float(np.sum(psi**2) * dx)

    print("=== RK4 Massive Dirac Wave Packet Diagnostics ===")
    print(f"Mass m / Grid / dt / steps       : {mass} / {nx} / {dt} / {steps}")
    print(f"Initial Spinor Probability Norm  : {initial_norm:.10f}")
    print(f"Final Spinor Probability Norm    : {final_norm:.10f}")
    print(
        f"Relative Norm Drift              : {abs(final_norm - initial_norm) / initial_norm:.2e}"
    )

    return initial_norm, final_norm


if __name__ == "__main__":
    run_simulation()
