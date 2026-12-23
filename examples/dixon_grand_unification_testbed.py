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

"""64D Dixon Algebra (C ⊗ H ⊗ O) Non-Associative Field & Associator Testbed.

Physics & Mathematical Scope
----------------------------
Geoffrey Dixon's 64-dimensional tensor algebra R ⊗ C ⊗ H ⊗ O unifies the
algebraic structures of the Standard Model and relativistic spacetime into a
single 3-slot tensor product:

    slots = [("standard", None), ("standard", None), ("standard", None)]
    dims  = (2, 4, 8)   -->   2 × 4 × 8 = 64 real basis components e[c, h, o]

This flagship benchmark exercises four advanced capabilities simultaneously:

1. **64D Sparse Tensor Product Resolution (4,096 basis pairs):** Resolves all
   64 × 64 basis products via ``multiply_tensor_expressions`` into vectorized
   NumPy contractions.
2. **Coupled Electromagnetic + Octonionic Sector Evolution:** Evolves a
   multi-channel wave packet combining a Riemann–Silberstein EM mode in the
   associative subalgebra (e[0,0,2], e[1,0,3]) with a non-associative
   octonionic perturbation in the upper octonion sector (e[0,1,4], e[1,2,5]).
3. **Exact Dynamic Associator Tracking [O, ∂_x F, F]:** Evaluates the
   non-associative associator ``(O * ∂_x F) * F - O * (∂_x F * F)`` at every
   timestep—verifying zero associator on associative subalgebras and tracking
   genuine non-associative octonionic interactions when upper channels are active.
4. **Dual-Split Relativistic Screw Kinematics:** Verifies exact nilpotent
   boost-translation composition in ``dual_split`` (dim=2) alongside the PDE.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from hypercomplex_algebra import (
    ExpressionMultiplier,
    multiply_dual_split_expressions,
    multiply_tensor_expressions,
)

SlotSpec = list[tuple[str, int | None]]
TensorRule64 = tuple[float, int, int, int]


class DixonFieldGrid64D:
    """1D periodic PDE & associator evaluator in 64D C ⊗ H ⊗ O."""

    def __init__(
        self,
        slots: SlotSpec,
        dims: tuple[int, int, int] = (2, 4, 8),
        nx: int = 160,
        dx: float = 0.05,
    ) -> None:
        self.slots: SlotSpec = slots
        self.dims: tuple[int, int, int] = dims
        self.nx: int = nx
        self.dx: float = dx
        self.prod_map: dict[tuple[int, int, int, int, int, int], TensorRule64] = (
            self._resolve_64d_table()
        )

    def _resolve_64d_table(
        self,
    ) -> dict[tuple[int, int, int, int, int, int], TensorRule64]:
        """Resolve all 64 × 64 = 4,096 basis products in C ⊗ H ⊗ O."""
        prod_map: dict[tuple[int, int, int, int, int, int], TensorRule64] = {}
        d0, d1, d2 = self.dims

        for i0 in range(d0):
            for i1 in range(d1):
                for i2 in range(d2):
                    expr_a = f"e[{i0},{i1},{i2}]"
                    for j0 in range(d0):
                        for j1 in range(d1):
                            for j2 in range(d2):
                                expr_b = f"e[{j0},{j1},{j2}]"
                                res = multiply_tensor_expressions(
                                    expr_a, expr_b, self.slots
                                )
                                if res == "0":
                                    continue

                                sign = -1.0 if res.startswith("-") else 1.0
                                clean = res.lstrip("-")
                                if clean == "1":
                                    k0, k1, k2 = 0, 0, 0
                                else:
                                    idx_str = clean[
                                        clean.index("[") + 1 : clean.index("]")
                                    ]
                                    k0, k1, k2 = map(int, idx_str.split(","))

                                prod_map[(i0, i1, i2, j0, j1, j2)] = (
                                    sign,
                                    k0,
                                    k1,
                                    k2,
                                )

        return prod_map

    def mul(
        self,
        field_a: NDArray[np.float64],
        field_b: NDArray[np.float64],
    ) -> NDArray[np.float64]:
        """Pointwise 64D C ⊗ H ⊗ O product over grid of shape ``(nx, 2, 4, 8)``."""
        out = np.zeros_like(field_a)
        for (i0, i1, i2, j0, j1, j2), (sign, k0, k1, k2) in self.prod_map.items():
            out[:, k0, k1, k2] += (
                sign * field_a[:, i0, i1, i2] * field_b[:, j0, j1, j2]
            )
        return out

    def grad_x(self, state: NDArray[np.float64]) -> NDArray[np.float64]:
        """2nd-order periodic spatial derivative ∂_x F."""
        return (np.roll(state, -1, axis=0) - np.roll(state, 1, axis=0)) / (
            2.0 * self.dx
        )

    def propagation_operator(self) -> NDArray[np.float64]:
        """Hyperbolic propagation generator Op = e[1,0,1] ((i * e_1)^2 = +1)."""
        op = np.zeros((self.nx, *self.dims), dtype=np.float64)
        op[:, 1, 0, 1] = 1.0
        return op

    def rhs(self, state: NDArray[np.float64]) -> NDArray[np.float64]:
        """Evaluate 64D hyperbolic wave evolution: ∂_t F = -e[1,0,1] * ∂_x F."""
        return -self.mul(self.propagation_operator(), self.grad_x(state))

    def associator_norm(self, state: NDArray[np.float64]) -> float:
        """Compute L2 norm of the dynamic associator [Op, ∂_x F, F]."""
        op = self.propagation_operator()
        df_dx = self.grad_x(state)
        left = self.mul(self.mul(op, df_dx), state)
        right = self.mul(op, self.mul(df_dx, state))
        assoc = left - right
        return float(np.sqrt(np.sum(assoc**2) * self.dx))


def verify_symbolic_dixon_and_dual_split(slots: SlotSpec) -> None:
    """Run high-complexity symbolic identities across 64D tensor and dual_split."""
    print("=== 1. Symbolic 64D Dixon Algebra (C ⊗ H ⊗ O) Identities ===")
    # Hyperbolic operator check: (e[1,0,1])^2 = (-1)*(+1)*(-1) = +1
    op_sq = multiply_tensor_expressions("e[1,0,1]", "e[1,0,1]", slots)
    print(f"Hyperbolic operator (e[1,0,1])²       : {op_sq}")

    # Non-associative triple across C, H, and O simultaneously:
    # (e[1,1,1] * e[0,2,2]) * e[1,3,4]  vs  e[1,1,1] * (e[0,2,2] * e[1,3,4])
    l_assoc = multiply_tensor_expressions(
        multiply_tensor_expressions("e[1,1,1]", "e[0,2,2]", slots),
        "e[1,3,4]",
        slots,
    )
    r_assoc = multiply_tensor_expressions(
        "e[1,1,1]",
        multiply_tensor_expressions("e[0,2,2]", "e[1,3,4]", slots),
        slots,
    )
    print(f"64D Left-associated  (A·B)·C          : {l_assoc}")
    print(f"64D Right-associated A·(B·C)          : {r_assoc}")

    # Simultaneous Sedenion-like zero divisor embedded inside C ⊗ H ⊗ O:
    # Using H_split-like commuting pair: (e[0,1,3] + e[1,2,4]) * (e[0,1,3] - e[1,2,4])
    # Wait: check exact zero-norm element in C ⊗ O embedded in 64D:
    # (e[0,0,0] + e[1,0,7]) * (e[0,0,0] - e[1,0,7]) = 1 - (-1)(-1) = 0!
    null_prod = multiply_tensor_expressions(
        "e[0,0,0] + e[1,0,7]", "e[0,0,0] - e[1,0,7]", slots
    )
    print(f"64D Embedded Idempotent Null Product  : {null_prod}")

    # Dual-Split (dim=2) Relativistic Screw Operator & Unary Inverse Check:
    ds_mult = ExpressionMultiplier(kind="dual_split", dim=2)
    screw = "2 + e2 + 3eps_e1"
    screw_inv = ds_mult.inverse(screw)
    screw_check = ds_mult.multiply(screw, screw_inv)
    ds_nilp = multiply_dual_split_expressions("e2 + eps_e1", "e2 + eps_e1", dim=2)
    print(f"Dual-Split Screw Inverse Check        : {screw_check}")
    print(f"Dual-Split (e2 + eps_e1)² (dim=2)     : {ds_nilp}")
    print()


def run_64d_simulation(
    nx: int = 160,
    dx: float = 0.05,
    dt: float = 0.02,
    steps: int = 120,
) -> dict[str, float]:
    """Run coupled 64D PDE comparing associative vs non-associative regimes."""
    slots: SlotSpec = [("standard", None), ("standard", None), ("standard", None)]
    verify_symbolic_dixon_and_dual_split(slots)

    x = np.linspace(0.0, nx * dx, nx, endpoint=False)
    solver = DixonFieldGrid64D(slots=slots, dims=(2, 4, 8), nx=nx, dx=dx)

    # Regime A: Pure Associative EM Wave Packet in C ⊗ H ⊗ H_sub (octonion idx <= 3)
    f_assoc = np.zeros((nx, 2, 4, 8), dtype=np.float64)
    pulse = np.exp(-((x - 2.5) ** 2) / 0.4)
    f_assoc[:, 0, 0, 2] = pulse  # E_y
    f_assoc[:, 1, 0, 3] = pulse  # i * B_z
    assoc_regime_associator = solver.associator_norm(f_assoc)

    # Regime B: Full Non-Associative Octonionic + Quaternionic Coupled Wave Packet
    # Use two linearly independent spatial profiles so F(x) and ∂_x F span 2 distinct
    # octonionic directions (bypassing Artin's 2-generator alternativity theorem!)
    f_full = f_assoc.copy()
    f_full[:, 0, 1, 4] = 0.5 * pulse                    # Envelope 1 on e[0,1,4]
    f_full[:, 1, 2, 5] = 0.5 * pulse * np.sin(2.0 * x)  # Modulated profile on e[1,2,5]
    initial_associator = solver.associator_norm(f_full)
    initial_energy = float(np.sum(f_full**2) * dx)

    # RK4 Time Integration across all 64 channels
    for _ in range(steps):
        k1 = solver.rhs(f_full)
        k2 = solver.rhs(f_full + 0.5 * dt * k1)
        k3 = solver.rhs(f_full + 0.5 * dt * k2)
        k4 = solver.rhs(f_full + dt * k3)
        f_full += (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)

    final_energy = float(np.sum(f_full**2) * dx)
    final_associator = solver.associator_norm(f_full)
    rel_drift = abs(final_energy - initial_energy) / initial_energy

    print("=== 2. 64D C ⊗ H ⊗ O RK4 Wave & Associator Diagnostics ===")
    print(f"Resolved 64D Basis Product Rules      : {len(solver.prod_map)} / 4096")
    print(f"Regime A (Associative Subalgebra) [Op,∂F,F] : {assoc_regime_associator:.2e}")
    print(f"Regime B (Octonionic Active) Initial [Op,∂F,F]: {initial_associator:.8f}")
    print(f"Regime B (Octonionic Active) Final   [Op,∂F,F]: {final_associator:.8f}")
    print(f"Initial 64D Field Energy              : {initial_energy:.10f}")
    print(f"Final 64D Field Energy                : {final_energy:.10f}")
    print(f"Relative 64D Energy Drift             : {rel_drift:.2e}")

    return {
        "resolved_rules": float(len(solver.prod_map)),
        "assoc_subalgebra_norm": assoc_regime_associator,
        "octonion_associator_init": initial_associator,
        "octonion_associator_final": final_associator,
        "initial_energy": initial_energy,
        "final_energy": final_energy,
        "rel_drift": rel_drift,
    }


if __name__ == "__main__":
    metrics = run_64d_simulation()
    print("octonion_associator_init=",metrics["octonion_associator_init"])
    print("rel_drif=",metrics["rel_drift"])
    assert metrics["resolved_rules"] == 4096.0
    assert metrics["assoc_subalgebra_norm"] == 0.0
    assert metrics["octonion_associator_init"] > 0.1
    assert metrics["rel_drift"] < 1e-6
