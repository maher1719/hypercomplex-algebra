from hypercomplex_algebra import (
    ExpressionMultiplier,
    multiply_dual_expressions,
    multiply_dual_split_expressions,
    multiply_expressions,
    multiply_many_expressions,
    multiply_split_expressions,
    multiply_tensor_expressions,
)


def showcase_all_algebras() -> None:
    print("=== 1. OCTONIONS & SEDENION ZERO DIVISORS (Standard) ===")
    # Non-associativity: (e1 * e2) * e4 vs e1 * (e2 * e4)
    left_assoc = multiply_expressions(multiply_expressions("e1", "e2"), "e4")
    right_assoc = multiply_expressions("e1", multiply_expressions("e2", "e4"))
    print(f"(e1 * e2) * e4 = {left_assoc}  |  e1 * (e2 * e4) = {right_assoc}")

    # Classic 16D Sedenion zero-divisor pair: (e3 + e10) * (e6 - e15) = 0
    zd_prod = multiply_expressions("e3 + e10", "e6 - e15")
    print(f"Sedenion Zero Divisor (e3 + e10)*(e6 - e15) = {zd_prod}\n")

    print("=== 2. DUAL ALGEBRAS: AUTO-DIFF & 3 CONJUGATE MODES ===")
    # Dual automatic differentiation: f(x) = x^3 + 2x at x = 3 -> f(3)=33, f'(3)=3(9)+2=29
    x_dual = "3 + eps"
    x2 = multiply_dual_expressions(x_dual, x_dual)
    x3 = multiply_dual_expressions(x2, x_dual)
    fx = multiply_dual_expressions("1", f"{x3} + 6 + 2eps")
    print(f"Dual Auto-Diff f(3 + eps) for x^3 + 2x = {fx}  (expected: 33 + 29eps)")

    m_dual = ExpressionMultiplier(kind="dual")
    w = "3 + 2e1 + eps + 4eps_e2"
    print(f"Original W              : {w}")
    print(f"Hypercomplex Conj (W*)  : {m_dual.conjugate(w, mode='hypercomplex')}")
    print(f"Dual Conj (W_bar)       : {m_dual.conjugate(w, mode='dual')}")
    print(f"Total Conj (W_dagger)   : {m_dual.conjugate(w, mode='total')}")
    w_inv = m_dual.inverse(w)
    print(f"W * W^-1 check          : {m_dual.multiply(w, w_inv)}\n")

    print("=== 3. SPLIT & DUAL-SPLIT: LIGHTLIKE NULL VECTORS & NEGATIVE NORMS ===")
    m_split = ExpressionMultiplier(kind="split", dim=2)
    # Spacelike/timelike vector with negative norm: N(1 + 2e2) = 1^2 - 2^2 = -3
    v_neg = "1 + 2e2"
    print(f"Split norm N(1 + 2e2)   : {m_split.norm(v_neg)}")
    v_inv = m_split.inverse(v_neg)
    print(f"(1 + 2e2) * inverse     : {m_split.multiply(v_neg, v_inv)}")

    # Lightlike null vector (zero divisor): N(1 + e2) = 1^2 - 1^2 = 0
    try:
        m_split.inverse("1 + e2")
    except ZeroDivisionError as exc:
        print(f"Null vector inverse guard caught ZeroDivisionError: {exc}")

    # Dual-split screw operator: (e2 + eps_e1)^2 in dim=2
    ds_sq = multiply_dual_split_expressions("e2 + eps_e1", "e2 + eps_e1", dim=2)
    print(f"Dual-split (e2 + eps_e1)^2 (dim=2): {ds_sq}\n")

    print("=== 4. DIXON'S STANDARD MODEL TENSOR ALGEBRA: C ⊗ H ⊗ O ===")
    # 3-slot tensor product: Complex (slot 0) ⊗ Quaternion (slot 1) ⊗ Octonion (slot 2)
    dixon_slots = [("standard", None), ("standard", None), ("standard", None)]
    t_prod = multiply_tensor_expressions("e[1,2,4]", "e[1,3,5]", dixon_slots)
    print(f"Dixon Algebra e[1,2,4] * e[1,3,5] = {t_prod}")

    # Dirac Spacetime Algebra Cl(1,3) ≅ H ⊗ H_split
    dirac_slots = [("standard", None), ("split", 2)]
    gamma_0 = "e[0,2]"  # e[0,2]^2 = +1 (timelike gamma^0)
    gamma_1 = "e[1,2]"  # e[1,2]^2 = (-1)*(+1) = -1 (spacelike gamma^1)
    print(f"Dirac (gamma^0)^2 = {multiply_tensor_expressions(gamma_0, gamma_0, dirac_slots)}")
    print(f"Dirac (gamma^1)^2 = {multiply_tensor_expressions(gamma_1, gamma_1, dirac_slots)}")
    anticomm = multiply_tensor_expressions(
        f"{gamma_0} + {gamma_1}", f"{gamma_0} + {gamma_1}", dirac_slots
    )
    print(f"Dirac (gamma^0 + gamma^1)^2 = {anticomm}  (expected: 0 -> anticommutator = 0!)")


if __name__ == "__main__":
    showcase_all_algebras()
