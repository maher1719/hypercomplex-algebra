# Computational Physics & Symbolic Algebra Examples

This directory contains self-contained, verified demonstrations showing how **`hypercomplex-algebra`** and **`hypercomplex-engine`** solve symbolic identities and partial differential equations in theoretical physics using native tensor products, split algebras, and dual numbers—with no external matrix or Clifford libraries required.

## Summary of Examples

| Script | Algebra & Slots | Physics / Math Domain | Verified Benchmark |
| :--- | :--- | :--- | :--- |
| [`maxwell_riemann_silberstein.py`](maxwell_riemann_silberstein.py) | **Bioctonions** $\mathbb{C} \otimes \mathbb{O}$ (16D)<br>`[("standard", None), ("standard", None)]` | Relativistic Maxwell electrodynamics via the Riemann–Silberstein vector $\mathbf{F} = \mathbf{E} + i\mathbf{B}$ | Hyperbolic operator $(i e_1)^2 = +1$; RK4 energy conserved to **$1.54 \times 10^{-8}$** relative drift |
| [`dirac_spacetime_algebra.py`](dirac_spacetime_algebra.py) | **Spacetime Algebra** $Cl(1,3) \cong \mathbb{H} \otimes \mathbb{H}_{\text{split}}$ (16D)<br>`[("standard", None), ("split", 2)]` | Dirac $\gamma^\mu$ Clifford matrices, chiral $\gamma^5 = \gamma^0\gamma^1\gamma^2\gamma^3$, and massive 1D Dirac spinors | Minkowski signature $(+1, -1, -1, -1)$, $\{\gamma^\mu, \gamma^\nu\} = 0$; RK4 spinor norm conserved to **$2.11 \times 10^{-7}$** |
| [`standard_model_ideals.py`](standard_model_ideals.py) | **Bioctonions** $\mathbb{C} \otimes \mathbb{O}$ (16D)<br>`[("standard", None), ("standard", None)]` | Dixon / Furey minimal left ideals, primitive idempotents ($v^2 = v$), and fermionic ladder operators | Vacuum annihilation $\alpha_k v = 0$, Clifford CAR $\{\alpha_j, \alpha_k^\dagger\} = \delta_{jk}$, and all 8 fermion generation states |
| [`dixon_grand_unification_testbed.py`](dixon_grand_unification_testbed.py) | **Dixon Algebra** $\mathbb{C} \otimes \mathbb{H} \otimes \mathbb{O}$ (64D) + `dual_split`<br>`[("standard", None), ("standard", None), ("standard", None)]` | Coupled 64D non-associative PDE, Artin alternativity vs. dynamic associator $[\text{Op}, \partial_x F, F]$, and dual-split screws | All **4,096 / 4,096** basis products resolved; $0.00$ associator on associative subalgebras vs. active octonionic associator wave packet; **$3.31 \times 10^{-8}$** relative drift |

## Running the Examples & Tests

Each script can be executed directly from the repository root:

```bash
python examples/maxwell_riemann_silberstein.py
python examples/dirac_spacetime_algebra.py
python examples/standard_model_ideals.py
python examples/dixon_grand_unification_testbed.py
```

All four benchmarks are automatically verified in CI via pytest:

```bash
pytest tests/test_examples.py -v
```

Dependencies

• hypercomplex-algebra (and its core dependency hypercomplex-engine)
• numpy (used solely for spatial finite-difference grids and RK4 time-stepping)

