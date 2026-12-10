# num-kit

Numerical computing for the estate: linear algebra and numerics with
property-tested accuracy bounds, independent oracles, and no-panic
decomposition failure modes.

| Crate | Purpose |
|-------|---------|
| `num-linalg` | Gaussian elimination with partial pivoting (solve/inverse/determinant), Cholesky for SPD systems, Householder QR + least squares, symmetric Jacobi eigen |

Accuracy claims are property-tested: residual bounds stated in the
docs, oracles are independent formulations (Cramer's rule,
reconstruction). L0 leaf, no_std + libm.
