# AGENTS.md

The estate's numerical computing kit (ADR-0026's rigor discipline
applied to linear algebra and numerics).

## The contract
- **Numerical claims are property-tested**: every solver ships its
  residual/reconstruction bound as a proptest over generated systems,
  with the bound stated in the docs (no vague "approximately").
- **Oracle-first**: independent formulations (Cramer's rule, explicit
  reconstruction) differential-test the optimized algorithms. Never
  deleted.
- **Singularity is a value, not a panic**: decompositions return
  Option/Result with the failure mode documented.
- L0 leaf: zero estate dependencies. no_std + libm, tier-A lints, no
  unsafe.
- A2 absorb targets are recorded in engineering-standards
  docs/ROADMAP.md (Part 5 ledger), e.g. plychart's 4x Gaussian
  elimination.
