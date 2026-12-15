
# Quantum Annealing

## Overview

Quantum annealing is an optimization approach based on the evolution of
a quantum system from an initial Hamiltonian to a problem Hamiltonian.

This Weyl module implements an idealized statevector simulation for the
Max-Cut problem.

It does not simulate a commercial quantum annealing device.

## Mathematical model

The time-dependent Hamiltonian is

H(s) = A(s) H_B + B(s) H_P

where s = t / T.

The linear schedule is

A(s) = 1 - s
B(s) = s

The initial mixer Hamiltonian is

H_B = -sum_i X_i

Its ground state is

|+> tensor n.

For Max-Cut, the problem Hamiltonian is

H_P = -1/2 sum_(i,j) in E (I - Z_i Z_j).

Its lowest energy corresponds to a maximum cut.

## Time evolution

The state evolves according to

i hbar d|psi(t)>/dt = H(t)|psi(t)>.

The implementation sets hbar = 1.

The continuous evolution is approximated by dividing the total
annealing duration into time steps. At each step, the Hamiltonian is
evaluated at the interval midpoint and its exponential is applied
using Hermitian eigendecomposition.

This is a piecewise-constant midpoint approximation.

## Implemented features

- Graph validation.
- Exact classical Max-Cut reference solver.
- Linear annealing schedule.
- Mixer Hamiltonian construction.
- Problem Hamiltonian construction.
- Full time-dependent Hamiltonian construction.
- Initial ground-state preparation.
- Numerical state evolution.
- Final measurement probabilities.
- Expected cut value.
- Probability of measuring an optimal cut.
- Reproducible sampling with a random seed.

## Example

```python
from weyl.quantum.computing.quantum_annealing import (
    run_quantum_annealing,
)

edges = [
    (0, 1),
    (1, 2),
    (2, 0),
]

result = run_quantum_annealing(
    number_of_qubits=3,
    edges=edges,
    total_time=10.0,
    time_steps=200,
    shots=1000,
    seed=42,
)

print("Expected cut:", result["expected_cut"])
print("Exact cut:", result["exact_cut"])
print("Optimal probability:", result["optimal_probability"])
print("Best sampled bitstring:", result["best_sample"])
print("Best sampled cut:", result["best_sample_cut"])
```

## Validation

The module should be validated using:

1. Known small Max-Cut instances.
2. Hermiticity of mixer and problem Hamiltonians.
3. Correct schedule endpoints.
4. Initial-state normalization.
5. State norm conservation.
6. Probability normalization.
7. Agreement between the problem Hamiltonian ground energy
   and the negative exact Max-Cut value.
8. Reproducible seeded sampling.
9. Full project regression tests.

## Limitations

- Dense Hamiltonian matrices require exponential memory.
- Exact eigendecomposition is computationally expensive.
- Exact classical Max-Cut enumeration is only practical for small graphs.
- The linear schedule is not necessarily optimal.
- Finite-time evolution may not reach the ground state.
- The midpoint method introduces numerical discretization error.
- No environmental decoherence or hardware noise is included.
- No quantum advantage is claimed.

## Interpretation

A successful annealing simulation produces a final probability
distribution over candidate solutions.

The optimal-cut probability measures the total probability of
measuring any optimal partition.

A finite-time simulation is not guaranteed to reach an optimal solution.
Results should be compared with exact classical solutions for small
instances and checked for convergence as the time step is refined.

