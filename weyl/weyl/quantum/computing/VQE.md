
# Variational Quantum Eigensolver (VQE)

## Overview

The Variational Quantum Eigensolver is a hybrid quantum-classical algorithm for estimating the ground-state energy of a Hermitian Hamiltonian.

It combines a parameterized quantum state with a classical optimization procedure.

## Mathematical Foundation

For a Hamiltonian H and a normalized trial state:

\[
|\psi(\theta)\rangle
\]

the energy expectation value is:

\[
E(\theta)=
\langle\psi(\theta)|H|\psi(\theta)\rangle
\]

The variational principle guarantees:

\[
E(\theta)\geq E_0
\]

where E0 is the exact ground-state energy.

The optimizer searches for parameters that minimize the expectation value.

## Ansatz

The initial implementation uses a hardware-efficient ansatz consisting of:

- Parameterized Ry rotations.
- Parameterized Rz rotations.
- A nearest-neighbor CNOT chain.

Each layer applies rotations to every qubit, followed by entangling gates.

## Optimization

The implementation uses:

- Central finite-difference gradients.
- Adam parameter updates.
- A configurable learning rate.
- A maximum iteration count.
- A gradient-norm convergence threshold.

The optimizer uses NumPy only and does not require SciPy.

## Public Functions

- `hardware_efficient_ansatz(parameters, number_of_qubits)`
- `calculate_energy(hamiltonian, state)`
- `vqe_energy(hamiltonian, parameters)`
- `exact_ground_state_energy(hamiltonian)`
- `run_vqe(hamiltonian, layers=2, max_iterations=500, ...)`

## Example

```python
import numpy as np
from weyl.quantum.computing.vqe import run_vqe

# Pauli-Z Hamiltonian.
hamiltonian = np.array([
    [1.0, 0.0],
    [0.0, -1.0],
])

result = run_vqe(
    hamiltonian,
    layers=1,
    max_iterations=500,
    learning_rate=0.05,
    seed=42,
)

print("VQE energy:", result["energy"])
print("Exact energy:", result["exact_energy"])
print("Absolute error:", result["energy_error"])
```

## Validation Strategy

The test suite checks:

1. State normalization.
2. Hamiltonian validation.
3. Expectation-value calculations.
4. Exact eigenvalue comparison.
5. One-qubit ground-state estimation.
6. Two-qubit ground-state estimation.
7. Optimizer output and input validation.

## Limitations

This is a dense statevector implementation intended for small systems.

- Statevector memory grows exponentially with qubit count.
- Dense Hamiltonian storage grows quadratically with Hilbert-space dimension.
- Finite-difference gradients require multiple energy evaluations.
- The ansatz may not represent the exact ground state at a given depth.
- Optimization can converge to local minima.
- The exact ground-state energy is calculated for validation; it is not used to guide optimization.

The current implementation is a classical simulation of VQE, not execution on quantum hardware.

## Scientific Scope

This implementation provides a foundation for variational quantum algorithms and future extensions such as:

- More expressive ansätze.
- Pauli-sum Hamiltonians.
- Parameter-shift gradients.
- QAOA.
- Hardware-aware circuit execution.
- Shot-based expectation-value estimation.
