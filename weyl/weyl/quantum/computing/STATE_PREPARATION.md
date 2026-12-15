# Quantum State Preparation

## Overview

Weyl Computation provides quantum state preparation functionality for constructing arbitrary normalized pure quantum states from the computational-basis reference state.

For an \(n\)-qubit system, the reference state is:

\[
|0\rangle^{\otimes n}
\]

The objective is to construct a unitary operator \(U\) such that:

\[
U|0\rangle^{\otimes n}=|\psi\rangle
\]

where the target state is:

\[
|\psi\rangle=\sum_{k=0}^{2^n-1}a_k|k\rangle
\]

and:

\[
\sum_{k=0}^{2^n-1}|a_k|^2=1
\]

## Implemented functionality

The module `state_preparation.py` provides:

| Function | Description |
|---|---|
| `validate_target_state` | Validates target-state dimensions, amplitudes, and normalization |
| `prepare_single_qubit_state` | Constructs a normalized single-qubit state |
| `build_state_preparation_unitary` | Constructs a unitary mapping the reference state to the target |
| `build_state_preparation_circuit` | Creates a quantum circuit representing state preparation |
| `simulate_state_preparation` | Simulates preparation and calculates fidelity |
| `sample_prepared_state` | Samples computational-basis measurement outcomes |

## Unitary construction

The preparation unitary is constructed using QR decomposition.

The target state is placed in the first column of an initial matrix. QR decomposition then produces an orthonormal basis.

The resulting unitary satisfies:

\[
U^\dagger U=I
\]

and:

\[
U[:,0]=|\psi\rangle
\]

Consequently:

\[
U|0\rangle^{\otimes n}=|\psi\rangle
\]

up to floating-point numerical precision.

## Fidelity

Preparation accuracy is evaluated using:

\[
F=|\langle\psi|\phi\rangle|^2
\]

where \(|\psi\rangle\) is the target state and \(|\phi\rangle\) is the simulated prepared state.

A fidelity of 1 indicates exact agreement up to global phase.

## Measurement sampling

The computational-basis probability distribution is:

\[
P(k)=|a_k|^2
\]

The sampling function uses these probabilities to generate measurement outcomes.

A random seed can be provided to reproduce experiments.

## Example

```python
import numpy as np

from weyl.quantum.computing import (
    simulate_state_preparation,
    sample_prepared_state,
)

target = np.array([1, 0, 0, 1], dtype=complex) / np.sqrt(2)

result = simulate_state_preparation(target)

print("Prepared state:", result["prepared_state"])
print("Fidelity:", result["fidelity"])

measurements = sample_prepared_state(
    target,
    shots=10000,
    seed=42,
)

print("Measurement counts:", measurements["counts"])
```

This example prepares a two-qubit Bell state.

Its ideal computational-basis measurement probabilities are:

\[
P(00)=\frac12,\qquad P(11)=\frac12
\]

with zero probability for the other two outcomes.

## Validation

The implementation has been tested for:

- Computational-basis states.
- Bell states.
- Three-qubit GHZ states.
- Random normalized states from one to five qubits.
- Unitary normalization and first-column correctness.
- State fidelity.
- Measurement probability distributions.
- Reproducible sampling.
- Invalid dimensions, amplitudes, and shot counts.

## Limitations

The current implementation constructs a full-register unitary and represents it as a single multi-qubit operation.

This is an exact simulator-level construction, not an optimized hardware implementation.

For an \(n\)-qubit system, the unitary matrix has dimension \(2^n\times 2^n\), requiring memory proportional to \(4^n\).

Future hardware-oriented work may introduce decompositions into elementary gates, connectivity-aware synthesis, and hardware-specific compilation.

## Scope

This module handles pure-state preparation. Mixed-state preparation, noisy preparation, and hardware-efficient state synthesis are separate concerns.

**Status:** Implementation, targeted testing, manual numerical validation, and public API integration completed. Full project regression validation remains the final completion step.