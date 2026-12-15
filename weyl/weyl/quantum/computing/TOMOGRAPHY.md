
# Quantum State Tomography

## 1. Overview

Weyl implements single-qubit quantum state tomography using measurements in the three Pauli bases:

- X basis
- Y basis
- Z basis

Quantum state tomography reconstructs a density matrix from measurement statistics.

The current implementation supports ideal simulated measurements and linear-inversion reconstruction.

## 2. Mathematical Foundation

### 2.1 Density matrices

A pure quantum state |psi> is represented by:

rho = |psi><psi|

A valid density matrix satisfies:

1. Hermiticity: rho = rho†
2. Positive semidefiniteness: all eigenvalues are non-negative
3. Unit trace: Tr(rho) = 1

Density matrices can represent both pure and mixed quantum states.

### 2.2 Pauli operators

The Pauli operators are:

X = [[0, 1], [1, 0]]

Y = [[0, -i], [i, 0]]

Z = [[1, 0], [0, -1]]

### 2.3 Expectation values

For an observable P, the expectation value is:

<P> = Tr(rho P)

The measurement outcomes for Pauli operators are +1 and -1.

### 2.4 Measurement probabilities

For a Pauli measurement with expectation value <P>:

P(+1) = (1 + <P>) / 2

P(-1) = (1 - <P>) / 2

The simulator samples these probabilities using a NumPy random number generator.

### 2.5 Density-matrix reconstruction

A single-qubit density matrix can be reconstructed using:

rho = 1/2 (I + <X>X + <Y>Y + <Z>Z)

This is a linear-inversion reconstruction method.

## 3. Module Functions

### validate_density_matrix(density_matrix)

Checks whether a matrix satisfies the physical requirements of a single-qubit density matrix.

### create_density_matrix(state_vector)

Constructs a pure-state density matrix from a normalized two-component state vector.

### pauli_expectation(density_matrix, basis)

Calculates the expectation value of X, Y, or Z.

### simulate_pauli_measurements(density_matrix, shots=1000, seed=None)

Simulates repeated measurements in all three Pauli bases.

Returns measurement outcomes of +1 and -1.

### calculate_measurement_statistics(measurement_results)

Calculates:

- Number of measurement shots
- Positive outcome count
- Negative outcome count
- Outcome probabilities
- Estimated expectation values

### reconstruct_density_matrix(expectation_values)

Reconstructs a density matrix from three Pauli expectation values.

### reconstruct_from_measurements(measurement_results)

Combines measurement statistics and linear-inversion reconstruction.

## 4. Example

```python
import numpy as np

from weyl.quantum.computing import (
    create_density_matrix,
    simulate_pauli_measurements,
    reconstruct_from_measurements,
)

state = np.array([1, 1], dtype=complex) / np.sqrt(2)

original_density_matrix = create_density_matrix(state)

measurements = simulate_pauli_measurements(
    original_density_matrix,
    shots=10000,
    seed=42
)

result = reconstruct_from_measurements(measurements)

print("Original:")
print(original_density_matrix)

print("Reconstructed:")
print(result["density_matrix"])

print("Expectation values:")
print(result["expectation_values"])
```

## 5. Numerical Validation

The initial numerical experiment used the |+> state:

|+> = (|0> + |1>) / sqrt(2)

Its expected density matrix is:

rho = [[0.5, 0.5], [0.5, 0.5]]

Expected Pauli expectation values:

- X = 1
- Y = 0
- Z = 0

A simulation with 10,000 shots produced:

- X = 1.0000
- Y = 0.0052
- Z = -0.0076

The reconstructed matrix was close to the analytical density matrix.

The small deviations are consistent with finite-shot statistical fluctuations.

## 6. Testing

Automated tests are located in:

tests/test_tomography.py

The tests cover:

- Density-matrix validation
- Pure-state density-matrix construction
- Pauli expectation values
- Measurement simulation
- Reproducibility with random seeds
- Measurement statistics
- Density-matrix reconstruction
- End-to-end tomography

## 7. Limitations

The current implementation has the following limitations:

1. Single-qubit tomography only.
2. Ideal measurement simulation.
3. No detector calibration or measurement noise correction.
4. No maximum-likelihood reconstruction.
5. Finite-shot linear inversion can produce a non-positive-semidefinite estimate.
6. No uncertainty intervals or confidence estimates.
7. No experimental hardware integration.

A reconstructed matrix from finite-shot measurements is not guaranteed to be a physically valid density matrix. Physicality-constrained reconstruction is a planned extension.

## 8. Future Development

Planned extensions include:

- Multi-qubit tomography
- Noisy measurement models
- Maximum-likelihood estimation
- Statistical uncertainty analysis
- Experimental measurement data support

## 9. Scientific Scope

This module is an educational and computational implementation of single-qubit quantum state tomography.

Its numerical experiments demonstrate the reconstruction procedure under ideal simulated measurement conditions. They do not constitute experimental hardware validation.
