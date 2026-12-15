
# Multi-Qubit Quantum State Tomography

## 1. Overview

Weyl implements multi-qubit quantum state tomography using local measurements in the Pauli X, Y and Z bases.

The module supports:
- Pure multi-qubit states
- Mixed-state density matrices
- Entangled quantum states
- Bell-state reconstruction
- GHZ-state reconstruction
- Simulated measurement statistics
- Pauli expectation-value reconstruction

The reconstruction method is linear inversion.

## 2. Mathematical Foundation

### 2.1 Multi-qubit density matrices

An n-qubit state vector has dimension 2^n.

For a pure state:

rho = |psi><psi|

A valid density matrix satisfies:

1. Hermiticity: rho = rho†
2. Positive semidefiniteness
3. Unit trace: Tr(rho) = 1

### 2.2 Tensor-product Pauli operators

The single-qubit Pauli operators are:

X = [[0, 1], [1, 0]]

Y = [[0, -i], [i, 0]]

Z = [[1, 0], [0, -1]]

I = [[1, 0], [0, 1]]

An n-qubit Pauli operator is constructed using tensor products.

For example:

XZ = X tensor Z

### 2.3 Pauli expansion

An n-qubit density matrix can be expanded as:

rho = (1 / 2^n) sum_P <P> P

Here:
- P represents every n-qubit Pauli string.
- <P> is its expectation value.
- The identity-string expectation is one.

There are 4^n Pauli strings in total.

### 2.4 Measurement settings

The simulator uses local X, Y and Z measurements.

The number of measurement settings is:

3^n

For two qubits, the settings are:

XX, XY, XZ, YX, YY, YZ, ZX, ZY, ZZ

For three qubits, there are 27 settings.

Identity positions in a Pauli string are obtained by marginalizing the corresponding measurement outcomes.

## 3. Implemented Functions

### validate_multi_qubit_density_matrix()

Validates the dimensions, finite values, Hermiticity, trace and positive semidefiniteness of a multi-qubit density matrix.

### create_multi_qubit_density_matrix()

Creates a pure-state density matrix from a normalized state vector whose dimension is a power of two.

### multi_qubit_pauli_operator()

Constructs tensor-product Pauli operators.

Example:

```python
multi_qubit_pauli_operator("XZ")
```

### multi_qubit_pauli_expectation()

Calculates the expectation value of a Pauli string:

<P> = Tr(rho P)

### generate_measurement_settings()

Generates all 3^n local Pauli measurement settings.

### simulate_multi_qubit_measurements()

Simulates repeated measurements in every generated setting.

Each outcome contains one +1 or -1 result per qubit.

### calculate_multi_qubit_measurement_statistics()

Calculates outcome frequencies, shot counts and individual-qubit mean outcomes.

### reconstruct_multi_qubit_density_matrix()

Reconstructs a density matrix from all 4^n Pauli expectation values.

### reconstruct_multi_qubit_from_measurements()

Combines measurement statistics, expectation estimation and density-matrix reconstruction.

## 4. Bell-State Experiment

The Bell state is:

|Phi+> = (|00> + |11>) / sqrt(2)

Its density matrix is:

rho = 1/2 [
 [1, 0, 0, 1],
 [0, 0, 0, 0],
 [0, 0, 0, 0],
 [1, 0, 0, 1]
]

Expected correlations:

- XX = +1
- YY = -1
- ZZ = +1

A simulation using 10,000 shots per setting produced:

- XX = +1
- YY = -1
- ZZ = +1
- Frobenius reconstruction error = 0.0157642

The small reconstruction error is consistent with finite-shot statistical fluctuations.

The reconstructed matrix also contained a small negative eigenvalue-related physicality deviation, illustrating a limitation of unconstrained linear inversion.

## 5. GHZ-State Experiment

The three-qubit GHZ state is:

|GHZ> = (|000> + |111>) / sqrt(2)

Expected correlations include:

- XXX = +1
- ZZI = +1
- ZZZ = 0

The automated test suite includes a GHZ-state reconstruction experiment.

## 6. Testing

Tests are located in:

tests/test_multi_qubit_tomography.py

Coverage includes:

- Density-matrix validation
- Pure-state construction
- Tensor-product Pauli operators
- Pauli expectation values
- Measurement-setting generation
- Measurement simulation
- Measurement statistics
- Bell-state reconstruction
- GHZ-state reconstruction
- Invalid-input handling

## 7. Computational Complexity

For n qubits:

- Density-matrix dimension: 2^n by 2^n
- Number of Pauli strings: 4^n
- Number of local measurement settings: 3^n

Full tomography becomes expensive as the number of qubits increases.

This implementation is intended for small systems, educational experiments and numerical validation.

## 8. Limitations

1. Full Pauli tomography only.
2. Ideal measurement simulation.
3. No hardware integration.
4. No measurement-noise correction.
5. No maximum-likelihood estimation.
6. No compressed-sensing reconstruction.
7. No uncertainty intervals.
8. Linear inversion does not guarantee a positive-semidefinite reconstructed matrix.

## 9. Future Extensions

Potential extensions include:

- Maximum-likelihood quantum-state reconstruction
- Measurement noise and detector calibration
- Statistical uncertainty estimation
- More efficient tomography protocols
- Experimental data ingestion
- Larger-scale quantum-state reconstruction

## 10. Scientific Scope

This implementation demonstrates multi-qubit quantum-state reconstruction using ideal simulated measurements.

The Bell and GHZ experiments provide numerical validation of the implementation. They do not constitute experimental hardware validation.
