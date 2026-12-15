# Density Matrices

## Overview

Weyl Computation provides tools for representing and analyzing pure and mixed quantum states using density matrices.

A density matrix (or density operator) represents the quantum state of a system. It supports both pure-state descriptions and statistical mixtures, making it useful for quantum mechanics, quantum information, and open quantum systems.

## Mathematical Background

### 1. Pure states

For a normalized state vector \(|\psi\rangle\), the density matrix is

\[
\rho = |\psi\rangle\langle\psi|
\]

A pure-state density matrix has the properties:

- Hermitian: \(\rho^\dagger = \rho\)
- Unit trace: \(\operatorname{Tr}(\rho)=1\)
- Positive semidefinite
- Purity: \(\operatorname{Tr}(\rho^2)=1\)

### 2. Mixed states

A statistical ensemble of normalized states \(|\psi_i\rangle\), occurring with probabilities \(p_i\), is represented by

\[
\rho = \sum_i p_i |\psi_i\rangle\langle\psi_i|
\]

where

\[
p_i \geq 0,\qquad \sum_i p_i=1
\]

A mixed state has purity strictly below one:

\[
\operatorname{Tr}(\rho^2)<1
\]

### 3. Purity

Purity measures how close a density matrix is to representing a pure state:

\[
\gamma = \operatorname{Tr}(\rho^2)
\]

For a valid density matrix in a finite-dimensional Hilbert space:

\[
\frac{1}{d}\leq\gamma\leq 1
\]

where \(d\) is the Hilbert-space dimension.

The maximally mixed state has

\[
\rho = \frac{I}{d},\qquad \gamma=\frac{1}{d}
\]

## Python API

The following functions are publicly available from `weyl.quantum`.

### `density_matrix_from_state(state)`

Constructs a density matrix from a normalized pure-state vector.

```python
import numpy as np
from weyl.quantum import density_matrix_from_state

state = np.array([1, 0], dtype=complex)
rho = density_matrix_from_state(state)

print(rho)
```

The function rejects empty, non-one-dimensional, non-finite, and unnormalized state vectors.

### `density_matrix_from_ensemble(states, probabilities)`

Constructs a density matrix from a statistical ensemble.

```python
import numpy as np
from weyl.quantum import density_matrix_from_ensemble

zero = np.array([1, 0], dtype=complex)
one = np.array([0, 1], dtype=complex)

rho = density_matrix_from_ensemble(
    [zero, one],
    [0.5, 0.5]
)

print(rho)
```

The states must be normalized and have equal dimensions. Probabilities must be finite, nonnegative, and sum to one.

### `validate_density_matrix(density_matrix, tolerance=1e-10)`

Checks whether a matrix satisfies the physical density-matrix conditions:

1. It is square and nonempty.
2. All entries are finite.
3. It is Hermitian.
4. Its trace is one.
5. It is positive semidefinite within the specified numerical tolerance.

Returns `True` for a valid matrix and `False` otherwise.

### `density_matrix_eigenvalues(density_matrix, tolerance=1e-10)`

Returns the eigenvalues of a valid density matrix in ascending order.

Invalid density matrices raise `ValueError`.

### `calculate_purity(density_matrix, tolerance=1e-10)`

Calculates

\[
\gamma = \operatorname{Tr}(\rho^2)
\]

The input must be a valid density matrix.

### `is_pure_density_matrix(density_matrix, tolerance=1e-10)`

Returns `True` when the valid density matrix has purity numerically equal to one.

### `is_mixed_density_matrix(density_matrix, tolerance=1e-10)`

Returns `True` when the valid density matrix has purity below one by more than the specified tolerance.

Invalid density matrices return `False` from both classification functions.

## Complete Example

```python
import numpy as np

from weyl.quantum import (
    density_matrix_from_state,
    density_matrix_from_ensemble,
    validate_density_matrix,
    density_matrix_eigenvalues,
    calculate_purity,
    is_pure_density_matrix,
    is_mixed_density_matrix,
)

# Construct a pure qubit state.
psi = np.array(
    [1, 1j],
    dtype=complex
) / np.sqrt(2)

rho_pure = density_matrix_from_state(psi)

# Construct a maximally mixed qubit state.
zero = np.array([1, 0], dtype=complex)
one = np.array([0, 1], dtype=complex)

rho_mixed = density_matrix_from_ensemble(
    [zero, one],
    [0.5, 0.5]
)

print("Pure-state density matrix:")
print(rho_pure)

print("Pure-state purity:")
print(calculate_purity(rho_pure))

print("Mixed-state density matrix:")
print(rho_mixed)

print("Mixed-state eigenvalues:")
print(density_matrix_eigenvalues(rho_mixed))

print("Mixed-state purity:")
print(calculate_purity(rho_mixed))

print("Pure-state classification:")
print(is_pure_density_matrix(rho_pure))

print("Mixed-state classification:")
print(is_mixed_density_matrix(rho_mixed))

print("Mixed-state validity:")
print(validate_density_matrix(rho_mixed))
```

Expected scientific results:

- The pure state has purity approximately \(1\).
- The maximally mixed qubit has purity approximately \(0.5\).
- The maximally mixed qubit has eigenvalues \(0.5, 0.5\).
- Both density matrices are physically valid.

## Numerical Considerations

- The default numerical tolerance is \(10^{-10}\).
- Comparisons use numerical tolerances to accommodate floating-point rounding.
- Positive semidefiniteness is checked through the Hermitian eigenvalue decomposition.
- Small negative eigenvalues within the specified tolerance are accepted as numerical noise.
- State vectors and density matrices are represented using NumPy arrays with complex-number support.

## Scope and Limitations

This module currently supports:

- Pure-state density-matrix construction.
- Statistical ensemble construction.
- Physical density-matrix validation.
- Density-matrix eigenvalues.
- Purity calculation.
- Pure and mixed state classification.

It does not yet implement partial traces, reduced density matrices, entanglement entropy, general observable measurements, or open-system evolution. These are planned as separate Quantum Mechanics features.

## Tests and Scientific Validation

The implementation has been checked using:

- Automated unit tests covering construction, validation, eigenvalues, purity, classification, and invalid inputs.
- Manual numerical experiments involving computational basis states, complex superpositions, statistical mixtures, and higher-dimensional maximally mixed states.

The targeted automated test suite passed all 31 tests. The manual scientific validation script passed all 20 experiments.

## Module Location

Implementation:

`weyl/quantum/density_matrices.py`

Public API:

`weyl/quantum/__init__.py`

Automated tests:

`tests/test_density_matrices.py`

Manual validation:

`validate_density_matrices.py`
