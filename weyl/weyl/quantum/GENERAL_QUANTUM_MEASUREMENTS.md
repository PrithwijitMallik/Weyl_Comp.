# General Quantum Measurements

## Overview

Weyl Computation supports projective measurements of arbitrary finite-dimensional Hermitian observables.

Unlike computational-basis measurements, general observable measurements allow quantum states to be measured in the eigenbasis of any Hermitian operator.

The implementation supports:

- Pure quantum states represented by state vectors.
- Mixed quantum states represented by density matrices.
- Degenerate observable eigenvalues.
- Measurement outcome probabilities.
- Post-measurement state updates.
- Repeated statistical measurements.

## Mathematical Background

### 1. Quantum observables

A physical observable is represented by a Hermitian operator:

\[
A=A^\dagger
\]

Its eigenvalues represent possible measurement outcomes:

\[
A|a_i\rangle=a_i|a_i\rangle
\]

Hermitian operators have real eigenvalues and orthogonal eigenspaces.

### 2. Spectral decomposition

An observable can be expressed as

\[
A=\sum_i a_iP_i
\]

where:

- \(a_i\) is a distinct eigenvalue.
- \(P_i\) is the projector onto the corresponding eigenspace.

The projectors satisfy

\[
P_i^\dagger=P_i
\]

\[
P_i^2=P_i
\]

\[
P_iP_j=0\quad (i\ne j)
\]

\[
\sum_iP_i=I
\]

Degenerate eigenvalues are grouped into a single eigenspace.

### 3. Measurement probabilities

For a normalized pure state \(|\psi\rangle\), the probability of observing eigenvalue \(a_i\) is

\[
p_i=\langle\psi|P_i|\psi\rangle
\]

For a density matrix \(\rho\),

\[
p_i=\operatorname{Tr}(P_i\rho)
\]

The probabilities satisfy

\[
\sum_i p_i=1
\]

### 4. Post-measurement state

The implementation follows the Lüders projective measurement rule.

For a pure state:

\[
|\psi'\rangle=
\frac{P_i|\psi\rangle}{\sqrt{p_i}}
\]

For a density matrix:

\[
\rho'=\frac{P_i\rho P_i}{p_i}
\]

This update preserves coherence within a degenerate eigenspace.

## Python API

All functions are available through `weyl.quantum`.

### `validate_observable(observable, tolerance=1e-10)`

Checks whether an observable is a finite, nonempty, square Hermitian matrix.

Returns `True` or `False`.

### `observable_eigensystem(observable, tolerance=1e-10)`

Computes the distinct eigenvalues and their corresponding eigenspace projectors.

Returns:

```python
eigenvalues, projectors
```

Degenerate eigenvalues are grouped into one outcome.

### `measurement_probabilities(state, observable, tolerance=1e-10)`

Calculates the probabilities of all distinct observable outcomes.

Accepts either:

- A pure-state vector.
- A valid density matrix.

The pure-state vector is normalized internally.

Returns a NumPy array of probabilities ordered according to the eigenvalues returned by `observable_eigensystem`.

### `post_measurement_state(state, observable, outcome, tolerance=1e-10)`

Calculates the conditional post-measurement state for a specified eigenvalue.

Supports both state vectors and density matrices.

Raises `ValueError` if the requested outcome is not an eigenvalue or has zero probability.

### `measure_observable(state, observable, shots=1, rng=None, tolerance=1e-10)`

Samples repeated measurement outcomes according to the Born probabilities.

Parameters:

- `state`: Pure state vector or density matrix.
- `observable`: Hermitian observable.
- `shots`: Positive integer number of measurements.
- `rng`: Optional NumPy random generator for reproducibility.
- `tolerance`: Numerical tolerance.

Returns an array of sampled eigenvalues.

## Examples

### Example 1: Pauli-Z measurement

```python
import numpy as np

from weyl.quantum import (
    measurement_probabilities,
    post_measurement_state,
)

Z = np.array([
    [1, 0],
    [0, -1]
], dtype=complex)

state = np.array([1, 1], dtype=complex) / np.sqrt(2)

probabilities = measurement_probabilities(state, Z)

print(probabilities)
# [0.5 0.5]

result = post_measurement_state(state, Z, 1)

print(result)
# [1.+0.j 0.+0.j]
```

### Example 2: Pauli-X measurement

```python
import numpy as np

from weyl.quantum import measurement_probabilities

X = np.array([
    [0, 1],
    [1, 0]
], dtype=complex)

zero = np.array([1, 0], dtype=complex)

print(measurement_probabilities(zero, X))
# [0.5 0.5]
```

### Example 3: Mixed-state measurement

```python
import numpy as np

from weyl.quantum import measurement_probabilities

Z = np.diag([1, -1]).astype(complex)

rho = np.diag([0.25, 0.75]).astype(complex)

print(measurement_probabilities(rho, Z))
# [0.75 0.25]
```

### Example 4: Repeated measurements

```python
import numpy as np

from weyl.quantum import measure_observable

Z = np.diag([1, -1]).astype(complex)

state = np.array([1, 1], dtype=complex) / np.sqrt(2)

results = measure_observable(
    state,
    Z,
    shots=10000,
    rng=np.random.default_rng(42)
)

print("Mean outcome:", np.mean(results))
print("Outcome +1 frequency:", np.mean(results == 1))
print("Outcome -1 frequency:", np.mean(results == -1))
```

For this state, the expected mean outcome is zero, with approximately equal frequencies for both eigenvalues.

### Example 5: Degenerate observable

```python
import numpy as np

from weyl.quantum import (
    observable_eigensystem,
    post_measurement_state,
)

A = np.diag([1, 1, 2]).astype(complex)

state = np.array([1, 1, 1], dtype=complex) / np.sqrt(3)

eigenvalues, projectors = observable_eigensystem(A)

print(eigenvalues)
# [1. 2.]

result = post_measurement_state(state, A, 1)

print(result)
# [1/sqrt(2), 1/sqrt(2), 0]
```

The two-dimensional eigenspace associated with eigenvalue 1 is treated as a single measurement outcome.

## Numerical Considerations

- The default numerical tolerance is \(10^{-10}\).
- Hermitian eigendecomposition uses NumPy's `eigh`.
- Eigenvalues within the specified tolerance are grouped as degenerate.
- Tiny floating-point deviations in probabilities are clipped to the interval [0, 1].
- Probability distributions are normalized before sampling.
- Sampling can be reproduced by supplying a seeded NumPy random generator.

## Scope and Limitations

This module implements ideal projective measurements.

It does not yet implement:

- Generalized measurements using POVMs.
- Weak measurements.
- Continuous measurements.
- Measurement noise and detector inefficiency.
- Measurement backaction from environmental interactions.

These may be considered in future extensions.

## Tests and Scientific Validation

The implementation passed:

- 33 targeted automated tests.
- 22 manual scientific validation experiments.

The validation experiments covered Hermiticity, eigenspaces, projectors, Born probabilities, pure and mixed states, post-measurement updates, degenerate measurements, coherence preservation, and statistical sampling.

## Module Location

Implementation:

`weyl/quantum/observables.py`

Public API:

`weyl/quantum/__init__.py`

Automated tests:

`tests/test_observables.py`

Manual validation:

`validate_observables.py`
