# Partial Trace

## Overview

The Partial Trace module provides mathematical operations for obtaining reduced density matrices from composite quantum systems.

It allows selected subsystems to be eliminated while retaining the quantum state of the remaining subsystems.

The implementation supports:

- Bipartite and multipartite quantum systems.
- Arbitrary finite subsystem dimensions.
- Tracing out one or multiple subsystems.
- Retaining selected subsystems.
- Complex-valued density matrices.
- Mixed and entangled quantum states.

## Mathematical Background

### 1. Composite quantum systems

A composite system containing subsystems A and B has a joint density matrix:

\[
\rho_{AB}
\]

The dimensions of the component Hilbert spaces determine the total dimension:

\[
D=d_A d_B
\]

### 2. Partial trace

The reduced density matrix of subsystem A is obtained by tracing out B:

\[
\rho_A=\operatorname{Tr}_B(\rho_{AB})
\]

In a product basis:

\[
(\rho_A)_{ij}
=
\sum_k(\rho_{AB})_{ik,jk}
\]

Similarly:

\[
\rho_B=\operatorname{Tr}_A(\rho_{AB})
\]

### 3. Physical properties

A valid reduced density matrix must satisfy:

**Unit trace**

\[
\operatorname{Tr}(\rho_A)=1
\]

**Hermiticity**

\[
\rho_A^\dagger=\rho_A
\]

**Positive semidefiniteness**

\[
\langle\phi|\rho_A|\phi\rangle\geq0
\]

for every state vector \(|\phi\rangle\).

### 4. Bell-state example

Consider:

\[
|\Phi^+\rangle=
\frac{|00\rangle+|11\rangle}{\sqrt2}
\]

The joint density matrix is:

\[
\rho_{AB}=
\frac12
\begin{pmatrix}
1&0&0&1\\
0&0&0&0\\
0&0&0&0\\
1&0&0&1
\end{pmatrix}
\]

Tracing out either qubit gives:

\[
\rho_A=\rho_B=
\frac12
\begin{pmatrix}
1&0\\
0&1
\end{pmatrix}
\]

Each individual qubit is maximally mixed, even though the complete Bell state is pure.

## Python API

All functions are available through `weyl.quantum`.

### `partial_trace(density_matrix, subsystem_dimensions, trace_out, tolerance=1e-10)`

Traces out selected subsystems.

Parameters:

- `density_matrix`: Composite density matrix.
- `subsystem_dimensions`: Dimensions of all subsystems in tensor-product order.
- `trace_out`: Zero-based indices of subsystems to eliminate.
- `tolerance`: Numerical validation tolerance.

Returns the reduced density matrix of the remaining subsystems.

### `partial_trace_all_but(density_matrix, subsystem_dimensions, keep, tolerance=1e-10)`

Retains selected subsystems and traces out all others.

Parameters:

- `density_matrix`: Composite density matrix.
- `subsystem_dimensions`: Dimensions of all subsystems.
- `keep`: Zero-based indices of subsystems to retain.
- `tolerance`: Numerical validation tolerance.

Returns the reduced density matrix of the retained subsystems.

### `reduced_density_matrix(density_matrix, subsystem_dimensions, subsystem, tolerance=1e-10)`

Convenience function for retaining a single subsystem.

Parameters:

- `density_matrix`: Composite density matrix.
- `subsystem_dimensions`: Dimensions of all subsystems.
- `subsystem`: Zero-based index of the subsystem to retain.
- `tolerance`: Numerical validation tolerance.

Returns the selected subsystem's reduced density matrix.

## Examples

### Example 1: Bell-state reduction

```python
import numpy as np

from weyl.quantum import reduced_density_matrix

state = np.array(
    [1, 0, 0, 1],
    dtype=complex,
) / np.sqrt(2)

rho = np.outer(state, state.conj())

rho_a = reduced_density_matrix(rho, (2, 2), 0)
rho_b = reduced_density_matrix(rho, (2, 2), 1)

print(rho_a)
print(rho_b)
```

Both results are the maximally mixed single-qubit density matrix.

### Example 2: Three-qubit system

```python
import numpy as np

from weyl.quantum import partial_trace

state = np.zeros(8, dtype=complex)
state[0] = 1

rho = np.outer(state, state.conj())

reduced = partial_trace(
    rho,
    subsystem_dimensions=(2, 2, 2),
    trace_out=(1, 2),
)

print(reduced)
```

This retains subsystem zero and traces out the other two qubits.

### Example 3: Arbitrary subsystem dimensions

```python
import numpy as np

from weyl.quantum import partial_trace

dimensions = (2, 3, 2)

state = np.zeros(12, dtype=complex)
state[0] = 1

rho = np.outer(state, state.conj())

reduced = partial_trace(
    rho,
    dimensions,
    trace_out=(0, 2),
)

print(reduced.shape)
# (3, 3)
```

### Example 4: Retaining selected subsystems

```python
from weyl.quantum import partial_trace_all_but

reduced = partial_trace_all_but(
    rho,
    subsystem_dimensions=(2, 2, 2),
    keep=(0, 2),
)
```

The resulting density matrix describes the joint state of subsystems zero and two.

## Subsystem Ordering

The implementation follows NumPy's standard Kronecker-product convention.

For:

```python
state = np.kron(state_a, state_b)
```

Subsystem A is indexed as zero, and subsystem B is indexed as one.

Subsystem indices are zero-based.

When multiple subsystems are retained, their original relative ordering is preserved.

## Numerical Considerations

- The default tolerance is \(10^{-10}\).
- Density matrices are validated before reduction.
- Subsystem dimensions must be positive integers.
- Subsystem indices must be valid and unique.
- At least one subsystem must remain.
- The resulting matrix is symmetrized to remove negligible numerical asymmetry.

## Scope and Limitations

This module implements finite-dimensional partial trace operations.

It does not yet provide:

- Entanglement entropy.
- Mutual information.
- Quantum channel representations.
- Continuous-variable infinite-dimensional systems.
- Tensor-network contraction algorithms.

These are potential future extensions.

## Tests and Scientific Validation

The implementation passed:

- 32 targeted automated tests.
- 12 manual scientific validation experiments.
- Public API import verification.

Validation covered Bell states, GHZ states, product states, mixed states, complex coherences, arbitrary subsystem dimensions, multiple subsystem elimination, trace preservation, Hermiticity, and positivity.

## Module Location

Implementation:

`weyl/quantum/partial_trace.py`

Public API:

`weyl/quantum/__init__.py`

Automated tests:

`tests/test_partial_trace.py`

Manual validation:

`validate_partial_trace.py`
