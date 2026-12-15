# Quantum Noise Channels

## Overview

Weyl implements basic quantum noise channels using density matrices and the Kraus operator formalism.

Quantum noise describes how interactions with an environment can alter a quantum state. These effects are important when studying realistic quantum systems and quantum computing devices.

The current implementation supports three standard single-qubit noise channels and a general single-qubit Kraus channel.

## 1. Density Matrices

A quantum density matrix \(\rho\) describes a quantum state.

For a valid density matrix:

- It must be Hermitian: \(\rho=\rho^\dagger\).
- Its trace must equal one: \(\mathrm{Tr}(\rho)=1\).
- It must be positive semidefinite.

For a pure state \(|\psi\rangle\):

\[
\rho=|\psi\rangle\langle\psi|
\]

For example, the computational basis state \(|0\rangle\) has density matrix:

\[
\rho=
\begin{pmatrix}
1&0\\
0&0
\end{pmatrix}
\]

## 2. Kraus Operator Formalism

A general completely positive, trace-preserving quantum channel can be expressed as:

\[
\rho'=\sum_k K_k\rho K_k^\dagger
\]

The Kraus operators must satisfy the completeness condition:

\[
\sum_k K_k^\dagger K_k=I
\]

This condition ensures that the channel preserves the trace of a valid density matrix.

Weyl's `apply_kraus_channel` function implements this transformation for single-qubit density matrices and validates the operator completeness condition.

## 3. Implemented Noise Channels

### 3.1 Bit-Flip Noise

Bit-flip noise models probabilistic transitions between the computational basis states.

\[
\rho'=(1-p)\rho+pX\rho X^\dagger
\]

where:

\[
X=
\begin{pmatrix}
0&1\\
1&0
\end{pmatrix}
\]

Here, \(p\) is the probability of a bit flip.

### 3.2 Phase-Flip Noise

Phase-flip noise changes the relative phase between computational basis components.

\[
\rho'=(1-p)\rho+pZ\rho Z^\dagger
\]

where:

\[
Z=
\begin{pmatrix}
1&0\\
0&-1
\end{pmatrix}
\]

### 3.3 Depolarizing Noise

The depolarizing channel models a probabilistic application of one of the three Pauli errors:

\[
\rho'=(1-p)\rho+
\frac{p}{3}
(X\rho X^\dagger+
Y\rho Y^\dagger+
Z\rho Z^\dagger)
\]

where \(p\) is the total probability assigned to these three errors.

## 4. Python Usage

```python
import numpy as np

from weyl.quantum.computing import (
    bit_flip_noise,
    phase_flip_noise,
    depolarizing_noise,
    apply_kraus_channel,
)

rho = np.array(
    [[1, 0],
     [0, 0]],
    dtype=complex
)

probability = 0.2

result = bit_flip_noise(rho, probability)

print(result)
```

### General Kraus Channel Example

```python
identity = np.eye(2, dtype=complex)

pauli_x = np.array(
    [[0, 1],
     [1, 0]],
    dtype=complex
)

p = 0.2

K0 = np.sqrt(1 - p) * identity
K1 = np.sqrt(p) * pauli_x

result = apply_kraus_channel(rho, [K0, K1])

print(result)
```

Expected result:

\[
\rho'=
\begin{pmatrix}
0.8&0\\
0&0.2
\end{pmatrix}
\]

## 5. Validation

The implementation includes checks for:

- Density matrix dimensions.
- Finite matrix entries.
- Hermiticity.
- Unit trace.
- Positive semidefiniteness.
- Valid Kraus operator dimensions.
- Finite Kraus operator entries.
- Kraus completeness.

Automated tests cover the individual channels, mathematical properties, expected outputs, and invalid inputs.

## 6. Current Limitations

The present implementation is an initial single-qubit noise framework.

It does not yet provide:

- Noise integration into the quantum circuit simulator.
- Multi-qubit noise channels