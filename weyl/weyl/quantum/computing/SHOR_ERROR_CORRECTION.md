# Shor Nine-Qubit Quantum Error-Correction Code

## 1. Overview

Weyl implements the Shor nine-qubit quantum error-correction code.

The Shor code encodes one logical qubit into nine physical qubits and can correct any single-qubit Pauli error:

- Pauli-X: bit-flip error
- Pauli-Z: phase-flip error
- Pauli-Y: combined bit- and phase-flip error

The implementation uses ideal state-vector simulation with NumPy.

## 2. Mathematical Foundation

An arbitrary normalized logical qubit is

\[
|\psi\rangle=\alpha|0\rangle+\beta|1\rangle,
\]

where

\[
|\alpha|^2+|\beta|^2=1.
\]

The Shor logical basis states are

\[
|0_L\rangle =
\frac{1}{2\sqrt{2}}
(|000\rangle+|111\rangle)^{\otimes 3}
\]

and

\[
|1_L\rangle =
\frac{1}{2\sqrt{2}}
(|000\rangle-|111\rangle)^{\otimes 3}.
\]

The encoded state is

\[
|\psi_L\rangle =
\alpha|0_L\rangle+\beta|1_L\rangle.
\]

This encoding uses nine physical qubits to protect one logical qubit.

The Shor code is a \([[9,1,3]]\) quantum error-correcting code with distance three.

## 3. Stabilizer Checks

The implementation uses eight stabilizer generators.

### Bit-flip checks

\[
Z_0Z_1,\quad Z_1Z_2
\]

\[
Z_3Z_4,\quad Z_4Z_5
\]

\[
Z_6Z_7,\quad Z_7Z_8
\]

These checks identify a bit-flip error within a three-qubit block.

### Phase-flip checks

\[
X_0X_1X_2X_3X_4X_5
\]

\[
X_3X_4X_5X_6X_7X_8
\]

These checks identify the block containing a phase-flip error.

Each stabilizer has an eigenvalue of \(+1\) or \(-1\).

The combination of these eight values forms the error syndrome.

## 4. Implementation

Source file:

`shor_error_correction.py`

### 4.1 encode_shor_code(logical_state)

Encodes a normalized two-amplitude logical state into a 512-dimensional state vector.

### 4.2 apply_shor_error(encoded_state, qubit, error_type)

Applies a Pauli X, Y, or Z error to a selected physical qubit.

Qubits are indexed from 0 to 8, with qubit 0 as the most significant qubit.

### 4.3 detect_shor_error(encoded_state)

Calculates the eight stabilizer expectation values and identifies the error syndrome.

Returns:
- Stabilizer syndrome
- Error type
- Physical qubit, when identifiable
- Phase-error block
- Error detection status

Phase errors are localized to a three-qubit block rather than an individual physical qubit.

### 4.4 correct_shor_error(encoded_state)

Uses the detected syndrome to reverse