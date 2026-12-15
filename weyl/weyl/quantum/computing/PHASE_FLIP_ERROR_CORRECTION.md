# Quantum Error Correction — Three-Qubit Phase-Flip Code

## 1. Overview

Weyl implements the three-qubit phase-flip repetition code, which protects one logical qubit against a single Pauli-Z phase-flip error.

The implementation demonstrates:

- Encoding one logical qubit into three physical qubits.
- Applying a phase-flip error to a selected qubit.
- Detecting errors using stabilizer syndromes.
- Correcting a single phase-flip error.
- Testing state normalization and recovery.

This is an ideal state-vector simulation, not a physical quantum hardware implementation.

## 2. Mathematical Foundation

An arbitrary normalized qubit is

\[
|\psi\rangle=\alpha|0\rangle+\beta|1\rangle,
\]

where

\[
|\alpha|^2+|\beta|^2=1.
\]

The phase-flip code uses the Hadamard basis:

\[
|+\rangle=\frac{|0\rangle+|1\rangle}{\sqrt{2}},
\qquad
|-\rangle=\frac{|0\rangle-|1\rangle}{\sqrt{2}}.
\]

The logical basis states are

\[
|0_L\rangle=|+++\rangle,
\qquad
|1_L\rangle=|---\rangle.
\]

The encoded state is

\[
|\psi_L\rangle=
\alpha|+++\rangle+\beta|---\rangle.
\]

This distributes the logical information across three physical qubits in the Hadamard basis.

## 3. Phase-Flip Errors

A phase-flip error is represented by the Pauli-Z operator:

\[
Z=
\begin{pmatrix}
1&0\\
0&-1
\end{pmatrix}.
\]

Its action on the computational basis is

\[
Z|0\rangle=|0\rangle,
\qquad
Z|1\rangle=-|1\rangle.
\]

In the Hadamard basis, it exchanges the two basis states:

\[
Z|+\rangle=|-\rangle,
\qquad
Z|-\rangle=|+\rangle.
\]

Thus, a phase-flip error in the computational basis behaves like a bit flip in the Hadamard basis.

## 4. Stabilizer Detection

The code uses two stabilizer operators:

\[
S_1=X_0X_1,
\qquad
S_2=X_1X_2.
\]

The syndrome identifies which physical qubit experienced a phase flip.

| Error | \(S_1\) | \(S_2\) |
|---|---:|---:|
| None | +1 | +1 |
| Qubit 0 | -1 | +1 |
| Qubit 1 | -1 | -1 |
| Qubit 2 | +1 | -1 |

The syndrome is a pair of stabilizer eigenvalues.

The implementation evaluates the expectation values of the stabilizers and accepts states with definite eigenvalues of +1 or -1.

## 5. Implementation

The source file is:

`weyl/quantum/computing/phase_flip_error_correction.py`

### Public functions

- `encode_phase_flip(logical_state)` — encodes a normalized logical qubit into the three-qubit phase-flip code.
- `apply_phase_flip_error(encoded_state, qubit)` — applies a Pauli-Z error to the selected physical qubit.
- `detect_phase_flip_error(encoded_state)` — calculates the stabilizer syndrome and identifies a definite single-qubit error.
- `correct_phase_flip_error(encoded_state)` — applies the corresponding Pauli-Z correction and returns the corrected state and syndrome information.

### Qubit ordering

Qubit 0 is the most significant bit of the computational-basis index, while qubit 2 is the least significant bit.

## 6. Example

```python
import numpy as np

from weyl.quantum.computing import (
    encode_phase_flip,
    apply_phase_flip_error,
    detect_phase_flip_error,
    correct_phase_flip_error,
)

logical_state = np.array(
    [1 / np.sqrt(2), 1j / np.sqrt(2)],
    dtype=complex,
)

encoded = encode_phase_flip(logical_state)

damaged = apply_phase_flip_error(encoded, qubit=1)

syndrome = detect_phase_flip_error(damaged)
result = correct_phase_flip_error(damaged)

print("Syndrome:", syndrome["syndrome"])
print("Error qubit:", syndrome["error_qubit"])
print(
    "Corrected:",
    np.allclose(result["corrected_state"], encoded)
)
```

The correction should restore the original encoded state within numerical precision.

## 7. Testing and Validation

The dedicated test file is:

`tests/test_phase_flip_error_correction.py`

The tests cover:

- Encoding and normalization.
- Eight-dimensional encoded state representation.
- Phase-flip errors on all three physical qubits.
- Correct syndrome identification.
- No-error detection.
- Recovery of the original encoded state.
- Invalid state dimensions and values.
- Invalid qubit indices.
- Invalid logical input states.

The dedicated test suite passed with 19 tests.

The complete project test suite must also be run after integration to check for regressions.

## 8. Limitations

1. The code corrects one phase-flip error, not arbitrary quantum errors.
2. It does not independently correct bit-flip errors.
3. Two simultaneous phase-flip errors may be misidentified and miscorrected.
4. Syndrome calculation uses stabilizer expectation values. It does not implement projective measurement, ancilla qubits, or measurement-induced state collapse.
5. The implementation assumes ideal operations and does not model hardware noise.

This is a foundational educational implementation, not a complete fault-tolerant quantum-computing system.

## 9. Future Development

Possible extensions include:

- Combining bit-flip and phase-flip protection.
- Ancilla-based stabilizer measurement circuits.
- Shor nine-qubit error-correction code.
- Integration with quantum noise channels.
- Logical error-rate experiments.
- Comparison of physical and logical error probabilities.

## 10. Scientific Scope

This module complements Weyl's three-qubit bit-flip code.

Together, the two implementations demonstrate how quantum information can be protected against two distinct Pauli error types using repetition codes and stabilizer syndromes.