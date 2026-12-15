# Quantum Teleportation

## Overview

Weyl Computation implements the quantum teleportation protocol using a three-qubit state-vector simulator.

Quantum teleportation transfers an unknown quantum state from Alice to Bob using:
- A shared entangled Bell pair.
- Two local quantum gates operated by Alice.
- Two classical measurement bits communicated to Bob.
- Two conditional quantum corrections performed by Bob.

**Important:** Quantum teleportation does not transport matter or information faster than light. Alice must communicate her two classical measurement bits to Bob.

## 1. Mathematical Foundation

Suppose Alice initially possesses an arbitrary normalized qubit:

\[
|\psi\rangle=\alpha|0\rangle+\beta|1\rangle
\]

where

\[
|\alpha|^2+|\beta|^2=1.
\]

Alice and Bob share a Bell pair:

\[
|\Phi^+\rangle=
\frac{|00\rangle+|11\rangle}{\sqrt{2}}.
\]

The combined initial state is:

\[
|\Psi_0\rangle=
|\psi\rangle\otimes|\Phi^+\rangle.
\]

Alice applies a CNOT gate, followed by a Hadamard gate on her original qubit.

The resulting state is:

\[
|\Psi_1\rangle=
\frac{1}{2}\left[
|00\rangle|\psi\rangle+
|01\rangle X|\psi\rangle+
|10\rangle Z|\psi\rangle+
|11\rangle XZ|\psi\rangle
\right].
\]

Alice measures her two qubits and communicates the two classical bits to Bob.

Bob applies corrections according to the measurement outcome:

| Alice's result | Bob's correction |
|---|---|
| 00 | Identity |
| 01 | Pauli-X |
| 10 | Pauli-Z |
| 11 | Pauli-X and Pauli-Z |

After correction, Bob obtains the original state, up to an irrelevant global phase.

## 2. Implementation

The implementation is located in:

`weyl/quantum/computing/teleportation.py`

The main functions are:

- `prepare_teleportation_state()` — prepares the three-qubit initial state.
- `prepare_bell_pair()` — creates the shared Bell pair.
- `apply_alice_operations()` — applies Alice's CNOT and Hadamard gates.
- `measure_alice_qubits()` — measures Alice's two qubits and performs state collapse.
- `apply_bob_corrections()` — applies the appropriate Pauli corrections.
- `teleport_state()` — executes the complete protocol.

## 3. Reproducible Example

```python
import numpy as np
from weyl.quantum.computing import teleport_state

# Prepare an arbitrary normalized input state.
input_state = np.array([0.6, 0.8], dtype=complex)

# Execute quantum teleportation.
bob_state, measurement_bits = teleport_state(
    input_state,
    seed=42,
)

# Calculate state fidelity.
fidelity = abs(np.vdot(input_state, bob_state)) ** 2

print("Alice's measurement:", measurement_bits)
print("Bob's final state:", bob_state)
print("State fidelity:", fidelity)
```

For an ideal noiseless simulation, the expected fidelity is approximately 1.

## 4. Testing

The implementation is covered by automated tests in:

`tests/test_teleportation.py`

Tests cover:
- Initial state preparation.
- Bell-pair preparation.
- Alice's operations.
- Measurement and normalization.
- Bob's correction operations.
- All four possible measurement outcomes.
- End-to-end teleportation.
- Invalid input handling.

The complete Weyl project test suite currently passes **153 tests**.

## 5. Limitations

This is an ideal state-vector simulation.

It does not yet model:
- Imperfect quantum gates.
- Decoherence during transmission.
- Measurement errors.
- Classical communication delays.
- Hardware-specific noise.

The simulation demonstrates the mathematical protocol; it does not represent a physical quantum communication experiment.

## 6. Future Development

Potential extensions include:
- Noisy quantum teleportation.
- Fidelity under decoherence.
- Measurement error modelling.
- Resource and gate-count analysis.
- Comparisons between ideal and noisy protocols.

These extensions should be implemented and scientifically validated before being described as supported capabilities.