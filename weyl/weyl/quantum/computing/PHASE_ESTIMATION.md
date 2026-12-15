# Quantum Phase Estimation (QPE)

## 1. Overview

Quantum Phase Estimation (QPE) is a fundamental quantum algorithm that estimates the eigenphase of a unitary operator.

Given a unitary operator \(U\) and one of its normalized eigenstates \(|\psi\rangle\):

\[
U|\psi\rangle=e^{2\pi i\phi}|\psi\rangle
\]

QPE estimates the unknown phase \(\phi\), where:

\[
0\leq\phi<1
\]

Phase estimation is an important foundation for quantum algorithms such as Shor's algorithm and quantum order-finding.

This module provides two implementations:

1. An ideal mathematical phase estimator that calculates the theoretical measurement probability distribution.
2. A circuit-level implementation that constructs and simulates a quantum phase estimation circuit.

## 2. Mathematical Foundation

The algorithm uses a counting register and an eigenstate register.

For \(n\) counting qubits, the counting register has \(2^n\) computational basis states.

The counting register is initialized to:

\[
|0\rangle^{\otimes n}
\]

Hadamard gates create an equal superposition:

\[
\frac{1}{\sqrt{2^n}}\sum_{k=0}^{2^n-1}|k\rangle
\]

Controlled powers of the unitary operator are then applied:

\[
U^{2^0},U^{2^1},\ldots,U^{2^{n-1}}
\]

The resulting state is:

\[
\frac{1}{\sqrt{2^n}}
\sum_{k=0}^{2^n-1}
e^{2\pi i k\phi}|k\rangle|\psi\rangle
\]

An inverse Quantum Fourier Transform (inverse QFT) is applied to the counting register.

Measurement produces an integer \(m\), giving the phase estimate:

\[
\tilde{\phi}=\frac{m}{2^n}
\]

The phase resolution is:

\[
\Delta\phi=\frac{1}{2^n}
\]

More counting qubits provide finer phase resolution.

## 3. Controlled Unitary Operations

A controlled-unitary gate applies a unitary operator only when its control qubit is in state \(|1\rangle\).

For a single-qubit unitary \(U\), its controlled version is:

\[
CU=
\begin{pmatrix}
1&0&0&0\\
0&1&0&0\\
0&0&U_{00}&U_{01}\\
0&0&U_{10}&U_{11}
\end{pmatrix}
\]

The first qubit is the control and the second qubit is the target.

The module implements:

- `controlled_unitary(unitary)`
- `controlled_unitary_powers(unitary, number_of_counting_qubits)`

The powers are constructed successively:

\[
U,\quad U^2,\quad U^4,\quad U^8,\ldots
\]

These operations provide the controlled powers required by QPE.

## 4. Circuit Construction

The function:

`build_phase_estimation_circuit(unitary, number_of_counting_qubits)`

constructs the QPE circuit.

The circuit contains:

1. Hadamard gates on the counting register.
2. Controlled powers of the input unitary.
3. An inverse QFT on the counting register.

### Register ordering

The implementation follows Weyl's convention:

- Qubit 0 is the most significant qubit.
- The counting register occupies the first \(n\) qubits.
- The eigenstate register occupies the final qubit.

For \(n\) counting qubits, the circuit contains \(n+1\) qubits.

The initial state is:

\[
|0\rangle^{\otimes n}\otimes|\psi\rangle
\]

The simulator returns the complete state vector. Counting-register probabilities can be obtained by summing over the eigenstate register.

## 5. Python Usage

### 5.1 Ideal mathematical phase estimation

```python
import numpy as np

from weyl.quantum.computing import estimate_phase

phase = 0.375

unitary = np.diag([
    1,
    np.exp(2j * np.pi * phase)
])

eigenstate = np.array([0, 1], dtype=complex)

result = estimate_phase(
    unitary,
    eigenstate,
    number_of_counting_qubits=4
)

print("Actual phase:", result["phase"])
print("Estimated phase:", result["estimated_phase"])
print("Measurement:", result["measurement_binary"])
```

The expected ideal result is:

```text
Actual phase: 0.375
Estimated phase: 0.375
Measurement: 0110
```

This implementation calculates the theoretical probability distribution directly rather than constructing and simulating the complete QPE circuit.

### 5.2 Circuit-level phase estimation

```python
import numpy as np

from weyl.quantum.computing import (
    build_phase_estimation_circuit
)

from weyl.quantum.computing.simulator import (
    simulate_circuit
)

phase = 0.375

unitary = np.diag([
    1,
    np.exp(2j * np.pi * phase)
])

eigenstate = np.array([0, 1], dtype=complex)

counting_qubits = 3

circuit = build_phase_estimation_circuit(
    unitary,
    counting_qubits
)

counting_state = np.zeros(
    2 ** counting_qubits,
    dtype=complex
)

counting_state[0] = 1.0

initial_state = np.kron(
    counting_state,
    eigenstate
)

final_state = simulate_circuit(
    circuit,
    initial_state
)

probabilities = np.abs(final_state) ** 2

counting_probabilities = probabilities.reshape(
    2 ** counting_qubits,
    2
).sum(axis=1)

measurement = int(np.argmax(counting_probabilities))

estimated_phase = measurement / (2 ** counting_qubits)

print("Measurement:", format(measurement, f"0{counting_qubits}b"))
print("Estimated phase:", estimated_phase)
```

For this example, the expected result is:

```text
Measurement: 011
Estimated phase: 0.375
```

The most probable measurement is used here to obtain a simple phase estimate. A hardware-style implementation would additionally collect repeated measurement shots.

## 6. Validation and Testing

Automated tests are provided in:

`tests/test_phase_estimation.py`

The tests cover:

- Exact phase estimation.
- Probability normalization.
- Phase resolution.
- Measurement integer and binary representation.
- Invalid counting-register sizes.
- Non-unitary operators.
- Invalid eigenstates.
- Controlled-unitary construction.
- Controlled-unitary powers.
- Circuit qubit count.
- Circuit-level phase recovery.
- Circuit probability normalization.
- Non-exact phase estimation.
- Different counting-register sizes.

The circuit implementation is also tested using phases that are exactly representable and phases that lie between measurement bins.

## 7. Limitations

The current implementation has the following limitations:

- Circuit-level QPE supports a single-qubit unitary operator and a single-qubit eigenstate.
- The ideal mathematical estimator supports power-of-two-dimensional unitary matrices.
- The circuit simulator uses state-vector simulation, which scales exponentially with the number of qubits.
- The circuit does not yet include measurement gates or classical registers.
- Shot-based measurement is not yet integrated into the QPE circuit builder.
- Noise channels are not yet integrated into QPE execution.
- No real quantum hardware execution is provided.
- The circuit-level implementation does not yet provide a general decomposition of arbitrary controlled-unitary operators into a hardware-specific gate set.

These limitations define the current scope and provide directions for future development.

## 8. Future Development

Potential extensions include:

- Shot-based circuit measurement.
- Noise-aware phase estimation.
- Support for multi-qubit eigenstates and unitary operators.
- Hardware-compatible controlled-unitary decomposition.
- Performance improvements through the Rust backend.
- Comparisons between ideal mathematical predictions and circuit simulations.

## 9. Scientific References

1. Nielsen, M. A., and Chuang, I. L. *Quantum Computation and Quantum Information*. Cambridge University Press.
2. Kitaev, A. Y. (1995). Quantum measurements and the Abelian Stabilizer Problem.
3. Cleve, R., Ekert, A., Macchiavello, C., and Mosca, M. (1998). Quantum algorithms revisited. *Proceedings of the Royal Society A*, 454, 339–354.