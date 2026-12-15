# Quantum Fourier Transform (QFT)

**Module:** `weyl.quantum.computing.qft`  
**Project:** Weyl Computation  
**Status:** Implemented and tested

## 1. Overview

The Quantum Fourier Transform (QFT) is a fundamental quantum computing operation. It transforms a quantum state from the computational basis into a Fourier-transformed basis.

The QFT is important in quantum algorithms such as quantum phase estimation and Shor's algorithm.

Weyl implements both:

- A mathematical QFT matrix.
- A gate-based QFT circuit that can be simulated using Weyl's quantum circuit simulator.

## 2. Mathematical Definition

For a system of \(n\) qubits, the computational basis has dimension

\[
N=2^n.
\]

The QFT is defined by

\[
F_N|x\rangle =
\frac{1}{\sqrt{N}}
\sum_{y=0}^{N-1}
e^{2\pi ixy/N}|y\rangle.
\]

The corresponding matrix elements are

\[
(F_N)_{yx} =
\frac{1}{\sqrt{N}}e^{2\pi ixy/N}.
\]

Weyl uses the positive-exponent convention.

The QFT is unitary:

\[
F_N^\dagger F_N=I.
\]

Its inverse is therefore

\[
F_N^{-1}=F_N^\dagger.
\]

## 3. Mathematical Implementation

The function

```python
quantum_fourier_transform(number_of_qubits)
```

constructs the QFT matrix using NumPy.

The implementation:

1. Validates the number of qubits.
2. Calculates the Hilbert-space dimension.
3. Constructs the matrix of complex phase factors.
4. Normalizes the matrix by \(1/\sqrt{N}\).

The matrix is constructed using

```python
indices = np.arange(dimension)

phase = np.exp(
    2j * np.pi * np.outer(indices, indices) / dimension
)

qft_matrix = phase / np.sqrt(dimension)
```

## 4. Circuit-Level Implementation

Weyl also provides

```python
build_qft_circuit(number_of_qubits)
```

This constructs a quantum circuit implementing the QFT using:

- Hadamard gates.
- Controlled-phase gates.
- SWAP gates.

### Circuit construction

For each qubit, the circuit applies a Hadamard gate followed by controlled-phase operations involving subsequent qubits.

The controlled-phase operation has the form

\[
CP(\theta)=
\begin{pmatrix}
1&0&0&0\\
0&1&0&0\\
0&0&1&0\\
0&0&0&e^{i\theta}
\end{pmatrix}.
\]

The rotation angle for qubits \(j\) and \(k\), where \(k>j\), is

\[
\theta_{jk}=\frac{2\pi}{2^{k-j+1}}.
\]

Finally, SWAP gates reverse the qubit order.

This ordering is consistent with Weyl's simulator convention, in which qubit 0 is the most significant bit.

## 5. Computational Complexity

For \(n\) qubits, the circuit contains:

- \(n\) Hadamard gates.
- \(n(n-1)/2\) controlled-phase gates.
- \(\lfloor n/2\rfloor\) SWAP gates.

The gate count therefore scales as

\[
O(n^2).
\]

However, state-vector simulation requires memory proportional to

\[
O(2^n).
\]

Consequently, efficient circuit construction does not eliminate the exponential memory cost of classical state-vector simulation.

## 6. Validation and Testing

The implementation has been tested using automated tests in:

`tests/test_qft.py`

The tests cover:

- QFT matrix dimensions.
- Unitarity.
- Inverse relationship.
- Uniform superposition from the zero state.
- Correct complex phase pattern.
- State normalization.
- Invalid qubit-count handling.
- Circuit equivalence with the mathematical QFT matrix.

### Numerical equivalence experiment

The circuit matrix was constructed by simulating the circuit on every computational basis state and comparing the resulting matrix with the mathematical QFT matrix.

| Qubits | Maximum absolute error |
|---:|---:|
| 1 | \(8.660\times10^{-17}\) |
| 2 | \(2.689\times10^{-16}\) |
| 3 | \(1.434\times10^{-15}\) |
| 4 | \(2.286\times10^{-15}\) |
| 5 | \(3.493\times10^{-15}\) |

These results are consistent with floating-point numerical precision.

The automated QFT test suite reported **18 passed**, and the complete Weyl test suite also passed after the implementation.

## 7. Limitations

The current implementation has the following limitations:

1. It uses ideal unitary gates.
2. It does not model gate noise or hardware imperfections.
3. It does not implement approximate QFT.
4. It does not include hardware-specific compilation or optimization.
5. Classical state-vector simulation becomes memory-intensive as the number of qubits increases.

The circuit-level implementation should not be interpreted as a demonstration of quantum hardware execution.

## 8. Future Development

Potential improvements include:

- Approximate QFT using reduced controlled-phase operations.
- Circuit depth optimization.
- Integration with quantum noise models.
- Integration with quantum phase estimation.
- Benchmarking against established quantum computing frameworks.

## 9. Public API

```python
from weyl.quantum.computing import (
    quantum_fourier_transform,
    build_qft_circuit,
)
```

The mathematical matrix and circuit builder are both available through Weyl's public quantum computing package.

---

**Weyl Computation — Quantum Computing Module**

## 10. Approximate Quantum Fourier Transform (AQFT)

Weyl also implements an approximate QFT through:

`build_approximate_qft_circuit(number_of_qubits, approximation_degree)`

The approximation degree determines the maximum separation between qubits participating in controlled-phase rotations.

Lower approximation degrees omit more controlled-phase operations, reducing circuit size at the expense of accuracy.

### Numerical experiment

A reproducible experiment was conducted using:

- Number of qubits: 5
- Random input states: 100
- Random seed: 42
- Exact QFT operations: 17
- Accuracy metric: State fidelity

The fidelity is calculated as:

F = |<psi_exact | psi_approx>|^2

| Degree | Operations | Average fidelity | Minimum observed fidelity | Operation reduction |
|---:|---:|---:|---:|---:|
| 1 | 11 | 0.5568282436 | 0.3283302136 | 35.29% |
| 2 | 14 | 0.9225297454 | 0.8399370342 | 17.65% |
| 3 | 16 | 0.9931264978 | 0.9904396708 | 5.88% |
| 4 | 17 | 1.0000000000 | 1.0000000000 | 0.00% |

### Interpretation

The experiment demonstrates a trade-off between circuit operation count and output-state fidelity.

Degree 3 achieved an average fidelity of approximately 0.9931 while reducing the operation count by 5.88%.

Degree 1 produced a larger operation reduction but substantially lower fidelity.

These measurements are based on a finite sample of random input states. They do not establish worst-case approximation error.

### Reproducibility

Experiment script: `aqft_experiment.py`

Run using:

`python aqft_experiment.py`

The fixed random seed makes the experiment reproducible under the same numerical environment.
