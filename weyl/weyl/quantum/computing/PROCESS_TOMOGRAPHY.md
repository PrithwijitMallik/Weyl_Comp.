
# Quantum Process Tomography

## 1. Overview

Weyl implements single-qubit quantum process tomography using Kraus
operators, Choi matrices and Pauli-basis chi matrices.

The implementation supports ideal numerical characterization and
reconstruction of quantum channels.

## 2. Mathematical Foundation

### 2.1 Quantum channels

A quantum channel transforms an input density matrix into an output:

\[
\mathcal{E}(\rho)=\sum_k K_k\rho K_k^\dagger
\]

For a trace-preserving channel:

\[
\sum_k K_k^\dagger K_k=I
\]

### 2.2 Choi matrix

The Choi matrix is constructed as:

\[
J(\mathcal{E})=\sum_k |K_k\rangle\!\rangle
\langle\!\langle K_k|
\]

Weyl uses column-major vectorization and input tensor output subsystem
ordering.

For a trace-preserving qubit channel:

\[
\operatorname{Tr}(J)=2
\]

The partial trace over the output subsystem must satisfy:

\[
\operatorname{Tr}_{out}(J)=I_{in}
\]

### 2.3 Chi representation

The Pauli basis is:

\[
\{I,X,Y,Z\}
\]

The channel is represented as:

\[
\mathcal{E}(\rho)=
\sum_{m,n}\chi_{mn}P_m\rho P_n^\dagger
\]

A physical chi matrix must be Hermitian, positive semidefinite and
trace-preserving.

## 3. Process Tomography Inputs

Four linearly independent input states are used:

\[
|0\rangle,\quad |1\rangle,\quad |+\rangle,\quad |+i\rangle
\]

Their output density matrices determine the single-qubit process
under ideal tomography.

## 4. Implemented Functions

- `validate_kraus_channel`
- `validate_quantum_channel`
- `apply_quantum_channel`
- `create_choi_matrix`
- `validate_choi_matrix`
- `kraus_to_chi`
- `chi_to_choi`
- `choi_to_chi`
- `validate_chi_matrix`
- `reconstruct_kraus_operators`
- `reconstruct_process_from_choi`
- `process_fidelity`
- `average_gate_fidelity`
- `prepare_process_input_states`
- `simulate_process_outputs`
- `reconstruct_choi_from_output_states`
- `reconstruct_process_from_outputs`
- `process_tomography`

## 5. Supported Channels

- Identity channel
- Unitary channel
- Bit-flip channel
- Phase-flip channel
- Depolarizing channel

The depolarizing convention is:

\[
\mathcal{E}(\rho)=(1-p)\rho+p\frac{I}{2}
\]

where \(0\leq p\leq1\).

## 6. Fidelity

The process fidelity is:

\[
F_{\mathrm{process}}=
\frac{\operatorname{Tr}(J_1J_2)}{d^2}
\]

For qubits, \(d=2\).

The average gate fidelity is:

\[
F_{\mathrm{avg}}=
\frac{dF_{\mathrm{process}}+1}{d+1}
\]

## 7. Testing

Tests are located in:

`tests/test_process_tomography.py`

The tests cover channel validation, channel application, Choi construction,
chi conversion, Kraus reconstruction, fidelity calculations and
end-to-end process tomography.

## 8. Limitations

1. Single-qubit channels only.
2. Ideal output density matrices are used.
3. No finite-shot measurement simulation.
4. No measurement calibration.
5. No constrained reconstruction from noisy experimental data.
6. No hardware integration.
7. No uncertainty estimation.

## 9. Scientific Scope

This module provides a numerical framework for characterizing
single-qubit quantum channels. It does not claim experimental
hardware validation.
