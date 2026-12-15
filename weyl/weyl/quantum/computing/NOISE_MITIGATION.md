
# Quantum Noise Characterization and Mitigation

## 1. Overview

This module provides numerical tools for studying single-qubit quantum
noise and investigating mathematical noise-mitigation techniques.

Implemented capabilities:

- Pauli noise channels
- Bit-flip, phase-flip and depolarizing noise
- Bloch-vector representation
- Quantum-state fidelity
- State purity
- Pauli-channel error-rate estimation
- Inverse Pauli noise maps
- Zero-noise extrapolation

## 2. Pauli Noise Model

A general single-qubit Pauli channel is:

\[
\mathcal{E}(\rho)=
p_I\rho+p_XX\rho X+p_YY\rho Y+p_ZZ\rho Z
\]

where:

\[
p_I+p_X+p_Y+p_Z=1
\]

The probabilities must be nonnegative.

## 3. Specific Noise Channels

### Bit-flip noise

\[
\mathcal{E}(\rho)=(1-p)\rho+pX\rho X
\]

### Phase-flip noise

\[
\mathcal{E}(\rho)=(1-p)\rho+pZ\rho Z
\]

### Depolarizing noise

\[
\mathcal{E}(\rho)=(1-p)\rho+p\frac{I}{2}
\]

## 4. Bloch Representation

A single-qubit density matrix can be expressed as:

\[
\rho=\frac12(I+xX+yY+zZ)
\]

The Bloch vector is:

\[
\vec r=(x,y,z)
\]

Physical single-qubit states satisfy:

\[
x^2+y^2+z^2\leq1
\]

## 5. State Fidelity

The module calculates Uhlmann fidelity:

\[
F(\rho,\sigma)=
\left(
\operatorname{Tr}
\sqrt{\sqrt{\rho}\sigma\sqrt{\rho}}
\right)^2
\]

Fidelity ranges from zero to one.

## 6. Pauli Error Estimation

For a Pauli channel, the Pauli-basis chi matrix is diagonal.

Its diagonal entries correspond to:

\[
(p_I,p_X,p_Y,p_Z)
\]

The estimator rejects non-diagonal chi matrices because they
represent more general processes.

## 7. Inverse Noise Mitigation

For a Pauli channel, the Bloch components transform as:

\[
x'=[1-2(p_Y+p_Z)]x
\]

\[
y'=[1-2(p_X+p_Z)]y
\]

\[
z'=[1-2(p_X+p_Y)]z
\]

The implementation algebraically reverses these transformations.

This inverse is not generally a completely positive quantum channel.
It may amplify statistical errors or produce a nonphysical matrix.

The implementation reports whether the reconstructed matrix
passes density-matrix validation.

## 8. Zero-Noise Extrapolation

Zero-noise extrapolation estimates an observable at zero noise.

The polynomial model is:

\[
E(\lambda)=a_0+a_1\lambda+\cdots+a_n\lambda^n
\]

The zero-noise estimate is:

\[
E(0)=a_0
\]

The method fits supplied expectation values at different noise scales.

The user must supply meaningful noise-scaled data. The numerical
routine does not itself implement hardware pulse folding or guarantee
that a particular noise-scaling procedure is physically realizable.

## 9. Testing

Tests are located in:

`tests/test_noise_mitigation.py`

Coverage includes noise channels, Bloch-vector transformations,
fidelity, purity, error-rate estimation, inverse mitigation and
zero-noise extrapolation.

## 10. Limitations

1. Single-qubit channels only.
2. Ideal numerical simulations.
3. No finite-shot measurement simulation.
4. No hardware calibration.
5. No pulse-level noise scaling.
6. Inverse maps may produce nonphysical states.
7. Zero-noise extrapolation depends on the supplied scaling model.
8. No statistical uncertainty estimation.

## 11. Scientific Scope

The module provides numerical tools for studying noise and
mitigation methods. It does not demonstrate experimental hardware
performance or fault-tolerant quantum computation.
