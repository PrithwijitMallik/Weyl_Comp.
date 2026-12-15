
# Quantum Circuit Noise Integration

## Overview

Weyl provides density-matrix simulation for quantum circuits, including
single-qubit and two-qubit unitary gates.

Unlike statevector simulation, density matrices represent both pure
and mixed quantum states.

This enables the simulation of noise and decoherence-like quantum
channels.

## Mathematical model

A pure state vector is converted into a density matrix:

\[
\rho = |\psi\rangle\langle\psi|
\]

A unitary gate transforms the density matrix according to:

\[
\rho' = U\rho U^\dagger
\]

A general quantum channel is represented using Kraus operators:

\[
\rho' = \sum_k K_k\rho K_k^\dagger
\]

The Kraus operators satisfy:

\[
\sum_k K_k^\dagger K_k = I
\]

This completeness condition ensures trace preservation.

## Supported noise channels

### Bit-flip noise

\[
E(\rho)=(1-p)\rho+pX\rho X
\]

### Phase-flip noise

\[
E(\rho)=(1-p)\rho+pZ\rho Z
\]

### Depolarizing noise

\[
E(\rho)=(1-p)\rho+
\frac{p}{3}(X\rho X+Y\rho Y+Z\rho Z)
\]

Here, \(p\) is the probability parameter between zero and one.

## Noise placement

Noise is applied after each circuit gate, independently to every
qubit targeted by that gate.

For example, a two-qubit gate receives the configured noise channels
on both of its target qubits.

Noise is not currently applied during idle periods or between
unrelated gates.

## Basic usage

```python
from weyl.quantum.computing import (
    QuantumCircuit,
    HADAMARD,
    CNOT,
    create_noise_model,
    simulate_noisy_circuit,
)

circuit = QuantumCircuit(2)

circuit.add_single_qubit_gate(HADAMARD, 0)
circuit.add_two_qubit_gate(CNOT, (0, 1))

noise = create_noise_model(
    bit_flip=0.01,
    phase_flip=0.01,
    depolarizing=0.02,
)

result = simulate_noisy_circuit(
    circuit,
    noise_model=noise,
)

print(result)
```

## Comparing ideal and noisy execution

```python
from weyl.quantum.computing import (
    compare_ideal_and_noisy_circuits,
)

comparison = compare_ideal_and_noisy_circuits(
    circuit,
    noise_model=noise,
)

print("Fidelity:", comparison["fidelity"])
print("Ideal purity:", comparison["ideal_purity"])
print("Noisy purity:", comparison["noisy_purity"])
print("Trace distance:", comparison["trace_distance"])
```

## Interpretation

Fidelity measures the similarity between the ideal and noisy states.

Purity is calculated using:

\[
\operatorname{Tr}(\rho^2)
\]

A pure state has purity one. A mixed state generally has lower purity.

Trace distance is:

\[
D(\rho,\sigma)=\frac{1}{2}\operatorname{Tr}|\rho-\sigma|
\]

It measures distinguishability between quantum states.

## Limitations

- Density-matrix simulation requires memory proportional to \(4^n\)
  for \(n\) qubits.
- Noise is applied after gates, not during idle periods.
- Gate durations and hardware calibration are not modelled.
- The current implementation does not include measurement noise.
- Correlated multi-qubit noise channels are not implemented.
- The simulator does not model a particular physical quantum device.

The noise models are mathematical channels, not calibrated hardware
noise measurements.
