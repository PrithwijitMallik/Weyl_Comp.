# Quantum Counting

## Overview

Quantum Counting estimates the number of marked computational basis
states in a search space.

It combines Grover's amplitude amplification with Quantum Phase
Estimation (QPE).

For a search space of size:

\[
N = 2^n
\]

and \(M\) marked states, define:

\[
\sin^2(\theta) = \frac{M}{N}
\]

The Grover operator is:

\[
G = D O
\]

where:

- \(O\) is the phase oracle.
- \(D\) is the diffusion operator.

Its two relevant eigenvalues are:

\[
e^{+2i\theta}, \qquad e^{-2i\theta}
\]

The corresponding phase estimates are complementary.

## Estimating the number of marked states

If phase estimation returns a phase \(\phi\), then:

\[
\boxed{
M = N\sin^2(\pi\phi)
}
\]

Because the two eigenphases are complementary, the implementation
folds the phase into the interval from zero to one half:

\[
\phi_f = \min(\phi,1-\phi)
\]

and calculates:

\[
\boxed{
\hat M = N\sin^2(\pi\phi_f)
}
\]

## Circuit architecture

The circuit contains:

1. A counting register.
2. A search register.
3. Hadamard gates preparing uniform superpositions.
4. Controlled powers of the Grover operator.
5. An inverse Quantum Fourier Transform on the counting register.

For \(m\) counting qubits, the controlled powers are:

\[
G,\ G^2,\ G^4,\ \ldots,\ G^{2^{m-1}}
\]

The simulator uses qubit 0 as the most significant qubit.

The counting register occupies the first \(m\) qubits. The search
register occupies the remaining qubits.

## Python example

```python
from weyl.quantum.computing import (
    simulate_quantum_counting,
    sample_quantum_counting,
)

# Four possible search states.
# State 1 is marked.
result = simulate_quantum_counting(
    number_of_search_qubits=2,
    marked_states=[1],
    number_of_counting_qubits=5,
)

print("Estimated marked states:")
print(result["estimated_marked_states"])

print("Most likely phase:")
print(result["most_likely_phase"])

print("Counting probabilities:")
print(result["probabilities"])

# Repeat the experiment with 1000 shots.
sampled = sample_quantum_counting(
    number_of_search_qubits=2,
    marked_states=[1],
    number_of_counting_qubits=5,
    shots=1000,
    seed=42,
)

print("Sample mean:", sampled["sample_mean"])
print("Sample standard deviation:", sampled["sample_std"])