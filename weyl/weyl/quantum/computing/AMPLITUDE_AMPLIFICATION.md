# Quantum Amplitude Amplification

## Overview

Quantum amplitude amplification is a generalization of Grover's
search algorithm. It increases the total probability associated with
a set of marked computational-basis states.

Unlike the standard Grover algorithm, the initial state does not have
to be uniform. The reflection is constructed about the supplied
normalized initial state.

## Mathematical formulation

Let the normalized initial state be

\[
|\psi\rangle = \sum_x a_x |x\rangle.
\]

Let \(M\) denote the set of marked basis states. The phase oracle is

\[
O|x\rangle =
\begin{cases}
-|x\rangle & x \in M,\\
 |x\rangle & x \notin M.
\end{cases}
\]

The reflection about the initial state is

\[
R_\psi = 2|\psi\rangle\langle\psi| - I.
\]

One amplification iteration is

\[
Q = R_\psi O.
\]

Repeated application of \(Q\) rotates amplitude toward the marked
subspace. The total marked probability is

\[
P_M = \sum_{x\in M}|a_x|^2.
\]

When the initial marked probability is between zero and one, an
iteration count can be estimated from

\[
\theta = \arcsin(\sqrt{P_M}),
\qquad
k \approx \frac{\pi}{4\theta}-\frac12.
\]

This estimate is rounded to a non-negative integer. The best
iteration count depends on the initial marked probability.

## Implementation

The module provides:

- `build_phase_oracle`
- `apply_phase_oracle`
- `build_reflection_operator`
- `apply_reflection`
- `amplitude_amplification`
- `sample_amplified_state`
- `run_amplitude_amplification`

The simulator uses NumPy statevectors and dense operators where
operators are explicitly requested.

## Example

```python
import numpy as np

from weyl.quantum.computing.amplitude_amplification import (
    amplitude_amplification,
    run_amplitude_amplification,
)

initial_state = np.ones(8, dtype=complex) / np.sqrt(8)

result = amplitude_amplification(
    initial_state,
    marked_indices=[3],
)

print("Iterations:", result["iterations"])
print("Initial marked probability:", result["initial_marked_probability"])
print("Final marked probability:", result["marked_probability"])

sampled = run_amplitude_amplification(
    initial_state,
    marked_indices=[3],
    shots=1000,
    seed=42,
)

print("Measurement counts:", sampled["counts"])