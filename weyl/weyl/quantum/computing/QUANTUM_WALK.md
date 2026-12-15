# Discrete-Time Quantum Walk

**Module:** `weyl.quantum.computing.quantum_walk`  
**Feature:** One-dimensional discrete-time quantum walk  
**Status:** Initial implementation complete; further scientific validation planned.

## 1. Overview

A discrete-time quantum walk (DTQW) is the quantum-mechanical analogue of a classical random walk.

Unlike a classical walker, which moves according to probabilities, a quantum walker evolves through complex probability amplitudes. These amplitudes can interfere constructively or destructively, producing probability distributions that differ significantly from classical random walks.

Weyl implements a one-dimensional discrete-time quantum walk using a state-vector representation.

## 2. Mathematical Model

The walker has two degrees of freedom:

- Position: a discrete lattice indexed by integer \(x\).
- Coin: a two-dimensional quantum system representing left and right movement.

The coin basis states are:

\[
|0\rangle=|L\rangle,\qquad |1\rangle=|R\rangle
\]

The general state is:

\[
|\Psi\rangle =
\sum_x \left(
a_x|x,L\rangle+b_x|x,R\rangle
\right)
\]

where \(a_x\) and \(b_x\) are complex probability amplitudes.

The probability of observing the walker at position \(x\) is:

\[
P(x)=|a_x|^2+|b_x|^2
\]

The total probability must satisfy:

\[
\sum_x P(x)=1
\]

## 3. Coin Operator

Weyl currently uses the Hadamard coin operator:

\[
H=\frac{1}{\sqrt{2}}
\begin{pmatrix}
1&1\\
1&-1
\end{pmatrix}
\]

It acts on the coin state independently at each position.

For the amplitudes at position \(x\):

\[
\begin{pmatrix}
a'_x\\
b'_x
\end{pmatrix}
=
H
\begin{pmatrix}
a_x\\
b_x
\end{pmatrix}
\]

## 4. Conditional Shift Operator

After the coin operation, the walker moves according to its coin state:

\[
S|x,L\rangle=|x-1,L\rangle
\]

\[
S|x,R\rangle=|x+1,R\rangle
\]

The complete one-step evolution operator is:

\[
U=S(I\otimes H)
\]

After \(t\) steps:

\[
|\Psi_t\rangle=U^t|\Psi_0\rangle
\]

## 5. Initial State

The default initial position is:

\[
x_0=0
\]

The default initial coin state is:

\[
|\psi_c\rangle=
\frac{|L\rangle+i|R\rangle}{\sqrt{2}}
\]

The imaginary relative phase contributes to the interference behavior of the walk.

The implementation also accepts a custom normalized two-component complex coin state.

## 6. Numerical Implementation

The simulation uses a NumPy complex-valued array with dimensions:

\[
(N_{\text{positions}},2)
\]

Each row stores the left and right amplitudes at one position.

The position range expands to:

\[
x_0-N\leq x\leq x_0+N
\]

where \(N\) is the requested number of steps.

Each iteration performs:

1. Hadamard coin operation.
2. Conditional position shift.
3. State-vector storage.
4. Probability-distribution calculation.

The implementation stores the state and probability distribution at every time step.

This allows later analysis of the walk's temporal evolution.

## 7. Public API

```python
from weyl.quantum.computing import simulate_quantum_walk

result = simulate_quantum_walk(
    number_of_steps=50,
    initial_position=0
)
```

The function returns a dictionary containing:

| Key | Description |
|---|---|
| `positions` | Position lattice |
| `probability_history` | Probability distributions at every step |
| `state_history` | Complex state vectors at every step |
| `final_state` | Final complex state |
| `final_probabilities` | Final position probabilities |
| `number_of_steps` | Number of simulated steps |
| `initial_position` | Starting position |

## 8. Validation and Testing

The initial automated test suite checks:

- Zero-step evolution.
- Correct one-step probability distribution.
- Conservation of total probability.
- Symmetry of the default probability distribution.
- Translation of the initial position.
- Rejection of invalid step counts.
- Rejection of unnormalized initial coin states.

The probability normalization condition is:

\[
\sum_x P(x,t)=1
\]

for every simulated time step.

Numerical calculations use floating-point arithmetic, so extremely small deviations from exact normalization are expected.

## 9. Current Limitations

The current implementation is an initial one-dimensional model.

It does not yet include:

- Alternative coin operators.
- Higher-dimensional quantum walks.
- Multiple walkers or interacting particles.
- Position-dependent coin operations.
- Disorder and decoherence.
- Experimental quantum-walk comparisons.
- Circuit-based implementation.
- Analytical comparison with known quantum-walk distributions.

The current implementation should not be interpreted as a complete quantum-walk research framework.

## 10. Future Development

Potential extensions include:

1. Generalized coin operators.
2. Biased and position-dependent walks.
3. Decoherence and noise models.
4. Quantum-walk visualization.
5. Analytical and numerical comparisons.
6. Performance benchmarking against alternative implementations.

These extensions will be considered after the current implementation has undergone broader validation.

---

**Weyl Computation**  
*An open-source computational laboratory for mathematical and physical modelling.*
