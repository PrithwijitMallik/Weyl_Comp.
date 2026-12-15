# Grover's Quantum Search Algorithm

## 1. Overview

Weyl Computation implements Grover's quantum search algorithm using a state-vector simulator.

Grover's algorithm searches an unstructured search space of \(N\) possible states for one or more marked states.

A classical unstructured search requires \(O(N)\) oracle queries in the worst case. Grover's algorithm can achieve a quadratic query-complexity improvement, requiring approximately \(O(\sqrt{N})\) oracle queries.

This is a query-complexity advantage, not a guarantee of faster wall-clock execution.

## 2. Mathematical Foundation

### 2.1 Initial Superposition

For \(n\) qubits, the search space contains:

\[
N=2^n
\]

computational basis states.

The initial uniform superposition is:

\[
|s\rangle=\frac{1}{\sqrt{N}}
\sum_{x=0}^{N-1}|x\rangle.
\]

Each state initially has probability \(1/N\).

### 2.2 Oracle Operator

The Grover oracle marks selected computational basis states by changing their amplitude signs:

\[
O|x\rangle=
\begin{cases}
-|x\rangle & x\text{ is marked},\\
|x\rangle & x\text{ is unmarked}.
\end{cases}
\]

The oracle is a unitary phase-flip operation.

### 2.3 Diffusion Operator

