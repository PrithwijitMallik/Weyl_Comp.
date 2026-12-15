# Quantum Circuit Optimization

## Overview

Weyl provides an initial quantum circuit optimizer that reduces redundant
operations while preserving the mathematical action of a circuit.

The optimizer works with the existing `QuantumCircuit` representation and
does not modify the original circuit.

## Implemented transformations

### 1. Identity removal

An identity gate does not change a quantum state:

\[
I|\psi\rangle=|\psi\rangle
\]

Identity operations are removed.

### 2. Adjacent gate combination

For two consecutive gates acting on the same qubits, the combined
operation is:

\[
U_{\mathrm{combined}}=U_2U_1
\]

The order matters because quantum matrix multiplication is not generally
commutative.

### 3. Inverse cancellation

If two consecutive operations satisfy:

\[
U_2U_1=I
\]

both operations can be removed.

Examples include:

\[
HH=I
\]

\[
XX=I
\]

\[
ZZ=I
\]

\[
SS^\dagger=I
\]

The optimizer applies numerical tolerance when identifying identity
matrices.

### 4. Two-qubit operations

Two-qubit operations are combined only when their ordered target tuples
match exactly.

For example, operations targeting `(0, 1)` are not automatically
combined with operations targeting `(1, 0)`.

## Usage

```python
from weyl.quantum.computing.circuits import QuantumCircuit
from weyl.quantum.computing.gates import HADAMARD, PAULI_X
from weyl.quantum.computing.circuit_optimization import (
    optimize_circuit,
    circuits_equivalent,
    compare_circuit_optimization,
)

circuit = QuantumCircuit(1)

circuit.add_single_qubit_gate(HADAMARD, 0)
circuit.add_single_qubit_gate(HADAMARD, 0)
circuit.add_single_qubit_gate(PAULI_X, 0)

optimized = optimize_circuit(circuit)

print("Original operations:", len(circuit.operations))
print("Optimized operations:", len(optimized.operations))

print(
    "Equivalent:",
    circuits_equivalent(circuit, optimized)
)

report = compare_circuit_optimization(circuit)

print(report)