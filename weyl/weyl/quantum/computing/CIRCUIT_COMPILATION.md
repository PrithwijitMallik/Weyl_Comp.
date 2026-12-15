
# Quantum Circuit Compilation

## Overview

Weyl's circuit compiler translates supported quantum circuits into a configurable native gate set.

The compiler is separate from circuit optimization:

- Optimization simplifies adjacent operations and removes identities.
- Compilation expresses supported operations using a selected set of native gates.

## Default native gate set

The default basis is:

- Hadamard (H)
- Phase (S)
- T gate
- CNOT

## Supported decompositions

The compiler supports these exact identities:

\[
Z=S^2
\]

\[
X=HZH
\]

\[
Y=SXS^\dagger
\]

\[
S=T^2
\]

Controlled-Z is decomposed as:

\[
CZ=(I\otimes H)\,CNOT\,(I\otimes H)
\]

SWAP is decomposed into three CNOT operations:

\[
SWAP=CNOT_{1,2}CNOT_{2,1}CNOT_{1,2}
\]

The implementation preserves the circuit's qubit ordering and operation targets.

## Example

```python
from weyl.quantum.computing import (
    QuantumCircuit,
    PAULI_X,
    compile_circuit,
    validate_compiled_circuit,
)

circuit = QuantumCircuit(1)
circuit.operations.append(("single", PAULI_X.copy(), 0))

compiled = compile_circuit(circuit)

print("Original operations:", len(circuit.operations))
print("Compiled operations:", len(compiled.operations))
print(validate_compiled_circuit(compiled))
```

## Verification

By default, compilation performs a numerical equivalence check using random normalized input states.

This is a useful regression check, not a formal mathematical proof of equivalence.

## Limitations

- Arbitrary rotation gates are not decomposed.
- No approximate synthesis is implemented.
- No hardware connectivity or coupling-map routing is implemented.
- No native pulse-level compilation is implemented.
- The compiler does not claim to optimize physical execution time.
- A decomposition may increase the number of operations.

A circuit with fewer abstract operations is not necessarily cheaper to execute on a particular quantum processor. Physical cost depends on the target hardware and its native operations.

## Scope

This is an initial gate-set compiler for Weyl's state-vector simulator. Future work may add rotation synthesis, hardware connectivity constraints, routing, and target-specific cost models.
