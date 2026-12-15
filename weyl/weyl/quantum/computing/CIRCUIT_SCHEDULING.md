
# Quantum Circuit Scheduling

## Overview

Quantum circuit scheduling organizes operations into layers so independent gates can execute in parallel.

Weyl uses an ASAP (As Soon As Possible) scheduling strategy.

## Scheduling rules

1. Each operation must be unitary and have valid qubit targets.
2. Operations sharing a qubit must remain in their original relative order.
3. Operations acting on disjoint qubits may share a layer.
4. Two-qubit operations occupy both target qubits for their entire layer.
5. The scheduler does not modify the original circuit.

## Example

```python
from weyl.quantum.computing import (
    QuantumCircuit,
    HADAMARD,
    PAULI_X,
    schedule_circuit,
    compare_scheduling_resources,
)

circuit = QuantumCircuit(2)
circuit.add_single_qubit_gate(HADAMARD, 0)
circuit.add_single_qubit_gate(PAULI_X, 1)

layers = schedule_circuit(circuit)

print("Scheduled depth:", len(layers))
print(compare_scheduling_resources(circuit))
```

Both gates act on separate qubits, so they can occupy one layer.

## Complexity

The current implementation processes operations in their original order and tracks the most recently assigned layer for each qubit.

For a circuit with N operations, the scheduling procedure has approximately O(N) scheduling overhead, excluding matrix validation and optional numerical equivalence verification.

## Limitations

- No hardware connectivity constraints.
- No routing or SWAP insertion.
- No measurement scheduling.
- No classical control dependencies.
- No gate-duration or hardware calibration model.
- No pulse-level scheduling.
- No optimality guarantee for hardware-specific execution.

The reported depth is a logical gate-layer depth, not a physical execution time.
