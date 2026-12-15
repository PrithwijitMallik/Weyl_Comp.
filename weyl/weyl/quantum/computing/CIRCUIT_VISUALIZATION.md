
# Quantum Circuit Visualization

## Overview

Weyl provides a Matplotlib-based visualization function for inspecting quantum circuits.

The visualization represents qubits as horizontal wires and circuit operations as labelled gate boxes.

## Supported Gates

### Single-qubit gates

| Gate | Label |
|---|---|
| Identity | I |
| Pauli-X | X |
| Pauli-Y | Y |
| Pauli-Z | Z |
| Hadamard | H |
| Phase-S | S |

### Two-qubit gates

| Gate | Label |
|---|---|
| Controlled-NOT | CNOT |
| Controlled-Z | CZ |
| SWAP | SWAP |

Unknown unitary gates are represented by the label `U`.

## Usage

```python
from weyl.quantum.computing import (
    QuantumCircuit,
    HADAMARD,
    CNOT,
    plot_quantum_circuit,
)

circuit = QuantumCircuit(2)

circuit.add_single_qubit_gate(HADAMARD, 0)
circuit.add_two_qubit_gate(CNOT, (0, 1))

fig, ax = plot_quantum_circuit(circuit)
```

The function returns a Matplotlib figure and axes object.

The caller can display, save, or further customize the returned figure.

## Implementation

The visualization module:

1. Reads the operations stored in a `QuantumCircuit`.
2. Identifies standard gates by comparing their matrices.
3. Draws horizontal wires for individual qubits.
4. Places gate labels at their corresponding operation positions.
5. Connects the two qubits involved in a two-qubit operation.

## Testing

Automated tests are located in:

`tests/test_visualization.py`

The tests cover:

- Standard gate identification.
- Unknown gate identification.
- Empty circuit visualization.
- Single-qubit circuit visualization.
- Two-qubit circuit visualization.
- Invalid circuit input.

The visualization tests passed, and the complete project regression suite passed with 232 tests.

## Current Limitations

- Controlled gates are not yet drawn using conventional control-dot and target symbols.
- The visualization is static rather than animated.
- Measurement symbols and classical registers are not yet supported.
- Circuit execution progress is not displayed.
- The visualization currently uses Matplotlib.

## Future Development

Potential extensions include:

- Conventional quantum circuit notation.
- Measurement and classical-register symbols.
- Circuit execution and state evolution visualization.
- Interactive circuit inspection.
- Integration with the Weyl user interface.
