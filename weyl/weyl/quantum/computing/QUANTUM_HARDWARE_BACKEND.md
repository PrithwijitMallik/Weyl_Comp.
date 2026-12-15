# Quantum Hardware Backend Interface

## Overview

Weyl provides a standardized backend interface for executing quantum circuits. The interface separates circuit definitions from execution, allowing different simulation engines and future hardware providers to implement a common contract.

The initial implementation provides a local statevector simulator backend.

## Architecture

The backend interface consists of three components:

- **QuantumBackend:** Abstract contract for backend implementations.
- **BackendCapabilities:** Describes supported operation types, maximum qubit capacity, and execution modes.
- **BackendResult:** Standardized container for execution results.

`SimulatorBackend` implements this interface using Weyl's existing quantum circuit simulator and measurement functions.

## Execution modes

### Statevector execution

When `shots` is omitted, the backend returns the final quantum statevector.

```python
result = backend.run(circuit)

state = result.statevector
```

### Shot-based execution

When a positive shot count is supplied, the backend samples measurement outcomes.

```python
result = backend.run(circuit, shots=1000, seed=42)

counts = result.counts
```

A seed can be supplied for reproducible sampling.

## Example

```python
from weyl.quantum.computing.circuits import QuantumCircuit
from weyl.quantum.computing.gates import HADAMARD
from weyl.quantum.computing.multi_qubit_gates import CNOT
from weyl.quantum.computing.simulator_backend import SimulatorBackend

backend = SimulatorBackend(max_qubits=10)

circuit = QuantumCircuit(2)
circuit.add_single_qubit_gate(HADAMARD, 0)
circuit.add_two_qubit_gate(CNOT, (0, 1))

# Statevector execution
state_result = backend.run(circuit)

# Shot-based execution
measurement_result = backend.run(
    circuit,
    shots=1000,
    seed=42
)

print(state_result.statevector)
print(measurement_result.counts)
```

## Validation

The implementation has been validated through:

- Backend identity and capability checks.
- Circuit compatibility and qubit-capacity validation.
- Statevector correctness and normalization.
- Custom initial-state execution.
- Shot-count validation.
- Reproducible sampling.
- Bell-state preparation and correlated measurements.
- Execution metadata and standardized result conversion.
- Rejection of invalid non-unitary operations.

All 14 manual validation experiments passed. The targeted backend tests passed, the public API imported successfully, and the full project regression suite passed.

## Current limitations

This implementation provides a software interface and local simulator, not a connection to physical quantum hardware.

The following capabilities are not yet implemented:

- Physical quantum hardware provider integrations.
- Provider authentication and job submission.
- Hardware-specific qubit topology and routing.
- Provider-specific transpilation and native gate constraints.
- Hardware noise calibration and device execution.

These can be introduced through future backend implementations without changing the core interface.

## Design principle

The backend abstraction is intended to keep Weyl's circuit construction and scientific workflows independent of any particular execution provider. Future backends should implement the same contract and report their capabilities accurately.