
import numpy as np

from weyl.quantum.computing.circuits import QuantumCircuit
from weyl.quantum.computing.gates import HADAMARD, PAULI_X
from weyl.quantum.computing.multi_qubit_gates import CNOT

from weyl.quantum.computing.simulator_backend import SimulatorBackend
from weyl.quantum.computing.backend import BackendResult


def check(condition, message):
    if not condition:
        raise AssertionError(message)

    print(f"PASS: {message}")


backend = SimulatorBackend()


# Experiment 1: Backend identity
check(
    backend.name == "weyl-statevector",
    "Local simulator backend has the correct identity",
)


# Experiment 2: Backend capabilities
capabilities = backend.capabilities

check(
    capabilities.is_simulator
    and capabilities.supports_statevector
    and capabilities.supports_shots,
    "Backend capabilities are correctly reported",
)


# Experiment 3: Circuit compatibility
circuit = QuantumCircuit(1)
circuit.add_single_qubit_gate(HADAMARD, 0)

check(
    backend.validate_circuit(circuit),
    "Valid circuits pass backend compatibility validation",
)


# Experiment 4: Statevector execution
result = backend.run(circuit)

expected = np.array(
    [1 / np.sqrt(2), 1 / np.sqrt(2)],
    dtype=complex,
)

check(
    isinstance(result, BackendResult)
    and result.execution_mode == "statevector"
    and np.allclose(result.statevector, expected),
    "Hadamard circuit returns the correct statevector",
)


# Experiment 5: State normalization
check(
    np.isclose(np.linalg.norm(result.statevector), 1.0),
    "Backend preserves statevector normalization",
)


# Experiment 6: Custom initial state
initial_state = np.array([0, 1], dtype=complex)

x_circuit = QuantumCircuit(1)
x_circuit.add_single_qubit_gate(PAULI_X, 0)

custom_result = backend.run(
    x_circuit,
    initial_state=initial_state,
)

check(
    np.allclose(
        custom_result.statevector,
        np.array([1, 0], dtype=complex),
    ),
    "Backend executes circuits from custom initial states",
)


# Experiment 7: Shot-based execution
shot_result = backend.run(
    circuit,
    shots=5000,
    seed=42,
)

check(
    shot_result.execution_mode == "shots"
    and sum(shot_result.counts.values()) == 5000,
    "Shot-based execution returns the requested number of samples",
)


# Experiment 8: Reproducible measurement
repeat_result = backend.run(
    circuit,
    shots=5000,
    seed=42,
)

check(
    shot_result.counts == repeat_result.counts,
    "Identical seeds produce identical measurement counts",
)


# Experiment 9: Bell-state execution
bell_circuit = QuantumCircuit(2)

bell_circuit.add_single_qubit_gate(HADAMARD, 0)
bell_circuit.add_two_qubit_gate(CNOT, (0, 1))

bell_result = backend.run(bell_circuit)

bell_expected = np.array(
    [1 / np.sqrt(2), 0, 0, 1 / np.sqrt(2)],
    dtype=complex,
)

check(
    np.allclose(bell_result.statevector, bell_expected),
    "Backend correctly executes a Bell-state circuit",
)


# Experiment 10: Bell-state measurement
bell_measurement = backend.run(
    bell_circuit,
    shots=5000,
    seed=123,
)

check(
    set(bell_measurement.counts).issubset({"00", "11"})
    and sum(bell_measurement.counts.values()) == 5000,
    "Bell-state measurements produce only correlated outcomes",
)


# Experiment 11: Qubit capacity enforcement
limited_backend = SimulatorBackend(max_qubits=2)

try:
    limited_backend.run(QuantumCircuit(3))
except ValueError:
    capacity_rejected = True
else:
    capacity_rejected = False

check(
    capacity_rejected,
    "Backend rejects circuits exceeding its qubit capacity",
)


# Experiment 12: Execution metadata
check(
    result.metadata["number_of_qubits"] == 1
    and result.metadata["number_of_operations"] == 1
    and result.metadata["execution_time_seconds"] >= 0,
    "Execution metadata is correctly populated",
)


# Experiment 13: Standardized result conversion
result_dictionary = result.as_dict()

check(
    result_dictionary["backend_name"] == backend.name
    and result_dictionary["execution_mode"] == "statevector"
    and result_dictionary["statevector"] is not None,
    "Backend results convert to the standardized dictionary format",
)


# Experiment 14: Invalid circuit rejection
invalid_circuit = QuantumCircuit(1)

invalid_circuit.operations.append(
    ("single", np.array([[2, 0], [0, 2]], dtype=complex), 0)
)

try:
    backend.run(invalid_circuit)
except ValueError:
    invalid_rejected = True
else:
    invalid_rejected = False

check(
    invalid_rejected,
    "Backend rejects non-unitary circuit operations",
)


print("\nAll 14 hardware backend validation experiments passed.")
