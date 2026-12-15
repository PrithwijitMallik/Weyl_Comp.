
import numpy as np
import pytest

from weyl.quantum.computing.backend import (
    BackendCapabilities,
    BackendResult,
    QuantumBackend,
)
from weyl.quantum.computing.simulator_backend import SimulatorBackend
from weyl.quantum.computing.circuits import QuantumCircuit
from weyl.quantum.computing.gates import HADAMARD, PAULI_X
from weyl.quantum.computing.multi_qubit_gates import CNOT


def test_simulator_backend_name():
    backend = SimulatorBackend()

    assert backend.name == "weyl-statevector"


def test_simulator_backend_capabilities():
    backend = SimulatorBackend()
    capabilities = backend.capabilities

    assert capabilities.is_simulator is True
    assert capabilities.supports_statevector is True
    assert capabilities.supports_shots is True
    assert capabilities.max_qubits is None
    assert capabilities.supported_operation_types == (
        "single", "two", "multi"
    )


def test_backend_qubit_limit():
    backend = SimulatorBackend(max_qubits=3)

    circuit = QuantumCircuit(4)

    with pytest.raises(ValueError):
        backend.validate_circuit(circuit)


def test_backend_accepts_supported_circuit():
    backend = SimulatorBackend()
    circuit = QuantumCircuit(2)

    circuit.add_single_qubit_gate(HADAMARD, 0)
    circuit.add_two_qubit_gate(CNOT, (0, 1))

    assert backend.validate_circuit(circuit) is True


def test_statevector_execution():
    backend = SimulatorBackend()
    circuit = QuantumCircuit(1)

    circuit.add_single_qubit_gate(HADAMARD, 0)

    result = backend.run(circuit)

    expected = np.array(
        [1 / np.sqrt(2), 1 / np.sqrt(2)],
        dtype=complex,
    )

    assert isinstance(result, BackendResult)
    assert result.execution_mode == "statevector"
    assert result.backend_name == backend.name
    assert np.allclose(result.statevector, expected)
    assert result.counts is None
    assert result.shots is None


def test_default_initial_state():
    backend = SimulatorBackend()
    circuit = QuantumCircuit(1)

    result = backend.run(circuit)

    assert np.allclose(
        result.statevector,
        np.array([1, 0], dtype=complex),
    )


def test_custom_initial_state():
    backend = SimulatorBackend()
    circuit = QuantumCircuit(1)

    initial_state = np.array([0, 1], dtype=complex)

    result = backend.run(
        circuit,
        initial_state=initial_state,
    )

    assert np.allclose(result.statevector, initial_state)


def test_shot_execution():
    backend = SimulatorBackend()
    circuit = QuantumCircuit(1)

    circuit.add_single_qubit_gate(HADAMARD, 0)

    result = backend.run(circuit, shots=1000, seed=42)

    assert result.execution_mode == "shots"
    assert result.statevector is None
    assert result.shots == 1000
    assert sum(result.counts.values()) == 1000


def test_shot_execution_bitstrings():
    backend = SimulatorBackend()
    circuit = QuantumCircuit(2)

    circuit.add_single_qubit_gate(HADAMARD, 0)
    circuit.add_two_qubit_gate(CNOT, (0, 1))

    result = backend.run(circuit, shots=1000, seed=42)

    assert set(result.counts).issubset({"00", "11"})
    assert sum(result.counts.values()) == 1000


def test_shot_execution_reproducibility():
    backend = SimulatorBackend()
    circuit = QuantumCircuit(1)

    circuit.add_single_qubit_gate(HADAMARD, 0)

    first = backend.run(circuit, shots=1000, seed=123)
    second = backend.run(circuit, shots=1000, seed=123)

    assert first.counts == second.counts


def test_result_metadata():
    backend = SimulatorBackend()
    circuit = QuantumCircuit(2)

    result = backend.run(circuit)

    assert result.metadata["number_of_qubits"] == 2
    assert result.metadata["number_of_operations"] == 0
    assert result.metadata["execution_time_seconds"] >= 0
    assert result.metadata["python_version"]
    assert result.metadata["numpy_version"]


def test_shot_metadata():
    backend = SimulatorBackend()
    circuit = QuantumCircuit(1)

    result = backend.run(circuit, shots=100, seed=42)

    assert result.metadata["seed"] == 42


def test_invalid_shots_zero():
    backend = SimulatorBackend()

    with pytest.raises(ValueError):
        backend.run(QuantumCircuit(1), shots=0)


def test_invalid_shots_negative():
    backend = SimulatorBackend()

    with pytest.raises(ValueError):
        backend.run(QuantumCircuit(1), shots=-5)


def test_invalid_shots_boolean():
    backend = SimulatorBackend()

    with pytest.raises(ValueError):
        backend.run(QuantumCircuit(1), shots=True)


def test_invalid_seed():
    backend = SimulatorBackend()

    with pytest.raises(ValueError):
        backend.run(QuantumCircuit(1), seed=1.5)


def test_invalid_initial_state_dimension():
    backend = SimulatorBackend()

    with pytest.raises(ValueError):
        backend.run(
            QuantumCircuit(2),
            initial_state=np.array([1, 0], dtype=complex),
        )


def test_invalid_initial_state_normalization():
    backend = SimulatorBackend()

    with pytest.raises(ValueError):
        backend.run(
            QuantumCircuit(1),
            initial_state=np.array([2, 0], dtype=complex),
        )


def test_invalid_max_qubits():
    with pytest.raises(ValueError):
        SimulatorBackend(max_qubits=0)


def test_backend_rejects_nonunitary_operation():
    backend = SimulatorBackend()
    circuit = QuantumCircuit(1)

    circuit.operations.append(
        ("single", np.array([[2, 0], [0, 2]], dtype=complex), 0)
    )

    with pytest.raises(ValueError):
        backend.validate_circuit(circuit)


def test_backend_rejects_unknown_operation():
    backend = SimulatorBackend()
    circuit = QuantumCircuit(1)

    circuit.operations.append(("unknown", np.eye(2), 0))

    with pytest.raises(ValueError):
        backend.validate_circuit(circuit)


def test_backend_rejects_malformed_two_qubit_operation():
    backend = SimulatorBackend()
    circuit = QuantumCircuit(3)

    circuit.operations.append(
        ("two", np.eye(8, dtype=complex), (0, 1, 2))
    )

    with pytest.raises(ValueError):
        backend.validate_circuit(circuit)


def test_backend_result_dictionary():
    backend = SimulatorBackend()
    circuit = QuantumCircuit(1)

    result = backend.run(circuit)
    data = result.as_dict()

    assert data["backend_name"] == backend.name
    assert data["execution_mode"] == "statevector"
    assert data["statevector"] is not None
    assert data["counts"] is None


def test_backend_result_rejects_invalid_mode():
    with pytest.raises(ValueError):
        BackendResult(
            backend_name="test",
            execution_mode="invalid",
        )


def test_backend_result_rejects_inconsistent_counts():
    with pytest.raises(ValueError):
        BackendResult(
            backend_name="test",
            execution_mode="shots",
            counts={"0": 10},
            shots=20,
        )


def test_backend_result_rejects_unnormalized_state():
    with pytest.raises(ValueError):
        BackendResult(
            backend_name="test",
            execution_mode="statevector",
            statevector=np.array([2, 0], dtype=complex),
        )


def test_abstract_backend_cannot_be_instantiated():
    with pytest.raises(TypeError):
        QuantumBackend()


def test_backend_capabilities_defaults():
    capabilities = BackendCapabilities()

    assert capabilities.max_qubits is None
    assert capabilities.supports_statevector is True
    assert capabilities.supports_shots is True
    assert capabilities.is_simulator is False


def test_multi_qubit_operation_execution():
    backend = SimulatorBackend()
    circuit = QuantumCircuit(2)

    circuit.add_single_qubit_gate(HADAMARD, 0)
    circuit.add_two_qubit_gate(CNOT, (0, 1))

    result = backend.run(circuit)

    expected = np.array(
        [1 / np.sqrt(2), 0, 0, 1 / np.sqrt(2)],
        dtype=complex,
    )

    assert np.allclose(result.statevector, expected)
