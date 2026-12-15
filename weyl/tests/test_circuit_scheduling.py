
import numpy as np
import pytest

from weyl.quantum.computing.circuits import QuantumCircuit
from weyl.quantum.computing.gates import (
    HADAMARD,
    PAULI_X,
    PAULI_Z,
)
from weyl.quantum.computing.multi_qubit_gates import CNOT, SWAP
from weyl.quantum.computing.circuit_scheduling import (
    schedule_circuit,
    flatten_schedule,
    validate_schedule,
    scheduled_circuit_depth,
    compare_scheduling_resources,
)


def test_independent_single_qubit_gates_share_layer():
    circuit = QuantumCircuit(2)
    circuit.add_single_qubit_gate(HADAMARD, 0)
    circuit.add_single_qubit_gate(PAULI_X, 1)

    layers = schedule_circuit(circuit)

    assert len(layers) == 1
    assert len(layers[0]) == 2


def test_gates_on_same_qubit_use_separate_layers():
    circuit = QuantumCircuit(1)
    circuit.add_single_qubit_gate(HADAMARD, 0)
    circuit.add_single_qubit_gate(PAULI_X, 0)

    layers = schedule_circuit(circuit)

    assert len(layers) == 2
    assert len(layers[0]) == 1
    assert len(layers[1]) == 1


def test_two_qubit_gate_blocks_both_targets():
    circuit = QuantumCircuit(3)
    circuit.add_two_qubit_gate(CNOT, (0, 1))
    circuit.add_single_qubit_gate(HADAMARD, 1)
    circuit.add_single_qubit_gate(PAULI_X, 2)

    layers = schedule_circuit(circuit)

    assert len(layers) == 2
    assert len(layers[0]) == 2
    assert len(layers[1]) == 1


def test_independent_two_qubit_gates_share_layer():
    circuit = QuantumCircuit(4)
    circuit.add_two_qubit_gate(CNOT, (0, 1))
    circuit.add_two_qubit_gate(SWAP, (2, 3))

    layers = schedule_circuit(circuit)

    assert len(layers) == 1
    assert len(layers[0]) == 2


def test_dependency_order_is_preserved():
    circuit = QuantumCircuit(2)
    circuit.add_single_qubit_gate(HADAMARD, 0)
    circuit.add_single_qubit_gate(PAULI_X, 1)
    circuit.add_two_qubit_gate(CNOT, (0, 1))
    circuit.add_single_qubit_gate(PAULI_Z, 0)

    layers = schedule_circuit(circuit)

    assert len(layers) == 3
    assert layers[0][0][2] == 0
    assert layers[0][1][2] == 1
    assert layers[1][0][0] == "two"
    assert layers[2][0][2] == 0


def test_scheduler_does_not_modify_original_circuit():
    circuit = QuantumCircuit(2)
    circuit.add_single_qubit_gate(HADAMARD, 0)
    circuit.add_single_qubit_gate(PAULI_X, 1)

    original_count = len(circuit.operations)
    original_first_gate = circuit.operations[0][1].copy()

    schedule_circuit(circuit)

    assert len(circuit.operations) == original_count
    assert np.allclose(circuit.operations[0][1], original_first_gate)


def test_flatten_schedule_preserves_operation_count():
    circuit = QuantumCircuit(3)
    circuit.add_single_qubit_gate(HADAMARD, 0)
    circuit.add_single_qubit_gate(PAULI_X, 1)
    circuit.add_two_qubit_gate(CNOT, (0, 2))

    layers = schedule_circuit(circuit)
    flattened = flatten_schedule(layers, 3)

    assert len(flattened.operations) == len(circuit.operations)


def test_flattened_schedule_is_equivalent():
    circuit = QuantumCircuit(3)
    circuit.add_single_qubit_gate(HADAMARD, 0)
    circuit.add_single_qubit_gate(PAULI_X, 1)
    circuit.add_two_qubit_gate(CNOT, (0, 2))

    layers = schedule_circuit(circuit)
    flattened = flatten_schedule(layers, 3)

    assert len(flattened.operations) == 3


def test_schedule_has_no_qubit_conflicts():
    circuit = QuantumCircuit(3)
    circuit.add_two_qubit_gate(CNOT, (0, 1))
    circuit.add_single_qubit_gate(HADAMARD, 2)

    layers = schedule_circuit(circuit)

    assert validate_schedule(layers, 3)


def test_conflicting_schedule_is_rejected():
    circuit = QuantumCircuit(2)
    circuit.add_single_qubit_gate(HADAMARD, 0)
    circuit.add_single_qubit_gate(PAULI_X, 0)

    conflicting = [[
        circuit.operations[0],
        circuit.operations[1],
    ]]

    assert not validate_schedule(conflicting, 2)


def test_empty_circuit_has_zero_depth():
    circuit = QuantumCircuit(2)

    layers = schedule_circuit(circuit)

    assert layers == []
    assert scheduled_circuit_depth(layers) == 0


def test_depth_comparison():
    circuit = QuantumCircuit(3)
    circuit.add_single_qubit_gate(HADAMARD, 0)
    circuit.add_single_qubit_gate(PAULI_X, 1)
    circuit.add_single_qubit_gate(PAULI_Z, 2)

    report = compare_scheduling_resources(circuit)

    assert report["operation_count"] == 3
    assert report["serial_depth"] == 3
    assert report["scheduled_depth"] == 1
    assert report["depth_reduction"] == 2
    assert report["depth_reduction_percent"] == pytest.approx(200 / 3)


def test_parallelism_factor():
    circuit = QuantumCircuit(2)
    circuit.add_single_qubit_gate(HADAMARD, 0)
    circuit.add_single_qubit_gate(PAULI_X, 1)

    report = compare_scheduling_resources(circuit)

    assert report["parallelism_factor"] == 2.0


def test_invalid_circuit_type():
    with pytest.raises(TypeError):
        schedule_circuit("invalid")


def test_invalid_verify_type():
    circuit = QuantumCircuit(1)

    with pytest.raises(TypeError):
        schedule_circuit(circuit, verify="yes")


def test_invalid_tolerance():
    circuit = QuantumCircuit(1)

    with pytest.raises(ValueError):
        schedule_circuit(circuit, tolerance=0)


def test_invalid_layer_type():
    with pytest.raises(TypeError):
        validate_schedule("invalid", 2)


def test_invalid_qubit_count():
    with pytest.raises(ValueError):
        validate_schedule([], 0)


def test_invalid_operation_type():
    circuit = QuantumCircuit(1)
    circuit.operations.append(("unknown", np.eye(2), 0))

    with pytest.raises(ValueError):
        schedule_circuit(circuit)


def test_invalid_gate_matrix():
    circuit = QuantumCircuit(1)
    circuit.operations.append(
        ("single", np.array([[1, 1], [0, 1]]), 0)
    )

    with pytest.raises(ValueError):
        schedule_circuit(circuit)


def test_invalid_target():
    circuit = QuantumCircuit(1)
    circuit.operations.append(("single", HADAMARD, 2))

    with pytest.raises(ValueError):
        schedule_circuit(circuit)


def test_resource_comparison_rejects_invalid_schedule():
    circuit = QuantumCircuit(1)
    circuit.add_single_qubit_gate(HADAMARD, 0)
    circuit.add_single_qubit_gate(PAULI_X, 0)

    invalid = [[circuit.operations[0], circuit.operations[1]]]

    with pytest.raises(ValueError):
        compare_scheduling_resources(circuit, invalid)


def test_empty_schedule_resource_report():
    circuit = QuantumCircuit(2)
    report = compare_scheduling_resources(circuit)

    assert report["operation_count"] == 0
    assert report["scheduled_depth"] == 0
    assert report["parallelism_factor"] == 0.0


def test_schedule_preserves_two_qubit_target_order():
    circuit = QuantumCircuit(2)
    circuit.add_two_qubit_gate(CNOT, (1, 0))

    layers = schedule_circuit(circuit)

    assert layers[0][0][2] == (1, 0)


def test_multiple_independent_layers():
    circuit = QuantumCircuit(4)
    circuit.add_single_qubit_gate(HADAMARD, 0)
    circuit.add_single_qubit_gate(HADAMARD, 1)
    circuit.add_single_qubit_gate(PAULI_X, 0)
    circuit.add_single_qubit_gate(PAULI_X, 1)

    layers = schedule_circuit(circuit)

    assert len(layers) == 2
    assert all(len(layer) == 2 for layer in layers)
