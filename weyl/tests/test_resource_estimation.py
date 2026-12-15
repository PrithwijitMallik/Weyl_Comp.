
import numpy as np
import pytest

from weyl.quantum.computing.resource_estimation import (
    count_gates,
    estimate_circuit_depth,
    estimate_statevector_memory_bytes,
    estimate_measurement_resources,
    estimate_circuit_resources,
    estimate_qubit_scaling,
    compare_circuit_resources,
    format_resource_report,
)

class MockCircuit:
    def __init__(self, number_of_qubits, operations):
        self.number_of_qubits = number_of_qubits
        self.operations = operations

def test_count_gates():
    operations = [
        ("H", 0),
        ("X", 1),
        ("H", 2),
        ("CNOT", 0, 1),
    ]

    assert count_gates(operations) == {
        "H": 2,
        "X": 1,
        "CNOT": 1,
    }

def test_count_gates_from_dictionary_operations():
    operations = [
        {"gate": "H", "target": 0},
        {"name": "CNOT", "qubits": [0, 1]},
    ]

    assert count_gates(operations) == {
        "H": 1,
        "CNOT": 1,
    }

def test_count_gates_from_circuit():
    circuit = MockCircuit(2, [("H", 0), ("X", 1)])
    assert count_gates(circuit) == {"H": 1, "X": 1}

def test_count_gates_empty():
    assert count_gates([]) == {}

def test_empty_circuit_depth():
    assert estimate_circuit_depth([]) == 0

def test_sequential_single_qubit_depth():
    operations = [
        ("H", 0),
        ("X", 0),
        ("Z", 0),
    ]

    assert estimate_circuit_depth(operations) == 3

def test_parallel_disjoint_operations():
    operations = [
        ("H", 0),
        ("X", 1),
        ("Z", 2),
    ]

    assert estimate_circuit_depth(operations) == 1

def test_two_qubit_operation_depth():
    operations = [
        ("H", 0),
        ("H", 1),
        ("CNOT", 0, 1),
        ("X", 2),
    ]

    assert estimate_circuit_depth(operations) == 2

def test_depth_with_dictionary_operations():
    operations = [
        {"gate": "H", "target": 0},
        {"gate": "CNOT", "qubits": [0, 1]},
    ]

    assert estimate_circuit_depth(operations) == 2

def test_statevector_memory_one_qubit():
    assert estimate_statevector_memory_bytes(1) == 32

def test_statevector_memory_two_qubits():
    assert estimate_statevector_memory_bytes(2) == 64

def test_statevector_memory_ten_qubits():
    assert estimate_statevector_memory_bytes(10) == 16384

def test_statevector_memory_custom_amplitude_size():
    assert estimate_statevector_memory_bytes(
        2,
        bytes_per_amplitude=8,
    ) == 32

def test_statevector_memory_multiple_copies():
    assert estimate_statevector_memory_bytes(
        2,
        copies=3,
    ) == 192

@pytest.mark.parametrize(
    "value",
    [0, -1, 1.5, True, "4"],
)
def test_invalid_qubit_count(value):
    with pytest.raises(ValueError):
        estimate_statevector_memory_bytes(value)

def test_measurement_resource_estimate():
    result = estimate_measurement_resources(
        number_of_observables=3,
        shots_per_observable=1000,
        repetitions=2,
    )

    assert result["total_shots"] == 6000

def test_measurement_estimate_invalid_zero_observables():
    with pytest.raises(ValueError):
        estimate_measurement_resources(0, 100)

def test_circuit_resource_report():
    circuit = MockCircuit(
        3,
        [
            ("H", 0),
            ("H", 1),
            ("CNOT", 0, 1),
            ("MEASURE", 0),
            ("MEASURE", 1),
        ],
    )

    report = estimate_circuit_resources(
        circuit,
        shots_per_measurement=1000,
    )

    assert report["number_of_qubits"] == 3
    assert report["total_operations"] == 5
    assert report["gate_count"] == 3
    assert report["measurement_count"] == 2
    assert report["circuit_depth"] == 2
    assert report["estimated_total_shots"] == 2000
    assert report["statevector_amplitudes"] == 8

def test_resource_report_with_explicit_measurement_count():
    circuit = MockCircuit(2, [("H", 0)])

    report = estimate_circuit_resources(
        circuit,
        shots_per_measurement=500,
        measurement_count=4,
    )

    assert report["measurement_count"] == 4
    assert report["estimated_total_shots"] == 2000

def test_resource_report_infers_qubits_from_targets():
    report = estimate_circuit_resources(
        [("H", 0), ("CNOT", 0, 2)]
    )

    assert report["number_of_qubits"] == 3

def test_resource_report_requires_qubit_count_when_unknown():
    with pytest.raises(ValueError):
        estimate_circuit_resources([("CUSTOM",)])

def test_resource_report_rejects_out_of_range_target():
    circuit = MockCircuit(2, [("CNOT", 0, 2)])

    with pytest.raises(ValueError):
        estimate_circuit_resources(circuit)

def test_resource_report_rejects_invalid_qubit_index():
    with pytest.raises(ValueError):
        count_gates([("H", -1)])

def test_resource_report_rejects_duplicate_target():
    with pytest.raises(ValueError):
        count_gates([("CUSTOM", 0, 0)])

def test_qubit_scaling():
    results = estimate_qubit_scaling([1, 2, 3])

    assert [item["statevector_amplitudes"] for item in results] == [
        2, 4, 8
    ]

    assert [item["memory_bytes"] for item in results] == [
        32, 64, 128
    ]

def test_qubit_scaling_rejects_empty_input():
    with pytest.raises(ValueError):
        estimate_qubit_scaling([])

def test_qubit_scaling_rejects_invalid_count():
    with pytest.raises(ValueError):
        estimate_qubit_scaling([2, 0, 4])

def test_compare_circuit_resources():
    circuits = {
        "one_qubit": MockCircuit(1, [("H", 0)]),
        "two_qubit": MockCircuit(2, [("H", 0), ("CNOT", 0, 1)]),
    }

    reports = compare_circuit_resources(circuits)

    assert reports["one_qubit"]["number_of_qubits"] == 1
    assert reports["two_qubit"]["number_of_qubits"] == 2

def test_compare_circuit_resources_requires_mapping():
    with pytest.raises(ValueError):
        compare_circuit_resources([("H", 0)])

def test_format_resource_report():
    circuit = MockCircuit(1, [("H", 0)])
    report = estimate_circuit_resources(circuit)

    formatted = format_resource_report(report)

    assert "Quantum Circuit Resource Report" in formatted
    assert "Qubits: 1" in formatted
    assert "H: 1" in formatted

def test_format_resource_report_rejects_invalid_input():
    with pytest.raises(ValueError):
        format_resource_report({})

def test_numpy_integer_qubit_count():
    assert estimate_statevector_memory_bytes(np.int64(2)) == 64

def test_custom_gate_matrix_is_counted():
    custom_gate = np.array(
        [[1, 0], [0, -1]],
        dtype=complex,
    )

    assert count_gates([(custom_gate, 0)]) == {"Z": 1}