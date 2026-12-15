import numpy as np
import pytest

from weyl.quantum.computing.circuits import QuantumCircuit
from weyl.quantum.computing.gates import HADAMARD
from weyl.quantum.computing.multi_qubit_gates import CNOT
from weyl.quantum.computing.analysis import (
    analyze_circuit,
    calculate_circuit_depth,
    estimate_statevector_memory,
)


def test_analyze_empty_circuit():
    circuit = QuantumCircuit(2)

    result = analyze_circuit(circuit)

    assert result["number_of_qubits"] == 2
    assert result["total_gates"] == 0
    assert result["single_qubit_gates"] == 0
    assert result["two_qubit_gates"] == 0


def test_analyze_circuit_gate_counts():
    circuit = QuantumCircuit(2)

    circuit.add_single_qubit_gate(HADAMARD, 0)
    circuit.add_single_qubit_gate(HADAMARD, 1)
    circuit.add_two_qubit_gate(CNOT, (0, 1))

    result = analyze_circuit(circuit)

    assert result["number_of_qubits"] == 2
    assert result["total_gates"] == 3
    assert result["single_qubit_gates"] == 2
    assert result["two_qubit_gates"] == 1


def test_calculate_depth_empty_circuit():
    circuit = QuantumCircuit(2)

    assert calculate_circuit_depth(circuit) == 0


def test_calculate_depth_parallel_gates():
    circuit = QuantumCircuit(2)

    circuit.add_single_qubit_gate(HADAMARD, 0)
    circuit.add_single_qubit_gate(HADAMARD, 1)

    assert calculate_circuit_depth(circuit) == 1


def test_calculate_depth_sequential_gates():
    circuit = QuantumCircuit(2)

    circuit.add_single_qubit_gate(HADAMARD, 0)
    circuit.add_two_qubit_gate(CNOT, (0, 1))

    assert calculate_circuit_depth(circuit) == 2


def test_estimate_memory_for_one_qubit():
    result = estimate_statevector_memory(1)

    assert result["number_of_amplitudes"] == 2
    assert result["bytes"] == 32


def test_estimate_memory_for_ten_qubits():
    result = estimate_statevector_memory(10)

    assert result["number_of_amplitudes"] == 1024
    assert result["bytes"] == 16384


def test_estimate_memory_for_thirty_qubits():
    result = estimate_statevector_memory(30)

    assert result["bytes"] == 16 * (2 ** 30)
    assert np.isclose(result["gibibytes"], 16.0)


@pytest.mark.parametrize("invalid_value", [0, -1, 1.5, True, "3"])
def test_memory_estimation_rejects_invalid_qubit_count(invalid_value):
    with pytest.raises(ValueError):
        estimate_statevector_memory(invalid_value)