import numpy as np
import pytest

from weyl.quantum.computing.circuits import QuantumCircuit
from weyl.quantum.computing.gates import (
    IDENTITY,
    PAULI_X,
    PAULI_Z,
    HADAMARD,
    PHASE_S,
)
from weyl.quantum.computing.multi_qubit_gates import (
    CNOT,
    CONTROLLED_Z,
    SWAP,
)
from weyl.quantum.computing.simulator import simulate_circuit
from weyl.quantum.computing.circuit_optimization import (
    optimize_circuit,
    circuits_equivalent,
    compare_circuit_optimization,
)


def make_rotation(theta):
    return np.array([
        [np.cos(theta / 2), -1j * np.sin(theta / 2)],
        [-1j * np.sin(theta / 2), np.cos(theta / 2)],
    ], dtype=complex)


def test_remove_single_qubit_identity():
    circuit = QuantumCircuit(1)
    circuit.add_single_qubit_gate(IDENTITY, 0)

    optimized = optimize_circuit(circuit)

    assert len(optimized.operations) == 0


def test_remove_two_qubit_identity():
    circuit = QuantumCircuit(2)
    circuit.add_two_qubit_gate(np.eye(4), (0, 1))

    optimized = optimize_circuit(circuit)

    assert len(optimized.operations) == 0


def test_cancel_two_hadamard_gates():
    circuit = QuantumCircuit(1)
    circuit.add_single_qubit_gate(HADAMARD, 0)
    circuit.add_single_qubit_gate(HADAMARD, 0)

    optimized = optimize_circuit(circuit)

    assert len(optimized.operations) == 0


def test_cancel_two_pauli_x_gates():
    circuit = QuantumCircuit(1)
    circuit.add_single_qubit_gate(PAULI_X, 0)
    circuit.add_single_qubit_gate(PAULI_X, 0)

    optimized = optimize_circuit(circuit)

    assert len(optimized.operations) == 0


def test_cancel_two_pauli_z_gates():
    circuit = QuantumCircuit(1)
    circuit.add_single_qubit_gate(PAULI_Z, 0)
    circuit.add_single_qubit_gate(PAULI_Z, 0)

    optimized = optimize_circuit(circuit)

    assert len(optimized.operations) == 0


def test_cancel_inverse_phase_gates():
    circuit = QuantumCircuit(1)
    circuit.add_single_qubit_gate(PHASE_S, 0)
    circuit.add_single_qubit_gate(PHASE_S.conj().T, 0)

    optimized = optimize_circuit(circuit)

    assert len(optimized.operations) == 0


def test_combine_adjacent_single_qubit_gates():
    circuit = QuantumCircuit(1)
    circuit.add_single_qubit_gate(HADAMARD, 0)
    circuit.add_single_qubit_gate(PAULI_X, 0)

    optimized = optimize_circuit(circuit)

    assert len(optimized.operations) == 1

    expected = PAULI_X @ HADAMARD

    assert np.allclose(
        optimized.operations[0][1],
        expected,
    )


def test_combined_gate_preserves_execution_order():
    circuit = QuantumCircuit(1)
    circuit.add_single_qubit_gate(HADAMARD, 0)
    circuit.add_single_qubit_gate(PAULI_Z, 0)

    optimized = optimize_circuit(circuit)

    assert np.allclose(
        optimized.operations[0][1],
        PAULI_Z @ HADAMARD,
    )


def test_do_not_combine_gates_on_different_qubits():
    circuit = QuantumCircuit(2)
    circuit.add_single_qubit_gate(HADAMARD, 0)
    circuit.add_single_qubit_gate(PAULI_X, 1)

    optimized = optimize_circuit(circuit)

    assert len(optimized.operations) == 2


def test_do_not_combine_nonadjacent_gates():
    circuit = QuantumCircuit(2)
    circuit.add_single_qubit_gate(HADAMARD, 0)
    circuit.add_single_qubit_gate(PAULI_X, 1)
    circuit.add_single_qubit_gate(HADAMARD, 0)

    optimized = optimize_circuit(circuit)

    assert len(optimized.operations) == 3


def test_cancel_adjacent_two_qubit_inverse_gates():
    circuit = QuantumCircuit(2)
    circuit.add_two_qubit_gate(CNOT, (0, 1))
    circuit.add_two_qubit_gate(CNOT.conj().T, (0, 1))

    optimized = optimize_circuit(circuit)

    assert len(optimized.operations) == 0


def test_cancel_adjacent_controlled_z_gates():
    circuit = QuantumCircuit(2)
    circuit.add_two_qubit_gate(CONTROLLED_Z, (0, 1))
    circuit.add_two_qubit_gate(CONTROLLED_Z, (0, 1))

    optimized = optimize_circuit(circuit)

    assert len(optimized.operations) == 0


def test_cancel_adjacent_swap_gates():
    circuit = QuantumCircuit(2)
    circuit.add_two_qubit_gate(SWAP, (0, 1))
    circuit.add_two_qubit_gate(SWAP, (0, 1))

    optimized = optimize_circuit(circuit)

    assert len(optimized.operations) == 0


def test_two_qubit_gates_with_reversed_targets_are_not_combined():
    circuit = QuantumCircuit(2)
    circuit.add_two_qubit_gate(CNOT, (0, 1))
    circuit.add_two_qubit_gate(CNOT, (1, 0))

    optimized = optimize_circuit(circuit)

    assert len(optimized.operations) == 2


def test_original_circuit_is_not_modified():
    circuit = QuantumCircuit(1)
    circuit.add_single_qubit_gate(HADAMARD, 0)
    circuit.add_single_qubit_gate(HADAMARD, 0)

    original_operations = len(circuit.operations)

    optimize_circuit(circuit)

    assert len(circuit.operations) == original_operations


def test_optimized_circuit_is_equivalent():
    circuit = QuantumCircuit(2)
    circuit.add_single_qubit_gate(HADAMARD, 0)
    circuit.add_single_qubit_gate(HADAMARD, 0)
    circuit.add_two_qubit_gate(CNOT, (0, 1))
    circuit.add_two_qubit_gate(CNOT, (0, 1))
    circuit.add_single_qubit_gate(PAULI_X, 1)

    optimized = optimize_circuit(circuit)

    assert circuits_equivalent(circuit, optimized)


def test_equivalence_checker_accepts_identical_circuits():
    circuit = QuantumCircuit(1)
    circuit.add_single_qubit_gate(HADAMARD, 0)

    assert circuits_equivalent(circuit, circuit)


def test_equivalence_checker_rejects_different_circuits():
    circuit_a = QuantumCircuit(1)
    circuit_a.add_single_qubit_gate(PAULI_X, 0)

    circuit_b = QuantumCircuit(1)
    circuit_b.add_single_qubit_gate(PAULI_Z, 0)

    assert not circuits_equivalent(circuit_a, circuit_b)


def test_equivalence_checker_rejects_different_qubit_counts():
    circuit_a = QuantumCircuit(1)
    circuit_b = QuantumCircuit(2)

    with pytest.raises(ValueError):
        circuits_equivalent(circuit_a, circuit_b)


def test_equivalence_checker_rejects_invalid_trials():
    circuit = QuantumCircuit(1)

    with pytest.raises(ValueError):
        circuits_equivalent(circuit, circuit, trials=0)


def test_equivalence_checker_rejects_invalid_seed():
    circuit = QuantumCircuit(1)

    with pytest.raises(ValueError):
        circuits_equivalent(circuit, circuit, seed=1.5)


def test_optimizer_rejects_invalid_circuit():
    with pytest.raises(ValueError):
        optimize_circuit("not a circuit")


@pytest.mark.parametrize("tolerance", [0, -1, float("nan"), float("inf")])
def test_optimizer_rejects_invalid_tolerance(tolerance):
    circuit = QuantumCircuit(1)

    with pytest.raises(ValueError):
        optimize_circuit(circuit, tolerance=tolerance)


def test_optimization_comparison():
    circuit = QuantumCircuit(2)
    circuit.add_single_qubit_gate(HADAMARD, 0)
    circuit.add_single_qubit_gate(HADAMARD, 0)
    circuit.add_two_qubit_gate(CNOT, (0, 1))
    circuit.add_two_qubit_gate(CNOT, (0, 1))

    report = compare_circuit_optimization(circuit)

    assert report["operations_before"] == 4
    assert report["operations_after"] == 0
    assert report["operations_removed"] == 4
    assert report["operation_reduction_percent"] == 100.0
    assert report["depth_before"] == 4
    assert report["depth_after"] == 0


def test_optimization_comparison_with_explicit_result():
    circuit = QuantumCircuit(1)
    circuit.add_single_qubit_gate(HADAMARD, 0)

    optimized = optimize_circuit(circuit)

    report = compare_circuit_optimization(circuit, optimized)

    assert report["operations_before"] == 1
    assert report["operations_after"] == 1


def test_optimization_comparison_rejects_different_qubit_counts():
    circuit_a = QuantumCircuit(1)
    circuit_b = QuantumCircuit(2)

    with pytest.raises(ValueError):
        compare_circuit_optimization(circuit_a, circuit_b)


def test_simulator_accepts_optimized_circuit():
    circuit = QuantumCircuit(1)
    circuit.add_single_qubit_gate(HADAMARD, 0)
    circuit.add_single_qubit_gate(PAULI_X, 0)

    optimized = optimize_circuit(circuit)

    original_state = simulate_circuit(circuit)
    optimized_state = simulate_circuit(optimized)

    assert np.allclose(original_state, optimized_state)