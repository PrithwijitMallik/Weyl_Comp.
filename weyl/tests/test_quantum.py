import numpy as np
import pytest

from weyl.quantum.states import (
    normalize_state,
    is_normalized,
    basis_state,
)


def test_normalize_state():
    state = np.array([3, 4], dtype=complex)

    result = normalize_state(state)

    assert np.isclose(np.linalg.norm(result), 1.0)
    assert np.allclose(result, [0.6, 0.8])


def test_normalized_state_is_recognized():
    state = np.array([1, 0], dtype=complex)

    assert is_normalized(state)


def test_unnormalized_state_is_recognized():
    state = np.array([3, 4], dtype=complex)

    assert not is_normalized(state)


def test_basis_state_zero():
    state = basis_state(2, 0)

    assert np.allclose(state, [1, 0])


def test_basis_state_one():
    state = basis_state(2, 1)

    assert np.allclose(state, [0, 1])


def test_normalize_zero_state_raises_error():
    with pytest.raises(ValueError):
        normalize_state([0, 0])


def test_invalid_basis_index_raises_error():
    with pytest.raises(ValueError):
        basis_state(2, 2)

from weyl.quantum.operators import (
    apply_operator,
    is_hermitian,
    expectation_value,
)


def test_pauli_x_flips_zero_state():
    pauli_x = np.array([
        [0, 1],
        [1, 0]
    ])

    state_zero = basis_state(2, 0)

    result = apply_operator(pauli_x, state_zero)

    assert np.allclose(result, [0, 1])


def test_pauli_x_flips_one_state():
    pauli_x = np.array([
        [0, 1],
        [1, 0]
    ])

    state_one = basis_state(2, 1)

    result = apply_operator(pauli_x, state_one)

    assert np.allclose(result, [1, 0])


def test_pauli_x_is_hermitian():
    pauli_x = np.array([
        [0, 1],
        [1, 0]
    ])

    assert is_hermitian(pauli_x)


def test_non_hermitian_operator():
    operator = np.array([
        [0, 1],
        [0, 0]
    ])

    assert not is_hermitian(operator)


def test_expectation_value():
    operator = np.array([
        [1, 0],
        [0, -1]
    ])

    state_zero = basis_state(2, 0)

    result = expectation_value(operator, state_zero)

    assert np.isclose(result, 1.0)


def test_operator_dimension_mismatch():
    operator = np.eye(3)
    state = basis_state(2, 0)

    with pytest.raises(ValueError):
        apply_operator(operator, state)


def test_expectation_requires_normalized_state():
    operator = np.eye(2)
    state = np.array([2, 0])

    with pytest.raises(ValueError):
        expectation_value(operator, state)

from weyl.quantum.measurement import (
    measurement_probabilities,
    measure_state,
)


def test_measurement_probabilities_basis_zero():
    state = basis_state(2, 0)

    probabilities = measurement_probabilities(state)

    assert np.allclose(probabilities, [1.0, 0.0])


def test_measurement_probabilities_equal_superposition():
    state = np.array([1, 1], dtype=complex) / np.sqrt(2)

    probabilities = measurement_probabilities(state)

    assert np.allclose(probabilities, [0.5, 0.5])


def test_measurement_probabilities_sum_to_one():
    state = np.array([1, 2j, 3], dtype=complex)

    probabilities = measurement_probabilities(state)

    assert np.isclose(np.sum(probabilities), 1.0)


def test_measurement_accepts_unnormalized_state():
    state = np.array([3, 4], dtype=complex)

    probabilities = measurement_probabilities(state)

    assert np.allclose(probabilities, [0.36, 0.64])


def test_measurement_zero_state_raises_error():
    with pytest.raises(ValueError):
        measurement_probabilities([0, 0])


def test_measurement_shots_count():
    state = basis_state(2, 0)

    outcomes = measure_state(state, shots=100)

    assert len(outcomes) == 100


def test_measurement_basis_zero_is_deterministic():
    state = basis_state(2, 0)

    outcomes = measure_state(state, shots=100)

    assert np.all(outcomes == 0)


def test_measurement_invalid_shots():
    state = basis_state(2, 0)

    with pytest.raises(ValueError):
        measure_state(state, shots=0)

from weyl.quantum.time_evolution import evolve_state


def test_time_evolution_preserves_norm():
    state = np.array([1, 1], dtype=complex) / np.sqrt(2)

    hamiltonian = np.array([
        [1, 0],
        [0, -1]
    ])

    evolved = evolve_state(state, hamiltonian, time=2.0)

    assert np.isclose(np.linalg.norm(evolved), 1.0)


def test_time_evolution_matches_analytical_solution():
    state = np.array([1, 0], dtype=complex)

    hamiltonian = np.array([
        [1, 0],
        [0, -1]
    ])

    time = 2.0

    evolved = evolve_state(state, hamiltonian, time)

    expected = np.array([
        np.exp(-1j * time),
        0
    ])

    assert np.allclose(evolved, expected)


def test_zero_hamiltonian_leaves_state_unchanged():
    state = np.array([1, 1j], dtype=complex) / np.sqrt(2)

    hamiltonian = np.zeros((2, 2), dtype=complex)

    evolved = evolve_state(state, hamiltonian, time=5.0)

    assert np.allclose(evolved, state)


def test_time_evolution_rejects_non_hermitian_hamiltonian():
    state = np.array([1, 0], dtype=complex)

    hamiltonian = np.array([
        [0, 1],
        [0, 0]
    ])

    with pytest.raises(ValueError):
        evolve_state(state, hamiltonian, time=1.0)


def test_time_evolution_rejects_invalid_hbar():
    state = np.array([1, 0], dtype=complex)
    hamiltonian = np.eye(2)

    with pytest.raises(ValueError):
        evolve_state(state, hamiltonian, time=1.0, hbar=0)

from weyl.quantum.spin import (
    PAULI_X,
    PAULI_Y,
    PAULI_Z,
    spin_operator,
    spin_expectation,
)


def test_pauli_matrices_are_hermitian():
    assert np.allclose(PAULI_X, PAULI_X.conj().T)
    assert np.allclose(PAULI_Y, PAULI_Y.conj().T)
    assert np.allclose(PAULI_Z, PAULI_Z.conj().T)


def test_pauli_matrices_square_to_identity():
    identity = np.eye(2)

    assert np.allclose(PAULI_X @ PAULI_X, identity)
    assert np.allclose(PAULI_Y @ PAULI_Y, identity)
    assert np.allclose(PAULI_Z @ PAULI_Z, identity)


def test_spin_operator_includes_hbar_factor():
    hbar = 2.0

    result = spin_operator("z", hbar)

    assert np.allclose(result, PAULI_Z)


def test_spin_up_expectation():
    spin_up = np.array([1, 0], dtype=complex)

    result = spin_expectation(spin_up, "z")

    assert np.isclose(result, 0.5)


def test_spin_down_expectation():
    spin_down = np.array([0, 1], dtype=complex)

    result = spin_expectation(spin_down, "z")

    assert np.isclose(result, -0.5)


def test_spin_superposition_expectation():
    state = np.array([1, 1], dtype=complex) / np.sqrt(2)

    result = spin_expectation(state, "x")

    assert np.isclose(result, 0.5)


def test_invalid_spin_axis():
    with pytest.raises(ValueError):
        spin_operator("a")


def test_invalid_hbar():
    with pytest.raises(ValueError):
        spin_operator("z", hbar=0)

from weyl.quantum.entanglement import (
    tensor_product,
    bell_state,
    is_separable_two_qubit_state,
)


def test_tensor_product_basis_states():
    state_zero = basis_state(2, 0)
    state_one = basis_state(2, 1)

    result = tensor_product(state_zero, state_one)

    assert np.allclose(result, [0, 1, 0, 0])


def test_tensor_product_preserves_normalization():
    state_a = np.array([1, 1], dtype=complex) / np.sqrt(2)
    state_b = np.array([1, 1], dtype=complex) / np.sqrt(2)

    result = tensor_product(state_a, state_b)

    assert np.isclose(np.linalg.norm(result), 1.0)


def test_bell_phi_plus_is_normalized():
    state = bell_state("phi_plus")

    assert np.isclose(np.linalg.norm(state), 1.0)


def test_bell_phi_plus_is_entangled():
    state = bell_state("phi_plus")

    assert not is_separable_two_qubit_state(state)


def test_bell_psi_minus_is_entangled():
    state = bell_state("psi_minus")

    assert not is_separable_two_qubit_state(state)


def test_product_state_is_separable():
    state_a = basis_state(2, 0)
    state_b = basis_state(2, 1)

    state = tensor_product(state_a, state_b)

    assert is_separable_two_qubit_state(state)


def test_all_four_bell_states_are_normalized():
    names = [
        "phi_plus",
        "phi_minus",
        "psi_plus",
        "psi_minus",
    ]

    for name in names:
        state = bell_state(name)

        assert np.isclose(np.linalg.norm(state), 1.0)


def test_unknown_bell_state_raises_error():
    with pytest.raises(ValueError):
        bell_state("unknown")

from weyl.quantum.computing.gates import (
    IDENTITY,
    PAULI_X,
    PAULI_Y,
    PAULI_Z,
    HADAMARD,
    PHASE_S,
    is_unitary,
    apply_gate,
)


def test_all_basic_gates_are_unitary():
    gates = [
        IDENTITY,
        PAULI_X,
        PAULI_Y,
        PAULI_Z,
        HADAMARD,
        PHASE_S,
    ]

    for gate in gates:
        assert is_unitary(gate)


def test_hadamard_creates_equal_superposition():
    state_zero = basis_state(2, 0)

    result = apply_gate(HADAMARD, state_zero)

    expected = np.array([1, 1], dtype=complex) / np.sqrt(2)

    assert np.allclose(result, expected)


def test_pauli_x_flips_qubit():
    state_zero = basis_state(2, 0)

    result = apply_gate(PAULI_X, state_zero)

    assert np.allclose(result, [0, 1])


def test_pauli_z_changes_relative_phase():
    state = np.array([1, 1], dtype=complex) / np.sqrt(2)

    result = apply_gate(PAULI_Z, state)

    expected = np.array([1, -1], dtype=complex) / np.sqrt(2)

    assert np.allclose(result, expected)


def test_phase_gate_changes_phase():
    state = np.array([1, 1], dtype=complex) / np.sqrt(2)

    result = apply_gate(PHASE_S, state)

    expected = np.array([1, 1j], dtype=complex) / np.sqrt(2)

    assert np.allclose(result, expected)


def test_gate_preserves_state_norm():
    state = np.array([1, 1j], dtype=complex) / np.sqrt(2)

    result = apply_gate(HADAMARD, state)

    assert np.isclose(np.linalg.norm(result), 1.0)


def test_non_unitary_gate_is_rejected():
    invalid_gate = np.array([
        [1, 1],
        [0, 1]
    ])

    state = basis_state(2, 0)

    with pytest.raises(ValueError):
        apply_gate(invalid_gate, state)


def test_invalid_gate_dimension_is_rejected():
    invalid_gate = np.eye(3)

    state = basis_state(2, 0)

    with pytest.raises(ValueError):
        apply_gate(invalid_gate, state)

from weyl.quantum.computing.multi_qubit_gates import (
    CNOT,
    CONTROLLED_Z,
    SWAP,
    apply_two_qubit_gate,
)


def test_multi_qubit_gates_are_unitary():
    assert is_unitary(CNOT)
    assert is_unitary(CONTROLLED_Z)
    assert is_unitary(SWAP)


def test_cnot_leaves_zero_control_unchanged():
    state = np.array([1, 0, 0, 0], dtype=complex)
    result = apply_two_qubit_gate(CNOT, state, (0, 1), 2)
    assert np.allclose(result, state)


def test_cnot_flips_target_when_control_is_one():
    state = np.array([0, 0, 1, 0], dtype=complex)
    result = apply_two_qubit_gate(CNOT, state, (0, 1), 2)
    expected = np.array([0, 0, 0, 1], dtype=complex)
    assert np.allclose(result, expected)


def test_cnot_maps_eleven_to_ten():
    state = np.array([0, 0, 0, 1], dtype=complex)
    result = apply_two_qubit_gate(CNOT, state, (0, 1), 2)
    expected = np.array([0, 0, 1, 0], dtype=complex)
    assert np.allclose(result, expected)


def test_controlled_z_changes_11_phase():
    state = np.array([0, 0, 0, 1], dtype=complex)
    result = apply_two_qubit_gate(CONTROLLED_Z, state, (0, 1), 2)
    expected = np.array([0, 0, 0, -1], dtype=complex)
    assert np.allclose(result, expected)


def test_swap_exchanges_qubits():
    state = np.array([0, 1, 0, 0], dtype=complex)
    result = apply_two_qubit_gate(SWAP, state, (0, 1), 2)
    expected = np.array([0, 0, 1, 0], dtype=complex)
    assert np.allclose(result, expected)


def test_two_qubit_gate_preserves_norm():
    state = np.array([1, 1, 1, 1], dtype=complex) / 2
    result = apply_two_qubit_gate(CNOT, state, (0, 1), 2)
    assert np.isclose(np.linalg.norm(result), 1.0)


def test_invalid_two_qubit_gate_dimension():
    state = np.array([1, 0, 0, 0], dtype=complex)

    with pytest.raises(ValueError):
        apply_two_qubit_gate(np.eye(2), state, (0, 1), 2)

from weyl.quantum.computing.circuits import QuantumCircuit
from weyl.quantum.computing.gates import HADAMARD
from weyl.quantum.computing.multi_qubit_gates import CNOT


def test_quantum_circuit_initialization():
    circuit = QuantumCircuit(2)

    assert circuit.number_of_qubits == 2
    assert circuit.operations == []


def test_circuit_adds_single_qubit_gate():
    circuit = QuantumCircuit(2)

    circuit.add_single_qubit_gate(HADAMARD, 0)

    assert len(circuit.operations) == 1
    assert circuit.operations[0][0] == "single"
    assert circuit.operations[0][2] == 0


def test_circuit_adds_two_qubit_gate():
    circuit = QuantumCircuit(2)

    circuit.add_two_qubit_gate(CNOT, (0, 1))

    assert len(circuit.operations) == 1
    assert circuit.operations[0][0] == "two"
    assert circuit.operations[0][2] == (0, 1)


def test_circuit_preserves_operation_order():
    circuit = QuantumCircuit(2)

    circuit.add_single_qubit_gate(HADAMARD, 0)
    circuit.add_two_qubit_gate(CNOT, (0, 1))

    assert len(circuit.operations) == 2
    assert circuit.operations[0][0] == "single"
    assert circuit.operations[1][0] == "two"


def test_circuit_rejects_zero_qubits():
    with pytest.raises(ValueError):
        QuantumCircuit(0)


def test_circuit_rejects_invalid_single_qubit_index():
    circuit = QuantumCircuit(2)

    with pytest.raises(ValueError):
        circuit.add_single_qubit_gate(HADAMARD, 2)


def test_circuit_rejects_invalid_two_qubit_indices():
    circuit = QuantumCircuit(2)

    with pytest.raises(ValueError):
        circuit.add_two_qubit_gate(CNOT, (0, 2))


def test_circuit_rejects_repeated_qubit_indices():
    circuit = QuantumCircuit(2)

    with pytest.raises(ValueError):
        circuit.add_two_qubit_gate(CNOT, (0, 0))


def test_circuit_rejects_non_unitary_gate():
    circuit = QuantumCircuit(2)

    with pytest.raises(ValueError):
        circuit.add_single_qubit_gate(np.array([[1, 1], [0, 1]]), 0)


from weyl.quantum.computing.simulator import (
    apply_single_qubit_gate,
    apply_two_qubit_gate,
    simulate_circuit,
)


def test_single_qubit_gate_on_first_qubit():
    state = np.array([1, 0, 0, 0], dtype=complex)

    result = apply_single_qubit_gate(
        HADAMARD, state, 0, 2
    )

    expected = np.array([1, 0, 1, 0], dtype=complex) / np.sqrt(2)

    assert np.allclose(result, expected)


def test_single_qubit_gate_on_second_qubit():
    state = np.array([1, 0, 0, 0], dtype=complex)

    result = apply_single_qubit_gate(
        HADAMARD, state, 1, 2
    )

    expected = np.array([1, 1, 0, 0], dtype=complex) / np.sqrt(2)

    assert np.allclose(result, expected)


def test_simulator_initializes_zero_state():
    circuit = QuantumCircuit(2)

    result = simulate_circuit(circuit)

    assert np.allclose(result, [1, 0, 0, 0])


def test_simulator_creates_bell_state():
    circuit = QuantumCircuit(2)

    circuit.add_single_qubit_gate(HADAMARD, 0)
    circuit.add_two_qubit_gate(CNOT, (0, 1))

    result = simulate_circuit(circuit)
    expected = np.array([1, 0, 0, 1], dtype=complex) / np.sqrt(2)

    assert np.allclose(result, expected)


def test_simulator_preserves_state_normalization():
    circuit = QuantumCircuit(2)

    circuit.add_single_qubit_gate(HADAMARD, 0)
    circuit.add_two_qubit_gate(CNOT, (0, 1))

    result = simulate_circuit(circuit)

    assert np.isclose(np.linalg.norm(result), 1.0)


def test_simulator_accepts_valid_initial_state():
    circuit = QuantumCircuit(2)

    initial_state = np.array([0, 1, 0, 0], dtype=complex)

    result = simulate_circuit(circuit, initial_state)

    assert np.allclose(result, initial_state)


def test_simulator_rejects_wrong_initial_state_dimension():
    circuit = QuantumCircuit(2)

    with pytest.raises(ValueError):
        simulate_circuit(circuit, np.array([1, 0], dtype=complex))


def test_simulator_rejects_unnormalized_initial_state():
    circuit = QuantumCircuit(2)

    with pytest.raises(ValueError):
        simulate_circuit(circuit, np.array([1, 1, 0, 0], dtype=complex))


def test_simulator_applies_two_qubit_gate_in_three_qubit_circuit():
    circuit = QuantumCircuit(3)

    circuit.add_two_qubit_gate(CNOT, (0, 2))

    initial_state = np.zeros(8, dtype=complex)
    initial_state[5] = 1.0  # |101>

    result = simulate_circuit(circuit, initial_state)

    expected = np.zeros(8, dtype=complex)
    expected[4] = 1.0  # |100>

    assert np.allclose(result, expected)


from weyl.quantum.computing.measurement import measure_circuit
from weyl.quantum.computing.circuits import QuantumCircuit
from weyl.quantum.computing.gates import HADAMARD
from weyl.quantum.computing.multi_qubit_gates import CNOT


def test_measure_circuit_zero_state():
    circuit = QuantumCircuit(1)

    counts = measure_circuit(circuit, shots=100, seed=42)

    assert counts == {"0": 100}


def test_measure_circuit_hadamard_distribution():
    circuit = QuantumCircuit(1)
    circuit.add_single_qubit_gate(HADAMARD, 0)

    counts = measure_circuit(circuit, shots=10000, seed=42)

    probability_zero = counts.get("0", 0) / 10000
    probability_one = counts.get("1", 0) / 10000

    assert abs(probability_zero - 0.5) < 0.03
    assert abs(probability_one - 0.5) < 0.03


def test_measure_circuit_bell_state():
    circuit = QuantumCircuit(2)
    circuit.add_single_qubit_gate(HADAMARD, 0)
    circuit.add_two_qubit_gate(CNOT, (0, 1))

    counts = measure_circuit(circuit, shots=1000, seed=42)

    assert set(counts.keys()).issubset({"00", "11"})
    assert sum(counts.values()) == 1000


def test_measure_circuit_reproducibility():
    circuit = QuantumCircuit(1)
    circuit.add_single_qubit_gate(HADAMARD, 0)

    first_result = measure_circuit(circuit, shots=100, seed=123)
    second_result = measure_circuit(circuit, shots=100, seed=123)

    assert first_result == second_result


def test_measure_circuit_invalid_shots():
    circuit = QuantumCircuit(1)

    try:
        measure_circuit(circuit, shots=0)
    except ValueError:
        pass
    else:
        raise AssertionError("Expected ValueError for zero shots.")


from weyl.quantum.computing.simulator import apply_two_qubit_gate


def test_two_qubit_gate_on_non_adjacent_qubits():
    # Three-qubit initial state |101>.
    state = np.zeros(8, dtype=complex)
    state[5] = 1.0

    # Apply CNOT with qubit 0 as control and qubit 2 as target.
    result = apply_two_qubit_gate(
        CNOT,
        state,
        (0, 2),
        3
    )

    # |101> should become |100>.
    expected = np.zeros(8, dtype=complex)
    expected[4] = 1.0

    assert np.allclose(result, expected)


def test_two_qubit_gate_on_last_two_qubits():
    # Three-qubit initial state |010>.
    state = np.zeros(8, dtype=complex)
    state[2] = 1.0

    result = apply_two_qubit_gate(
        CNOT,
        state,
        (1, 2),
        3
    )

    # Qubit 1 is control and qubit 2 is target.
    # |010> should become |011>.
    expected = np.zeros(8, dtype=complex)
    expected[3] = 1.0

    assert np.allclose(result, expected)


def test_two_qubit_gate_preserves_normalization():
    rng = np.random.default_rng(42)

    state = rng.normal(size=8) + 1j * rng.normal(size=8)
    state = state / np.linalg.norm(state)

    result = apply_two_qubit_gate(
        CNOT,
        state,
        (0, 2),
        3
    )

    assert np.isclose(np.linalg.norm(result), 1.0)


def test_two_qubit_gate_rejects_same_target():
    state = np.zeros(8, dtype=complex)
    state[0] = 1.0

    try:
        apply_two_qubit_gate(CNOT, state, (1, 1), 3)
    except ValueError:
        pass
    else:
        raise AssertionError("Expected ValueError for duplicate targets.")


def test_two_qubit_gate_rejects_out_of_range_target():
    state = np.zeros(8, dtype=complex)
    state[0] = 1.0

    try:
        apply_two_qubit_gate(CNOT, state, (0, 3), 3)
    except ValueError:
        pass
    else:
        raise AssertionError("Expected ValueError for invalid target.")
