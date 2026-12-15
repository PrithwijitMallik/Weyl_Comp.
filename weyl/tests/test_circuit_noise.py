
import numpy as np
import pytest

from weyl.quantum.computing.gates import (
    PAULI_X,
    PAULI_Z,
    HADAMARD,
    IDENTITY,
)

from weyl.quantum.computing.multi_qubit_gates import CNOT

from weyl.quantum.computing.circuits import QuantumCircuit

from weyl.quantum.computing.circuit_noise import (
    validate_density_matrix,
    state_to_density_matrix,
    create_noise_model,
    apply_local_kraus_channel,
    simulate_circuit_density_matrix,
    simulate_noisy_circuit,
    state_fidelity,
    density_matrix_purity,
    density_matrix_trace_distance,
    compare_ideal_and_noisy_circuits,
)


ZERO = np.array([1, 0], dtype=complex)
ONE = np.array([0, 1], dtype=complex)
PLUS = np.array([1, 1], dtype=complex) / np.sqrt(2)


def test_state_to_density_matrix():
    rho = state_to_density_matrix(PLUS)

    assert np.allclose(
        rho,
        [[0.5, 0.5], [0.5, 0.5]],
    )


def test_validate_density_matrix():
    rho = state_to_density_matrix(ZERO)

    assert np.allclose(validate_density_matrix(rho, 1), rho)


def test_invalid_density_matrix_shape():
    with pytest.raises(ValueError):
        validate_density_matrix(np.eye(3) / 3, 1)


def test_non_hermitian_density_matrix():
    rho = np.array([[0.5, 1], [0, 0.5]], dtype=complex)

    with pytest.raises(ValueError):
        validate_density_matrix(rho, 1)


def test_density_matrix_must_have_trace_one():
    with pytest.raises(ValueError):
        validate_density_matrix(np.eye(2), 1)


def test_density_matrix_must_be_positive():
    rho = np.diag([1.2, -0.2]).astype(complex)

    with pytest.raises(ValueError):
        validate_density_matrix(rho, 1)


def test_noise_model_creation():
    model = create_noise_model(
        bit_flip=0.1,
        phase_flip=0.2,
    )

    assert model == {
        "bit_flip": 0.1,
        "phase_flip": 0.2,
    }


def test_zero_probabilities_are_omitted():
    assert create_noise_model() == {}


@pytest.mark.parametrize(
    "probability",
    [-0.1, 1.1, float("nan"), float("inf"), True],
)
def test_invalid_noise_probability(probability):
    with pytest.raises(ValueError):
        create_noise_model(bit_flip=probability)


def test_unknown_noise_channel():
    circuit = QuantumCircuit(1)

    with pytest.raises(ValueError):
        simulate_noisy_circuit(
            circuit,
            noise_model={"unknown": 0.1},
        )


def test_local_bit_flip_channel():
    rho = state_to_density_matrix(ZERO)

    kraus = [
        np.sqrt(0.8) * IDENTITY,
        np.sqrt(0.2) * PAULI_X,
    ]

    result = apply_local_kraus_channel(
        rho,
        kraus,
        0,
        1,
    )

    assert np.allclose(result, np.diag([0.8, 0.2]))


def test_local_channel_on_second_qubit():
    state = np.array([1, 0, 0, 0], dtype=complex)
    rho = state_to_density_matrix(state)

    kraus = [
        np.sqrt(0.7) * IDENTITY,
        np.sqrt(0.3) * PAULI_X,
    ]

    result = apply_local_kraus_channel(
        rho,
        kraus,
        1,
        2,
    )

    assert np.allclose(
        np.diag(result),
        [0.7, 0.3, 0, 0],
    )


def test_ideal_density_matrix_simulation():
    circuit = QuantumCircuit(1)
    circuit.add_single_qubit_gate(HADAMARD, 0)

    result = simulate_circuit_density_matrix(circuit)

    expected = state_to_density_matrix(PLUS)

    assert np.allclose(result, expected)


def test_ideal_density_matrix_matches_statevector():
    from weyl.quantum.computing.simulator import simulate_circuit

    circuit = QuantumCircuit(2)
    circuit.add_single_qubit_gate(HADAMARD, 0)
    circuit.add_two_qubit_gate(CNOT, (0, 1))

    state = simulate_circuit(circuit)
    expected = state_to_density_matrix(state)

    result = simulate_circuit_density_matrix(circuit)

    assert np.allclose(result, expected)


def test_two_qubit_gate_density_matrix():
    circuit = QuantumCircuit(2)
    circuit.add_single_qubit_gate(HADAMARD, 0)
    circuit.add_two_qubit_gate(CNOT, (0, 1))

    result = simulate_circuit_density_matrix(circuit)

    expected_state = np.array(
        [1, 0, 0, 1],
        dtype=complex,
    ) / np.sqrt(2)

    expected = state_to_density_matrix(expected_state)

    assert np.allclose(result, expected)


def test_no_noise_matches_ideal():
    circuit = QuantumCircuit(1)
    circuit.add_single_qubit_gate(HADAMARD, 0)

    ideal = simulate_circuit_density_matrix(circuit)
    noisy = simulate_noisy_circuit(circuit)

    assert np.allclose(ideal, noisy)


def test_bit_flip_noise_changes_zero_state():
    circuit = QuantumCircuit(1)
    circuit.add_single_qubit_gate(IDENTITY, 0)

    result = simulate_noisy_circuit(
        circuit,
        noise_model={"bit_flip": 0.2},
    )

    assert np.allclose(result, np.diag([0.8, 0.2]))


def test_bit_flip_probability_one():
    circuit = QuantumCircuit(1)
    circuit.add_single_qubit_gate(IDENTITY, 0)


    result = simulate_noisy_circuit(
        circuit,
        noise_model={"bit_flip": 1.0},
    )

    assert np.allclose(result, state_to_density_matrix(ONE))


def test_phase_flip_on_plus_state():
    circuit = QuantumCircuit(1)
    circuit.add_single_qubit_gate(IDENTITY, 0)

    result = simulate_noisy_circuit(
        circuit,
        initial_state=PLUS,
        noise_model={"phase_flip": 1.0},
    )

    expected = state_to_density_matrix(
        np.array([1, -1], dtype=complex) / np.sqrt(2)
    )

    assert np.allclose(result, expected)


def test_depolarizing_noise_on_zero_state():
    circuit = QuantumCircuit(1)
    circuit.add_single_qubit_gate(IDENTITY, 0)

    result = simulate_noisy_circuit(
        circuit,
        noise_model={"depolarizing": 1.0},
    )

    assert np.allclose(
        result,
        np.diag([1 / 3, 2 / 3]),
    )


def test_noise_is_applied_after_gate():
    circuit = QuantumCircuit(1)
    circuit.add_single_qubit_gate(HADAMARD, 0)

    result = simulate_noisy_circuit(
        circuit,
        noise_model={"bit_flip": 1.0},
    )

    expected_state = np.array([1, 1], dtype=complex) / np.sqrt(2)

    assert np.allclose(
        result,
        state_to_density_matrix(expected_state),
    )


def test_noise_history():
    circuit = QuantumCircuit(1)
    circuit.add_single_qubit_gate(HADAMARD, 0)

    result, history = simulate_noisy_circuit(
        circuit,
        noise_model={"bit_flip": 0.1},
        return_history=True,
    )

    assert len(history) == 2
    assert np.allclose(result, history[-1])


def test_ideal_history():
    circuit = QuantumCircuit(1)
    circuit.add_single_qubit_gate(PAULI_X, 0)

    result, history = simulate_circuit_density_matrix(
        circuit,
        return_history=True,
    )

    assert len(history) == 2
    assert np.allclose(result, history[-1])


def test_initial_state_and_density_matrix_conflict():
    circuit = QuantumCircuit(1)
    rho = state_to_density_matrix(ZERO)

    with pytest.raises(ValueError):
        simulate_noisy_circuit(
            circuit,
            initial_state=ZERO,
            initial_density_matrix=rho,
        )


def test_fidelity_of_identical_states():
    rho = state_to_density_matrix(PLUS)

    assert np.isclose(state_fidelity(rho, rho), 1.0)


def test_fidelity_of_orthogonal_states():
    rho = state_to_density_matrix(ZERO)
    sigma = state_to_density_matrix(ONE)

    assert np.isclose(state_fidelity(rho, sigma), 0.0)


def test_pure_state_purity():
    rho = state_to_density_matrix(PLUS)

    assert np.isclose(density_matrix_purity(rho), 1.0)


def test_mixed_state_purity():
    rho = np.eye(2, dtype=complex) / 2

    assert np.isclose(density_matrix_purity(rho), 0.5)


def test_trace_distance_identical_states():
    rho = state_to_density_matrix(ZERO)

    assert np.isclose(
        density_matrix_trace_distance(rho, rho),
        0.0,
    )


def test_trace_distance_orthogonal_states():
    rho = state_to_density_matrix(ZERO)
    sigma = state_to_density_matrix(ONE)

    assert np.isclose(
        density_matrix_trace_distance(rho, sigma),
        1.0,
    )


def test_compare_ideal_and_noisy_circuits():
    circuit = QuantumCircuit(1)
    circuit.add_single_qubit_gate(IDENTITY, 0)

    result = compare_ideal_and_noisy_circuits(
        circuit,
        noise_model={"bit_flip": 0.2},
    )

    assert "ideal_density_matrix" in result
    assert "noisy_density_matrix" in result
    assert "fidelity" in result
    assert "ideal_purity" in result
    assert "noisy_purity" in result
    assert "trace_distance" in result

    assert result["fidelity"] < 1.0
    assert result["trace_distance"] > 0.0

def test_noisy_density_matrix_is_physical():
    circuit = QuantumCircuit(2)
    circuit.add_single_qubit_gate(HADAMARD, 0)
    circuit.add_two_qubit_gate(CNOT, (0, 1))

    result = simulate_noisy_circuit(
        circuit,
        noise_model={
            "bit_flip": 0.05,
            "phase_flip": 0.03,
            "depolarizing": 0.02,
        },
    )

    assert np.isclose(np.trace(result), 1.0)
    assert np.allclose(result, result.conj().T)
    assert np.all(np.linalg.eigvalsh(result) >= -1e-10)


def test_empty_circuit_preserves_initial_state():
    circuit = QuantumCircuit(1)

    result = simulate_noisy_circuit(
        circuit,
        initial_state=PLUS,
        noise_model={"bit_flip": 0.2},
    )

    assert np.allclose(result, state_to_density_matrix(PLUS))


def test_invalid_return_history():
    circuit = QuantumCircuit(1)

    with pytest.raises(TypeError):
        simulate_noisy_circuit(circuit, return_history=1)
