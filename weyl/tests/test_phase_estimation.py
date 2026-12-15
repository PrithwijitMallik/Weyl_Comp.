import numpy as np
import pytest

from weyl.quantum.computing.phase_estimation import estimate_phase


def create_test_system(phase):
    unitary = np.diag([
        1,
        np.exp(2j * np.pi * phase)
    ])

    eigenstate = np.array([0, 1], dtype=complex)

    return unitary, eigenstate


def test_exact_phase_estimation():
    unitary, eigenstate = create_test_system(0.375)

    result = estimate_phase(unitary, eigenstate, 4)

    assert np.isclose(result["estimated_phase"], 0.375)
    assert result["measurement_binary"] == "0110"


def test_probability_distribution_sums_to_one():
    unitary, eigenstate = create_test_system(0.375)

    result = estimate_phase(unitary, eigenstate, 4)

    assert np.isclose(np.sum(result["probabilities"]), 1.0)


def test_phase_resolution():
    unitary, eigenstate = create_test_system(0.375)

    result = estimate_phase(unitary, eigenstate, 4)

    assert np.isclose(result["phase_resolution"], 1 / 16)


def test_probability_values_are_nonnegative():
    unitary, eigenstate = create_test_system(0.375)

    result = estimate_phase(unitary, eigenstate, 4)

    assert np.all(result["probabilities"] >= 0)


def test_measurement_integer():
    unitary, eigenstate = create_test_system(0.375)

    result = estimate_phase(unitary, eigenstate, 4)

    assert result["measurement_integer"] == 6


def test_probability_array_size():
    unitary, eigenstate = create_test_system(0.375)

    result = estimate_phase(unitary, eigenstate, 4)

    assert len(result["probabilities"]) == 16


def test_invalid_counting_qubits():
    unitary, eigenstate = create_test_system(0.375)

    with pytest.raises(ValueError):
        estimate_phase(unitary, eigenstate, 0)


def test_non_unitary_operator():
    unitary = np.array([
        [1, 0],
        [0, 2]
    ], dtype=complex)

    eigenstate = np.array([0, 1], dtype=complex)

    with pytest.raises(ValueError):
        estimate_phase(unitary, eigenstate, 4)


def test_non_eigenstate_rejected():
    unitary, _ = create_test_system(0.375)

    eigenstate = np.array([1, 1], dtype=complex) / np.sqrt(2)

    with pytest.raises(ValueError):
        estimate_phase(unitary, eigenstate, 4)


def test_unnormalized_state_rejected():
    unitary, _ = create_test_system(0.375)

    eigenstate = np.array([0, 2], dtype=complex)

    with pytest.raises(ValueError):
        estimate_phase(unitary, eigenstate, 4)


from weyl.quantum.computing.phase_estimation import (
    build_phase_estimation_circuit,
    controlled_unitary,
    controlled_unitary_powers,
)

from weyl.quantum.computing.simulator import simulate_circuit


def simulate_qpe_probabilities(unitary, eigenstate, counting_qubits):
    """Simulate QPE and return counting-register probabilities."""

    circuit = build_phase_estimation_circuit(
        unitary,
        counting_qubits
    )

    counting_state = np.zeros(2 ** counting_qubits, dtype=complex)
    counting_state[0] = 1.0

    initial_state = np.kron(counting_state, eigenstate)

    final_state = simulate_circuit(circuit, initial_state)

    probabilities = np.abs(final_state) ** 2

    return probabilities.reshape(
        2 ** counting_qubits,
        2
    ).sum(axis=1)


def test_circuit_qpe_exact_phase():
    phase = 0.375
    unitary, eigenstate = create_test_system(phase)

    probabilities = simulate_qpe_probabilities(
        unitary,
        eigenstate,
        3
    )

    measurement = int(np.argmax(probabilities))

    assert measurement == 3
    assert np.isclose(measurement / 8, phase)


def test_circuit_qpe_probability_normalization():
    unitary, eigenstate = create_test_system(0.375)

    probabilities = simulate_qpe_probabilities(
        unitary,
        eigenstate,
        3
    )

    assert np.isclose(np.sum(probabilities), 1.0)


def test_circuit_qpe_non_exact_phase():
    phase = 0.3
    unitary, eigenstate = create_test_system(phase)

    probabilities = simulate_qpe_probabilities(
        unitary,
        eigenstate,
        3
    )

    estimated_phase = np.argmax(probabilities) / 8

    assert abs(estimated_phase - phase) <= 1 / 8


def test_circuit_qpe_different_counting_register_sizes():
    phase = 0.375
    unitary, eigenstate = create_test_system(phase)

    for counting_qubits in [2, 3, 4]:
        probabilities = simulate_qpe_probabilities(
            unitary,
            eigenstate,
            counting_qubits
        )

        assert len(probabilities) == 2 ** counting_qubits
        assert np.isclose(np.sum(probabilities), 1.0)


def test_controlled_unitary_rejects_non_unitary():
    invalid_unitary = np.array([
        [1, 0],
        [0, 2]
    ], dtype=complex)

    with pytest.raises(ValueError):
        controlled_unitary(invalid_unitary)


def test_controlled_unitary_powers_reject_invalid_count():
    unitary, _ = create_test_system(0.375)

    with pytest.raises(ValueError):
        controlled_unitary_powers(unitary, 0)


def test_qpe_circuit_has_correct_qubit_count():
    unitary, _ = create_test_system(0.375)

    circuit = build_phase_estimation_circuit(unitary, 3)

    assert circuit.number_of_qubits == 4


def test_qpe_rejects_non_unitary_operator():
    invalid_unitary = np.array([
        [1, 0],
        [0, 2]
    ], dtype=complex)

    with pytest.raises(ValueError):
        build_phase_estimation_circuit(invalid_unitary, 3)
