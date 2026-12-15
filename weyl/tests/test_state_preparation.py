
import numpy as np
import pytest

from weyl.quantum.computing.state_preparation import (
    validate_target_state,
    prepare_single_qubit_state,
    build_state_preparation_unitary,
    build_state_preparation_circuit,
    simulate_state_preparation,
    sample_prepared_state,
)


def test_validate_normalized_state():
    state = np.array([1 / np.sqrt(2), 1 / np.sqrt(2)])

    result = validate_target_state(state)

    assert np.allclose(result, state)


def test_validate_rejects_non_normalized_state():
    with pytest.raises(ValueError):
        validate_target_state([1, 1])


def test_validate_rejects_wrong_dimensions():
    with pytest.raises(ValueError):
        validate_target_state([1, 0, 0])


def test_validate_rejects_non_finite_amplitudes():
    with pytest.raises(ValueError):
        validate_target_state([np.nan, 0])


def test_validate_rejects_wrong_qubit_count():
    with pytest.raises(ValueError):
        validate_target_state([1, 0], number_of_qubits=2)


def test_prepare_single_qubit_state():
    state = prepare_single_qubit_state(
        1 / np.sqrt(2),
        1j / np.sqrt(2)
    )

    assert np.allclose(np.linalg.norm(state), 1.0)


def test_single_qubit_preparation_unitary():
    target = np.array([1 / np.sqrt(2), 1j / np.sqrt(2)])

    unitary = build_state_preparation_unitary(target)

    assert np.allclose(unitary[:, 0], target)
    assert np.allclose(
        unitary.conj().T @ unitary,
        np.eye(2)
    )


def test_two_qubit_preparation_unitary():
    target = np.array([0, 1, 1, 0], dtype=complex) / np.sqrt(2)

    unitary = build_state_preparation_unitary(target)

    assert np.allclose(unitary[:, 0], target)
    assert np.allclose(
        unitary.conj().T @ unitary,
        np.eye(4)
    )


def test_three_qubit_preparation_unitary():
    target = np.ones(8, dtype=complex) / np.sqrt(8)

    unitary = build_state_preparation_unitary(target)

    assert np.allclose(unitary[:, 0], target)
    assert np.allclose(
        unitary.conj().T @ unitary,
        np.eye(8)
    )


def test_build_single_qubit_circuit():
    target = np.array([1, 1j], dtype=complex) / np.sqrt(2)

    circuit = build_state_preparation_circuit(target)

    assert circuit.number_of_qubits == 1


def test_build_multi_qubit_circuit():
    target = np.array([0, 1, 1, 0], dtype=complex) / np.sqrt(2)

    circuit = build_state_preparation_circuit(target)

    assert circuit.number_of_qubits == 2


def test_simulate_basis_state_preparation():
    target = np.array([0, 0, 0, 1], dtype=complex)

    result = simulate_state_preparation(target)

    assert np.allclose(result["prepared_state"], target)
    assert result["fidelity"] == pytest.approx(1.0)
    assert result["number_of_qubits"] == 2


def test_simulate_bell_state_preparation():
    target = np.array([1, 0, 0, 1], dtype=complex) / np.sqrt(2)

    result = simulate_state_preparation(target)

    assert np.allclose(result["prepared_state"], target)
    assert result["fidelity"] == pytest.approx(1.0)


def test_simulate_complex_state_preparation():
    target = np.array(
        [1, 1j, -1, -1j],
        dtype=complex
    ) / 2

    result = simulate_state_preparation(target)

    assert np.allclose(result["prepared_state"], target)
    assert result["fidelity"] == pytest.approx(1.0)


def test_sampling_counts_sum_to_shots():
    target = np.array([1, 1], dtype=complex) / np.sqrt(2)

    result = sample_prepared_state(
        target,
        shots=1000,
        seed=42
    )

    assert sum(result["counts"].values()) == 1000


def test_sampling_reproducibility():
    target = np.array([1, 1], dtype=complex) / np.sqrt(2)

    first = sample_prepared_state(target, shots=100, seed=42)
    second = sample_prepared_state(target, shots=100, seed=42)

    assert first["counts"] == second["counts"]


def test_sampling_probabilities():
    target = np.array([1, 0, 0, 1], dtype=complex) / np.sqrt(2)

    result = sample_prepared_state(target, shots=1000, seed=42)

    assert np.allclose(
        result["probabilities"],
        [0.5, 0, 0, 0.5]
    )


def test_sampling_rejects_invalid_shots():
    target = np.array([1, 0], dtype=complex)

    with pytest.raises(ValueError):
        sample_prepared_state(target, shots=0)


def test_global_phase_fidelity():
    target = np.array([1, 1], dtype=complex) / np.sqrt(2)

    result = simulate_state_preparation(
        np.exp(1j * 0.7) * target
    )

    assert result["fidelity"] == pytest.approx(1.0)


def test_prepared_state_is_normalized():
    target = np.array([1, 2j, 3, 4], dtype=complex)
    target /= np.linalg.norm(target)

    result = simulate_state_preparation(target)

    assert np.linalg.norm(result["prepared_state"]) == pytest.approx(1.0)
