
import numpy as np
import pytest

from weyl.quantum.computing.hamiltonian_simulation import (
    validate_hamiltonian,
    build_time_evolution_operator,
    simulate_hamiltonian_evolution,
    simulate_hamiltonian_evolution_steps,
    calculate_energy_expectation,
    calculate_energy_variance,
)


PAULI_X = np.array(
    [[0, 1], [1, 0]],
    dtype=complex,
)

PAULI_Z = np.array(
    [[1, 0], [0, -1]],
    dtype=complex,
)

IDENTITY = np.eye(2, dtype=complex)

PLUS_STATE = np.array(
    [1, 1],
    dtype=complex,
) / np.sqrt(2)

ZERO_STATE = np.array([1, 0], dtype=complex)


def test_validate_hermitian_hamiltonian():
    result = validate_hamiltonian(PAULI_X)
    assert np.allclose(result, PAULI_X)


def test_validate_rejects_non_square_matrix():
    with pytest.raises(ValueError):
        validate_hamiltonian(np.ones((2, 3)))


def test_validate_rejects_non_hermitian_matrix():
    matrix = np.array([[0, 1], [0, 0]], dtype=complex)

    with pytest.raises(ValueError):
        validate_hamiltonian(matrix)


def test_validate_rejects_non_finite_matrix():
    matrix = np.array([[1, 0], [0, np.nan]])

    with pytest.raises(ValueError):
        validate_hamiltonian(matrix)


def test_validate_rejects_invalid_tolerance():
    with pytest.raises(ValueError):
        validate_hamiltonian(IDENTITY, tolerance=0)


def test_evolution_operator_is_unitary():
    unitary = build_time_evolution_operator(PAULI_X, 0.7)

    assert np.allclose(
        unitary.conj().T @ unitary,
        IDENTITY,
    )


def test_zero_time_returns_identity():
    unitary = build_time_evolution_operator(PAULI_X, 0)

    assert np.allclose(unitary, IDENTITY)


def test_evolution_operator_is_hermitian_inverse():
    time = 0.43

    forward = build_time_evolution_operator(PAULI_X, time)
    backward = build_time_evolution_operator(PAULI_X, -time)

    assert np.allclose(backward, forward.conj().T)


def test_pauli_x_evolution_analytical_solution():
    time = 0.4

    result = simulate_hamiltonian_evolution(
        PAULI_X,
        ZERO_STATE,
        time,
    )

    expected = np.array(
        [np.cos(time), -1j * np.sin(time)],
        dtype=complex,
    )

    assert np.allclose(result["state"], expected)


def test_state_norm_is_preserved():
    result = simulate_hamiltonian_evolution(
        PAULI_X,
        ZERO_STATE,
        1.2,
    )

    assert np.isclose(np.linalg.norm(result["state"]), 1.0)


def test_energy_expectation_is_conserved():
    initial = np.array([1, 1j], dtype=complex) / np.sqrt(2)

    result = simulate_hamiltonian_evolution(
        PAULI_Z,
        initial,
        1.7,
    )

    assert np.isclose(
        result["energy_expectation"],
        calculate_energy_expectation(PAULI_Z, initial),
    )


def test_energy_variance_eigenstate_is_zero():
    variance = calculate_energy_variance(
        PAULI_Z,
        ZERO_STATE,
    )

    assert np.isclose(variance, 0.0)


def test_energy_variance_superposition():
    variance = calculate_energy_variance(
        PAULI_Z,
        PLUS_STATE,
    )

    assert np.isclose(variance, 1.0)


def test_energy_expectation():
    expectation = calculate_energy_expectation(
        PAULI_Z,
        PLUS_STATE,
    )

    assert np.isclose(expectation, 0.0)


def test_evolution_preserves_energy_variance():
    initial = PLUS_STATE

    result = simulate_hamiltonian_evolution(
        PAULI_Z,
        initial,
        2.3,
    )

    assert np.isclose(
        result["energy_variance"],
        1.0,
    )


def test_multiple_time_evolution_shape():
    times = np.linspace(0, 2, 11)

    result = simulate_hamiltonian_evolution_steps(
        PAULI_X,
        ZERO_STATE,
        times,
    )

    assert result["states"].shape == (11, 2)
    assert result["unitaries"].shape == (11, 2, 2)


def test_multiple_time_evolution_matches_single_evolution():
    times = np.array([0.0, 0.2, 0.7, 1.4])

    result = simulate_hamiltonian_evolution_steps(
        PAULI_X,
        ZERO_STATE,
        times,
    )

    for index, time in enumerate(times):
        single = simulate_hamiltonian_evolution(
            PAULI_X,
            ZERO_STATE,
            time,
        )

        assert np.allclose(
            result["states"][index],
            single["state"],
        )


def test_multiple_time_states_are_normalized():
    times = np.linspace(-2, 2, 21)

    result = simulate_hamiltonian_evolution_steps(
        PAULI_X,
        ZERO_STATE,
        times,
    )

    norms = np.linalg.norm(result["states"], axis=1)

    assert np.allclose(norms, 1.0)


def test_multiple_time_energy_is_conserved():
    times = np.linspace(0, 5, 30)

    result = simulate_hamiltonian_evolution_steps(
        PAULI_Z,
        PLUS_STATE,
        times,
    )

    assert np.allclose(
        result["energy_expectations"],
        result["energy_expectations"][0],
    )


def test_rejects_invalid_initial_state_dimension():
    with pytest.raises(ValueError):
        simulate_hamiltonian_evolution(
            PAULI_X,
            np.array([1, 0, 0]),
            1.0,
        )


def test_rejects_unnormalized_initial_state():
    with pytest.raises(ValueError):
        simulate_hamiltonian_evolution(
            PAULI_X,
            np.array([1, 1]),
            1.0,
        )


def test_rejects_non_finite_initial_state():
    with pytest.raises(ValueError):
        simulate_hamiltonian_evolution(
            PAULI_X,
            np.array([np.nan, 0]),
            1.0,
        )


@pytest.mark.parametrize("time", [np.nan, np.inf, -np.inf])
def test_rejects_non_finite_time(time):
    with pytest.raises(ValueError):
        build_time_evolution_operator(PAULI_X, time)


def test_rejects_boolean_time():
    with pytest.raises(ValueError):
        build_time_evolution_operator(PAULI_X, True)


def test_rejects_empty_time_sequence():
    with pytest.raises(ValueError):
        simulate_hamiltonian_evolution_steps(
            PAULI_X,
            ZERO_STATE,
            [],
        )


def test_rejects_non_finite_time_sequence():
    with pytest.raises(ValueError):
        simulate_hamiltonian_evolution_steps(
            PAULI_X,
            ZERO_STATE,
            [0, np.inf],
        )


def test_result_contains_expected_fields():
    result = simulate_hamiltonian_evolution(
        PAULI_X,
        ZERO_STATE,
        0.5,
    )

    expected_keys = {
        "state",
        "unitary",
        "hamiltonian",
        "initial_state",
        "time",
        "energy_expectation",
        "energy_variance",
    }

    assert set(result.keys()) == expected_keys


def test_global_phase_does_not_change_probabilities():
    time = 0.8

    result = simulate_hamiltonian_evolution(
        PAULI_Z,
        PLUS_STATE,
        time,
    )

    probabilities = np.abs(result["state"]) ** 2

    assert np.allclose(probabilities, [0.5, 0.5])
