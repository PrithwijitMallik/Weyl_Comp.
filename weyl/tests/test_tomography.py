
import numpy as np
import pytest

from weyl.quantum.computing.tomography import (
    validate_density_matrix,
    create_density_matrix,
    pauli_expectation,
    simulate_pauli_measurements,
    calculate_measurement_statistics,
    reconstruct_density_matrix,
    reconstruct_from_measurements,
)


def test_valid_density_matrix():
    rho = np.array([
        [0.5, 0.5],
        [0.5, 0.5]
    ], dtype=complex)

    assert validate_density_matrix(rho) is True


def test_invalid_density_matrix_shape():
    with pytest.raises(ValueError):
        validate_density_matrix(np.eye(3))


def test_non_hermitian_density_matrix():
    rho = np.array([
        [0.5, 1.0],
        [0.0, 0.5]
    ], dtype=complex)

    with pytest.raises(ValueError):
        validate_density_matrix(rho)


def test_density_matrix_wrong_trace():
    rho = np.array([
        [0.5, 0.0],
        [0.0, 0.3]
    ], dtype=complex)

    with pytest.raises(ValueError):
        validate_density_matrix(rho)


def test_density_matrix_negative_eigenvalue():
    rho = np.array([
        [1.2, 0.0],
        [0.0, -0.2]
    ], dtype=complex)

    with pytest.raises(ValueError):
        validate_density_matrix(rho)


def test_density_matrix_non_finite_values():
    rho = np.array([
        [np.nan, 0.0],
        [0.0, 1.0]
    ], dtype=complex)

    with pytest.raises(ValueError):
        validate_density_matrix(rho)


def test_create_density_matrix():
    state = np.array([1, 0], dtype=complex)

    rho = create_density_matrix(state)

    expected = np.array([
        [1, 0],
        [0, 0]
    ], dtype=complex)

    assert np.allclose(rho, expected)


def test_create_density_matrix_plus_state():
    state = np.array([1, 1], dtype=complex) / np.sqrt(2)

    rho = create_density_matrix(state)

    expected = np.array([
        [0.5, 0.5],
        [0.5, 0.5]
    ], dtype=complex)

    assert np.allclose(rho, expected)


def test_create_density_matrix_rejects_unnormalized_state():
    state = np.array([1, 1], dtype=complex)

    with pytest.raises(ValueError):
        create_density_matrix(state)


def test_create_density_matrix_rejects_wrong_shape():
    state = np.array([1, 0, 0], dtype=complex)

    with pytest.raises(ValueError):
        create_density_matrix(state)


def test_pauli_expectations_zero_state():
    rho = np.array([
        [1, 0],
        [0, 0]
    ], dtype=complex)

    assert np.isclose(pauli_expectation(rho, "X"), 0)
    assert np.isclose(pauli_expectation(rho, "Y"), 0)
    assert np.isclose(pauli_expectation(rho, "Z"), 1)


def test_pauli_expectations_plus_state():
    state = np.array([1, 1], dtype=complex) / np.sqrt(2)
    rho = create_density_matrix(state)

    assert np.isclose(pauli_expectation(rho, "X"), 1)
    assert np.isclose(pauli_expectation(rho, "Y"), 0)
    assert np.isclose(pauli_expectation(rho, "Z"), 0)


def test_pauli_expectation_invalid_basis():
    rho = np.eye(2, dtype=complex) / 2

    with pytest.raises(ValueError):
        pauli_expectation(rho, "A")


def test_simulate_measurements():
    rho = np.eye(2, dtype=complex) / 2

    results = simulate_pauli_measurements(
        rho,
        shots=1000,
        seed=42
    )

    assert set(results.keys()) == {"X", "Y", "Z"}

    for outcomes in results.values():
        assert len(outcomes) == 1000
        assert np.all(np.isin(outcomes, [-1, 1]))


def test_measurement_simulation_is_reproducible():
    rho = np.eye(2, dtype=complex) / 2

    first = simulate_pauli_measurements(
        rho,
        shots=100,
        seed=42
    )

    second = simulate_pauli_measurements(
        rho,
        shots=100,
        seed=42
    )

    for basis in ("X", "Y", "Z"):
        assert np.array_equal(first[basis], second[basis])


def test_measurement_simulation_rejects_zero_shots():
    rho = np.eye(2, dtype=complex) / 2

    with pytest.raises(ValueError):
        simulate_pauli_measurements(rho, shots=0)


def test_measurement_simulation_rejects_boolean_shots():
    rho = np.eye(2, dtype=complex) / 2

    with pytest.raises(ValueError):
        simulate_pauli_measurements(rho, shots=True)


def test_measurement_statistics():
    results = {
        "X": np.array([1, 1, -1, -1]),
        "Y": np.array([1, 1, 1, -1]),
        "Z": np.array([-1, -1, -1, -1]),
    }

    statistics = calculate_measurement_statistics(results)

    assert statistics["X"]["expectation"] == 0
    assert statistics["Y"]["expectation"] == 0.5
    assert statistics["Z"]["expectation"] == -1

    assert statistics["X"]["shots"] == 4
    assert statistics["X"]["plus_count"] == 2
    assert statistics["X"]["minus_count"] == 2


def test_measurement_statistics_rejects_invalid_outcomes():
    results = {
        "X": np.array([1, 0]),
        "Y": np.array([1, -1]),
        "Z": np.array([1, -1]),
    }

    with pytest.raises(ValueError):
        calculate_measurement_statistics(results)


def test_measurement_statistics_rejects_missing_basis():
    results = {
        "X": np.array([1, -1]),
        "Y": np.array([1, -1]),
    }

    with pytest.raises(ValueError):
        calculate_measurement_statistics(results)


def test_reconstruct_plus_state():
    expectations = {
        "X": 1,
        "Y": 0,
        "Z": 0,
    }

    rho = reconstruct_density_matrix(expectations)

    expected = np.array([
        [0.5, 0.5],
        [0.5, 0.5]
    ], dtype=complex)

    assert np.allclose(rho, expected)


def test_reconstruct_zero_state():
    expectations = {
        "X": 0,
        "Y": 0,
        "Z": 1,
    }

    rho = reconstruct_density_matrix(expectations)

    expected = np.array([
        [1, 0],
        [0, 0]
    ], dtype=complex)

    assert np.allclose(rho, expected)


def test_reconstruction_rejects_missing_expectation():
    expectations = {
        "X": 1,
        "Y": 0,
    }

    with pytest.raises(ValueError):
        reconstruct_density_matrix(expectations)


def test_reconstruction_rejects_out_of_range_expectation():
    expectations = {
        "X": 1.5,
        "Y": 0,
        "Z": 0,
    }

    with pytest.raises(ValueError):
        reconstruct_density_matrix(expectations)


def test_end_to_end_tomography():
    state = np.array([1, 1], dtype=complex) / np.sqrt(2)

    original = create_density_matrix(state)

    measurements = simulate_pauli_measurements(
        original,
        shots=10000,
        seed=42
    )

    result = reconstruct_from_measurements(measurements)

    reconstructed = result["density_matrix"]

    assert reconstructed.shape == (2, 2)
    assert np.allclose(
        reconstructed,
        original,
        atol=0.02
    )


def test_exact_measurements_reconstruct_valid_state():
    measurements = {
        "X": np.ones(100, dtype=int),
        "Y": np.array([1, -1] * 50),
        "Z": np.array([1, -1] * 50),
    }

    result = reconstruct_from_measurements(measurements)

    rho = result["density_matrix"]

    assert validate_density_matrix(rho)
    assert np.allclose(
        rho,
        np.array([
            [0.5, 0.5],
            [0.5, 0.5]
        ], dtype=complex)
    )
