
import numpy as np
import pytest

from weyl.quantum.computing.multi_qubit_tomography import (
    validate_multi_qubit_density_matrix,
    create_multi_qubit_density_matrix,
    multi_qubit_pauli_operator,
    multi_qubit_pauli_expectation,
    generate_measurement_settings,
    simulate_multi_qubit_measurements,
    calculate_multi_qubit_measurement_statistics,
    reconstruct_multi_qubit_density_matrix,
    reconstruct_multi_qubit_from_measurements,
)


def bell_state():
    return np.array([1, 0, 0, 1], dtype=complex) / np.sqrt(2)


def ghz_state():
    return np.array(
        [1, 0, 0, 0, 0, 0, 0, 1],
        dtype=complex
    ) / np.sqrt(2)


def test_valid_two_qubit_density_matrix():
    rho = create_multi_qubit_density_matrix(bell_state())

    assert validate_multi_qubit_density_matrix(rho)


def test_valid_three_qubit_density_matrix():
    rho = create_multi_qubit_density_matrix(ghz_state())

    assert validate_multi_qubit_density_matrix(rho)


def test_reject_non_square_matrix():
    with pytest.raises(ValueError):
        validate_multi_qubit_density_matrix(
            np.zeros((2, 3))
        )


def test_reject_non_power_of_two_dimension():
    with pytest.raises(ValueError):
        validate_multi_qubit_density_matrix(
            np.eye(3) / 3
        )


def test_reject_non_hermitian_matrix():
    rho = np.array([
        [0.5, 0.2],
        [0.0, 0.5]
    ], dtype=complex)

    with pytest.raises(ValueError):
        validate_multi_qubit_density_matrix(rho)


def test_reject_wrong_trace():
    rho = np.eye(2, dtype=complex) * 0.3

    with pytest.raises(ValueError):
        validate_multi_qubit_density_matrix(rho)


def test_reject_negative_eigenvalue():
    rho = np.array([
        [1.2, 0],
        [0, -0.2]
    ], dtype=complex)

    with pytest.raises(ValueError):
        validate_multi_qubit_density_matrix(rho)


def test_reject_non_finite_matrix():
    rho = np.eye(2, dtype=complex)
    rho[0, 0] = np.nan

    with pytest.raises(ValueError):
        validate_multi_qubit_density_matrix(rho)


def test_reject_invalid_tolerance():
    with pytest.raises(ValueError):
        validate_multi_qubit_density_matrix(
            np.eye(2) / 2,
            tolerance=0
        )


def test_create_bell_density_matrix():
    rho = create_multi_qubit_density_matrix(bell_state())

    expected = np.zeros((4, 4), dtype=complex)
    expected[0, 0] = 0.5
    expected[0, 3] = 0.5
    expected[3, 0] = 0.5
    expected[3, 3] = 0.5

    assert np.allclose(rho, expected)


def test_create_ghz_density_matrix():
    rho = create_multi_qubit_density_matrix(ghz_state())

    assert rho.shape == (8, 8)
    assert np.isclose(np.trace(rho), 1)


def test_reject_unnormalized_state():
    state = np.array([1, 1, 1, 1], dtype=complex)

    with pytest.raises(ValueError):
        create_multi_qubit_density_matrix(state)


def test_reject_wrong_state_dimension():
    state = np.array([1, 0, 0], dtype=complex)

    with pytest.raises(ValueError):
        create_multi_qubit_density_matrix(state)


def test_reject_non_finite_state():
    state = np.array([np.nan, 0], dtype=complex)

    with pytest.raises(ValueError):
        create_multi_qubit_density_matrix(state)


def test_pauli_operator_tensor_product():
    operator = multi_qubit_pauli_operator("XZ")

    expected = np.kron(
        np.array([[0, 1], [1, 0]]),
        np.array([[1, 0], [0, -1]])
    )

    assert np.allclose(operator, expected)


def test_pauli_operator_identity():
    operator = multi_qubit_pauli_operator("II")

    assert np.allclose(operator, np.eye(4))


def test_reject_invalid_pauli_string():
    with pytest.raises(ValueError):
        multi_qubit_pauli_operator("XA")


def test_bell_state_correlations():
    rho = create_multi_qubit_density_matrix(bell_state())

    assert np.isclose(
        multi_qubit_pauli_expectation(rho, "XX"), 1
    )

    assert np.isclose(
        multi_qubit_pauli_expectation(rho, "YY"), -1
    )

    assert np.isclose(
        multi_qubit_pauli_expectation(rho, "ZZ"), 1
    )


def test_ghz_state_correlations():
    rho = create_multi_qubit_density_matrix(ghz_state())

    assert np.isclose(
        multi_qubit_pauli_expectation(rho, "ZZZ"), 0
    )

    assert np.isclose(
        multi_qubit_pauli_expectation(rho, "XXX"), 1
    )

    assert np.isclose(
        multi_qubit_pauli_expectation(rho, "ZZI"), 1
    )


def test_reject_pauli_string_wrong_length():
    rho = create_multi_qubit_density_matrix(bell_state())

    with pytest.raises(ValueError):
        multi_qubit_pauli_expectation(rho, "X")


def test_measurement_settings_two_qubits():
    settings = generate_measurement_settings(2)

    assert len(settings) == 9
    assert "XX" in settings
    assert "YY" in settings
    assert "ZZ" in settings


def test_measurement_settings_three_qubits():
    settings = generate_measurement_settings(3)

    assert len(settings) == 27
    assert "XXX" in settings
    assert "YYY" in settings
    assert "ZZZ" in settings


def test_reject_invalid_number_of_qubits():
    with pytest.raises(ValueError):
        generate_measurement_settings(0)


def test_simulate_bell_measurements():
    rho = create_multi_qubit_density_matrix(bell_state())

    results = simulate_multi_qubit_measurements(
        rho,
        shots=1000,
        seed=42
    )

    assert len(results) == 9

    for setting, outcomes in results.items():
        assert outcomes.shape == (1000, 2)
        assert len(setting) == 2
        assert np.all(np.isin(outcomes, [-1, 1]))


def test_simulation_is_reproducible():
    rho = create_multi_qubit_density_matrix(bell_state())

    first = simulate_multi_qubit_measurements(
        rho, shots=100, seed=42
    )

    second = simulate_multi_qubit_measurements(
        rho, shots=100, seed=42
    )

    for setting in first:
        assert np.array_equal(first[setting], second[setting])


def test_reject_zero_shots():
    rho = create_multi_qubit_density_matrix(bell_state())

    with pytest.raises(ValueError):
        simulate_multi_qubit_measurements(rho, shots=0)


def test_reject_boolean_shots():
    rho = create_multi_qubit_density_matrix(bell_state())

    with pytest.raises(ValueError):
        simulate_multi_qubit_measurements(rho, shots=True)


def test_measurement_statistics():
    results = {
        "XX": np.array([
            [1, 1],
            [1, -1],
            [-1, 1],
            [-1, -1]
        ])
    }

    statistics = calculate_multi_qubit_measurement_statistics(results)

    assert statistics["XX"]["shots"] == 4
    assert statistics["XX"]["outcome_counts"] == {
        "00": 1,
        "01": 1,
        "10": 1,
        "11": 1
    }

    assert np.allclose(
        statistics["XX"]["qubit_expectations"],
        [0, 0]
    )


def test_reject_invalid_measurement_outcomes():
    results = {
        "XX": np.array([
            [1, 0],
            [-1, 1]
        ])
    }

    with pytest.raises(ValueError):
        calculate_multi_qubit_measurement_statistics(results)


def test_reject_mismatched_measurement_shape():
    results = {
        "XX": np.ones((10, 3), dtype=int)
    }

    with pytest.raises(ValueError):
        calculate_multi_qubit_measurement_statistics(results)


def test_reconstruct_bell_state_from_exact_expectations():
    expectations = {}

    import itertools

    for operators in itertools.product(
        ("I", "X", "Y", "Z"),
        repeat=2
    ):
        pauli_string = "".join(operators)

        if pauli_string == "II":
            expectations[pauli_string] = 1
        elif pauli_string in ("XX", "ZZ"):
            expectations[pauli_string] = 1
        elif pauli_string == "YY":
            expectations[pauli_string] = -1
        else:
            expectations[pauli_string] = 0

    reconstructed = reconstruct_multi_qubit_density_matrix(
        expectations
    )

    original = create_multi_qubit_density_matrix(bell_state())

    assert np.allclose(reconstructed, original)


def test_reconstruction_rejects_missing_pauli_value():
    expectations = {
        "II": 1,
        "IX": 0
    }

    with pytest.raises(ValueError):
        reconstruct_multi_qubit_density_matrix(expectations)


def test_reconstruction_rejects_invalid_expectation():
    expectations = {
        "II": 1,
        "IX": 1.5
    }

    with pytest.raises(ValueError):
        reconstruct_multi_qubit_density_matrix(expectations)


def test_reconstruction_rejects_invalid_identity_value():
    expectations = {
        "II": 0.5
    }

    with pytest.raises(ValueError):
        reconstruct_multi_qubit_density_matrix(expectations)


def test_end_to_end_bell_state_tomography():
    original = create_multi_qubit_density_matrix(bell_state())

    measurements = simulate_multi_qubit_measurements(
        original,
        shots=10000,
        seed=42
    )

    result = reconstruct_multi_qubit_from_measurements(
        measurements
    )

    reconstructed = result["density_matrix"]

    assert reconstructed.shape == (4, 4)
    assert np.allclose(
        reconstructed,
        original,
        atol=0.02
    )

    assert np.isclose(
        result["expectation_values"]["XX"], 1
    )

    assert np.isclose(
        result["expectation_values"]["YY"], -1
    )

    assert np.isclose(
        result["expectation_values"]["ZZ"], 1
    )


def test_end_to_end_ghz_state_tomography():
    original = create_multi_qubit_density_matrix(ghz_state())

    measurements = simulate_multi_qubit_measurements(
        original,
        shots=10000,
        seed=42
    )

    result = reconstruct_multi_qubit_from_measurements(
        measurements
    )

    assert np.allclose(
        result["density_matrix"],
        original,
        atol=0.03
    )


def test_reconstruction_rejects_incomplete_settings():
    results = {
        "XX": np.ones((100, 2), dtype=int)
    }

    with pytest.raises(ValueError):
        reconstruct_multi_qubit_from_measurements(results)
