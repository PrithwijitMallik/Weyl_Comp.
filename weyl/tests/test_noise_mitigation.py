
import numpy as np
import pytest

from weyl.quantum.computing.noise_mitigation import (
    IDENTITY,
    PAULI_X,
    PAULI_Y,
    PAULI_Z,
    is_physical_density_matrix,
    apply_pauli_noise,
    apply_bit_flip_noise,
    apply_phase_flip_noise,
    apply_depolarizing_noise,
    bloch_vector,
    density_matrix_from_bloch_vector,
    state_fidelity,
    state_purity,
    estimate_pauli_error_rates,
    pauli_channel_from_error_rates,
    scale_pauli_noise,
    mitigate_pauli_noise,
    zero_noise_extrapolation,
    zero_noise_extrapolation_analysis,
    compare_noise_fidelity,
)


ZERO = np.array([[1, 0], [0, 0]], dtype=complex)
ONE = np.array([[0, 0], [0, 1]], dtype=complex)

PLUS_VECTOR = np.array([1, 1], dtype=complex) / np.sqrt(2)
PLUS = np.outer(PLUS_VECTOR, PLUS_VECTOR.conj())


def test_valid_density_matrix():
    assert is_physical_density_matrix(ZERO)


def test_invalid_density_matrix():
    assert not is_physical_density_matrix(np.eye(2))


def test_density_matrix_from_bloch_vector():
    rho = density_matrix_from_bloch_vector([0, 0, 1])
    assert np.allclose(rho, ZERO)


def test_invalid_bloch_vector_length():
    with pytest.raises(ValueError):
        density_matrix_from_bloch_vector([0, 1])


def test_bloch_vector_zero_state():
    assert np.allclose(bloch_vector(ZERO), [0, 0, 1])


def test_bloch_vector_plus_state():
    assert np.allclose(bloch_vector(PLUS), [1, 0, 0])


def test_bloch_vector_reconstruction():
    vector = np.array([0.2, 0.3, 0.4])
    rho = density_matrix_from_bloch_vector(vector)
    assert np.allclose(bloch_vector(rho), vector)


def test_outside_bloch_sphere_raises():
    with pytest.raises(ValueError):
        density_matrix_from_bloch_vector([1, 1, 1])


def test_pauli_noise_identity():
    result = apply_pauli_noise(ZERO)
    assert np.allclose(result, ZERO)


def test_bit_flip_noise():
    result = apply_bit_flip_noise(ZERO, 0.2)
    assert np.allclose(result, np.diag([0.8, 0.2]))


def test_phase_flip_noise_on_zero():
    result = apply_phase_flip_noise(ZERO, 0.3)
    assert np.allclose(result, ZERO)


def test_phase_flip_noise_on_plus():
    result = apply_phase_flip_noise(PLUS, 0.25)
    expected = np.array(
        [[0.5, 0.25], [0.25, 0.5]],
        dtype=complex,
    )
    assert np.allclose(result, expected)


def test_depolarizing_noise():
    result = apply_depolarizing_noise(ZERO, 0.4)
    expected = np.diag([0.8, 0.2])
    assert np.allclose(result, expected)


def test_pauli_noise_preserves_trace():
    result = apply_pauli_noise(
        PLUS,
        p_x=0.1,
        p_y=0.2,
        p_z=0.3,
    )
    assert np.isclose(np.trace(result), 1.0)


def test_pauli_noise_preserves_physicality():
    result = apply_pauli_noise(
        PLUS,
        p_x=0.1,
        p_y=0.2,
        p_z=0.3,
    )
    assert is_physical_density_matrix(result)


def test_total_probability_above_one_raises():
    with pytest.raises(ValueError):
        apply_pauli_noise(ZERO, p_x=0.5, p_y=0.5, p_z=0.1)


@pytest.mark.parametrize("probability", [-0.1, 1.1, float("nan")])
def test_invalid_noise_probability(probability):
    with pytest.raises(ValueError):
        apply_bit_flip_noise(ZERO, probability)


def test_purity_of_pure_state():
    assert np.isclose(state_purity(ZERO), 1.0)


def test_purity_of_maximally_mixed_state():
    mixed = IDENTITY / 2
    assert np.isclose(state_purity(mixed), 0.5)


def test_fidelity_identical_states():
    assert np.isclose(state_fidelity(ZERO, ZERO), 1.0)


def test_fidelity_orthogonal_states():
    assert np.isclose(state_fidelity(ZERO, ONE), 0.0)


def test_fidelity_pure_and_mixed():
    assert np.isclose(state_fidelity(ZERO, IDENTITY / 2), 0.5)


def test_fidelity_is_symmetric():
    assert np.isclose(
        state_fidelity(ZERO, PLUS),
        state_fidelity(PLUS, ZERO),
    )


def test_estimate_pauli_error_rates():
    chi = np.diag([0.7, 0.1, 0.1, 0.1]).astype(complex)
    rates = estimate_pauli_error_rates(chi)

    assert np.isclose(rates["p_I"], 0.7)
    assert np.isclose(rates["p_X"], 0.1)
    assert np.isclose(rates["p_Y"], 0.1)
    assert np.isclose(rates["p_Z"], 0.1)


def test_non_diagonal_chi_estimation_raises():
    chi = np.eye(4, dtype=complex) / 4
    chi[0, 1] = 0.1
    chi[1, 0] = 0.1

    with pytest.raises(ValueError):
        estimate_pauli_error_rates(chi)


def test_pauli_channel_from_rates():
    rates = {
        "p_X": 0.1,
        "p_Y": 0.1,
        "p_Z": 0.1,
    }

    kraus = pauli_channel_from_error_rates(rates)
    completeness = sum(
        (k.conj().T @ k for k in kraus),
        np.zeros((2, 2), dtype=complex),
    )

    assert np.allclose(completeness, IDENTITY)


def test_scale_pauli_noise():
    result = scale_pauli_noise(0.1, 0.1, 0.1, 2)

    assert np.isclose(result["p_x"], 0.2)
    assert np.isclose(result["p_y"], 0.2)
    assert np.isclose(result["p_z"], 0.2)


def test_scaled_noise_above_one_raises():
    with pytest.raises(ValueError):
        scale_pauli_noise(0.3, 0.3, 0.3, 2)


def test_bit_flip_inverse_mitigation():
    original = PLUS
    noisy = apply_bit_flip_noise(original, 0.1)

    result = mitigate_pauli_noise(
        noisy,
        p_x=0.1,
    )

    assert result["is_physical"]
    assert np.allclose(
        result["mitigated_density_matrix"],
        original,
        atol=1e-9,
    )


def test_phase_flip_inverse_mitigation():
    original = PLUS
    noisy = apply_phase_flip_noise(original, 0.1)

    result = mitigate_pauli_noise(
        noisy,
        p_z=0.1,
    )

    assert result["is_physical"]
    assert np.allclose(
        result["mitigated_density_matrix"],
        original,
        atol=1e-9,
    )


def test_inverse_mitigation_singular_channel_raises():
    with pytest.raises(ValueError):
        mitigate_pauli_noise(ZERO, p_x=0.5)


def test_inverse_mitigation_rejects_invalid_input():
    with pytest.raises(ValueError):
        mitigate_pauli_noise(np.eye(2), p_x=0.1)


def test_zero_noise_extrapolation_linear():
    scales = [1, 2, 3]
    values = [0.8, 0.6, 0.4]

    estimate = zero_noise_extrapolation(
        scales,
        values,
        polynomial_order=1,
    )

    assert np.isclose(estimate, 1.0)



def test_zero_noise_extrapolation_quadratic():
    scales = [1, 2, 3]
    values = [0.9, 0.6, 0.1]

    estimate = zero_noise_extrapolation(
        scales,
        values,
        polynomial_order=2,
    )

    assert np.isclose(estimate, 1.0)

def test_zero_noise_extrapolation_analysis():
    result = zero_noise_extrapolation_analysis(
        [1, 2, 3],
        [0.8, 0.6, 0.4],
        polynomial_order=1,
    )

    assert np.isclose(result["zero_noise_estimate"], 1.0)
    assert result["residual_sum_squares"] < 1e-10


def test_zero_noise_extrapolation_invalid_lengths():
    with pytest.raises(ValueError):
        zero_noise_extrapolation([1, 2], [0.8])


def test_zero_noise_extrapolation_duplicate_scales():
    with pytest.raises(ValueError):
        zero_noise_extrapolation([1, 1], [0.8, 0.7])


def test_zero_noise_extrapolation_invalid_order():
    with pytest.raises(ValueError):
        zero_noise_extrapolation(
            [1, 2],
            [0.8, 0.7],
            polynomial_order=2,
        )


def test_compare_noise_fidelity():
    noisy = apply_bit_flip_noise(PLUS, 0.2)

    result = compare_noise_fidelity(PLUS, noisy)

    assert result["noisy_fidelity"] < 1.0


def test_compare_mitigated_fidelity():
    original = ZERO
    noisy = apply_bit_flip_noise(original, 0.1)

    mitigated = mitigate_pauli_noise(
        noisy,
        p_x=0.1,
    )

    result = compare_noise_fidelity(
        original,
        noisy,
        mitigated["mitigated_density_matrix"],
    )

    assert result["mitigated_fidelity"] > result["noisy_fidelity"]
    assert np.isclose(result["mitigated_fidelity"], 1.0)
