
import numpy as np
import pytest

from weyl.quantum.computing.process_tomography import (
    IDENTITY,
    PAULI_X,
    PAULI_Y,
    PAULI_Z,
    validate_kraus_channel,
    validate_quantum_channel,
    apply_quantum_channel,
    create_choi_matrix,
    validate_choi_matrix,
    kraus_to_chi,
    validate_chi_matrix,
    chi_to_choi,
    choi_to_chi,
    reconstruct_kraus_operators,
    reconstruct_process_from_choi,
    process_fidelity,
    average_gate_fidelity,
    prepare_process_input_states,
    reconstruct_choi_from_output_states,
    reconstruct_process_from_outputs,
    simulate_process_outputs,
    process_tomography,
    create_depolarizing_channel,
    create_bit_flip_channel,
    create_phase_flip_channel,
    create_identity_channel,
    create_unitary_channel,
    identify_dominant_pauli_process,
)


def test_identity_channel_is_valid():
    assert validate_kraus_channel(create_identity_channel())


def test_bit_flip_channel_is_valid():
    assert validate_kraus_channel(create_bit_flip_channel(0.2))


def test_phase_flip_channel_is_valid():
    assert validate_kraus_channel(create_phase_flip_channel(0.2))


def test_depolarizing_channel_is_valid():
    assert validate_kraus_channel(create_depolarizing_channel(0.3))


def test_channel_alias():
    assert validate_quantum_channel(create_identity_channel())


def test_invalid_channel_raises():
    with pytest.raises(ValueError):
        validate_kraus_channel([2 * IDENTITY])


def test_empty_kraus_list_raises():
    with pytest.raises(ValueError):
        validate_kraus_channel([])


def test_identity_channel_preserves_state():
    rho = np.array([[0.7, 0.2], [0.2, 0.3]], dtype=complex)
    result = apply_quantum_channel(rho, create_identity_channel())
    assert np.allclose(result, rho)


def test_bit_flip_channel():
    rho = np.array([[1, 0], [0, 0]], dtype=complex)
    result = apply_quantum_channel(rho, create_bit_flip_channel(0.25))
    assert np.allclose(result, np.diag([0.75, 0.25]))


def test_phase_flip_channel():
    plus = np.array([1, 1], dtype=complex) / np.sqrt(2)
    rho = np.outer(plus, plus.conj())
    result = apply_quantum_channel(rho, create_phase_flip_channel(0.25))
    expected = np.array([[0.5, 0.25], [0.25, 0.5]], dtype=complex)
    assert np.allclose(result, expected)


def test_depolarizing_channel():
    rho = np.array([[1, 0], [0, 0]], dtype=complex)
    result = apply_quantum_channel(rho, create_depolarizing_channel(0.4))
    assert np.allclose(result, np.diag([0.8, 0.2]))


def test_invalid_density_matrix_raises():
    with pytest.raises(ValueError):
        apply_quantum_channel(np.eye(2), create_identity_channel())


def test_identity_choi_matrix():
    choi = create_choi_matrix(create_identity_channel())
    vector = np.array([1, 0, 0, 1], dtype=complex)
    assert np.allclose(choi, np.outer(vector, vector.conj()))


def test_choi_matrix_validates():
    assert validate_choi_matrix(
        create_choi_matrix(create_depolarizing_channel(0.3))
    )


def test_invalid_choi_shape_raises():
    with pytest.raises(ValueError):
        validate_choi_matrix(np.eye(2))


def test_nonhermitian_choi_raises():
    invalid = np.eye(4, dtype=complex)
    invalid[0, 1] = 1j
    with pytest.raises(ValueError):
        validate_choi_matrix(invalid)


def test_nonpositive_choi_raises():
    invalid = np.diag([1, 1, 1, -1]).astype(complex)
    with pytest.raises(ValueError):
        validate_choi_matrix(invalid)


def test_identity_chi_matrix():
    chi = kraus_to_chi(create_identity_channel())
    expected = np.zeros((4, 4), dtype=complex)
    expected[0, 0] = 1
    assert np.allclose(chi, expected)


def test_pauli_x_chi_matrix():
    chi = kraus_to_chi([PAULI_X])
    expected = np.zeros((4, 4), dtype=complex)
    expected[1, 1] = 1
    assert np.allclose(chi, expected)


def test_chi_matrix_validates():
    chi = kraus_to_chi(create_depolarizing_channel(0.25))
    assert validate_chi_matrix(chi)


def test_chi_choi_round_trip():
    channel = create_depolarizing_channel(0.2)
    chi = kraus_to_chi(channel)
    assert np.allclose(
        chi_to_choi(chi),
        create_choi_matrix(channel),
    )


def test_choi_chi_round_trip():
    channel = create_bit_flip_channel(0.3)
    choi = create_choi_matrix(channel)
    assert np.allclose(choi_to_chi(choi), kraus_to_chi(channel))


def test_reconstruct_identity_kraus():
    chi = kraus_to_chi(create_identity_channel())
    kraus = reconstruct_kraus_operators(chi)
    assert validate_kraus_channel(kraus)


def test_reconstructed_kraus_preserve_channel():
    original = create_depolarizing_channel(0.2)
    reconstructed = reconstruct_kraus_operators(kraus_to_chi(original))

    rho = np.array([[0.6, 0.2], [0.2, 0.4]], dtype=complex)

    assert np.allclose(
        apply_quantum_channel(rho, original),
        apply_quantum_channel(rho, reconstructed),
        atol=1e-8,
    )


def test_reconstruct_process_from_choi():
    choi = create_choi_matrix(create_bit_flip_channel(0.2))
    kraus = reconstruct_process_from_choi(choi)
    assert validate_kraus_channel(kraus)


def test_identical_process_fidelity():
    channel = create_identity_channel()
    assert np.isclose(process_fidelity(channel, channel), 1.0)


def test_identity_and_pauli_x_process_fidelity():
    assert np.isclose(process_fidelity(create_identity_channel(), [PAULI_X]), 0.0)


def test_average_gate_fidelity():
    channel = create_identity_channel()
    assert np.isclose(average_gate_fidelity(channel, channel), 1.0)


def test_input_states():
    states = prepare_process_input_states()
    assert set(states) == {"zero", "one", "plus", "plus_i"}

    for rho in states.values():
        assert np.isclose(np.trace(rho), 1)
        assert np.allclose(rho, rho.conj().T)


@pytest.mark.parametrize(
    "channel",
    [
        create_identity_channel(),
        create_bit_flip_channel(0.2),
        create_phase_flip_channel(0.3),
        create_depolarizing_channel(0.25),
        [PAULI_X],
        [PAULI_Y],
        [PAULI_Z],
    ],
)
def test_output_state_choi_reconstruction(channel):
    outputs = simulate_process_outputs(channel)
    reconstructed = reconstruct_choi_from_output_states(outputs)
    expected = create_choi_matrix(channel)
    assert np.allclose(reconstructed, expected, atol=1e-8)


@pytest.mark.parametrize(
    "channel",
    [
        create_identity_channel(),
        create_bit_flip_channel(0.2),
        create_phase_flip_channel(0.3),
        create_depolarizing_channel(0.25),
        [PAULI_X],
        [PAULI_Y],
        [PAULI_Z],
    ],
)
def test_full_process_tomography(channel):
    result = process_tomography(channel)
    expected = create_choi_matrix(channel)

    assert np.allclose(result["choi_matrix"], expected, atol=1e-8)
    assert validate_kraus_channel(result["kraus_operators"])


def test_reconstruct_process_from_outputs():
    outputs = simulate_process_outputs(create_identity_channel())
    result = reconstruct_process_from_outputs(outputs)

    assert np.allclose(
        result["choi_matrix"],
        create_choi_matrix(create_identity_channel()),
    )


def test_missing_output_state_raises():
    with pytest.raises(ValueError):
        reconstruct_choi_from_output_states({})


@pytest.mark.parametrize("p", [-0.1, 1.1, float("nan")])
def test_invalid_depolarizing_probability(p):
    with pytest.raises(ValueError):
        create_depolarizing_channel(p)


def test_invalid_bit_flip_probability():
    with pytest.raises(ValueError):
        create_bit_flip_channel(1.5)


def test_invalid_phase_flip_probability():
    with pytest.raises(ValueError):
        create_phase_flip_channel(-0.1)


def test_unitary_channel():
    assert validate_kraus_channel(create_unitary_channel(PAULI_X))


def test_nonunitary_operator_raises():
    with pytest.raises(ValueError):
        create_unitary_channel(np.array([[1, 1], [0, 1]]))


def test_dominant_identity_process():
    result = identify_dominant_pauli_process(
        kraus_to_chi(create_identity_channel())
    )
    assert result["dominant_process"] == "I"
    assert np.isclose(result["weight"], 1.0)


def test_dominant_pauli_x_process():
    result = identify_dominant_pauli_process(kraus_to_chi([PAULI_X]))
    assert result["dominant_process"] == "X"
    assert np.isclose(result["weight"], 1.0)


def test_depolarizing_probability_zero():
    channel = create_depolarizing_channel(0.0)
    assert np.allclose(
        create_choi_matrix(channel),
        create_choi_matrix(create_identity_channel()),
    )


def test_depolarizing_probability_one():
    channel = create_depolarizing_channel(1.0)
    rho = np.array([[1, 0], [0, 0]], dtype=complex)
    result = apply_quantum_channel(rho, channel)
    assert np.allclose(result, IDENTITY / 2)
