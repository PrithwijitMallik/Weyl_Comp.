import numpy as np
import pytest

from weyl.quantum.computing.phase_flip_error_correction import (
    encode_phase_flip,
    apply_phase_flip_error,
    detect_phase_flip_error,
    correct_phase_flip_error,
)


@pytest.fixture
def logical_state():
    return np.array(
        [1 / np.sqrt(2), 1j / np.sqrt(2)],
        dtype=complex,
    )


@pytest.fixture
def encoded_state(logical_state):
    return encode_phase_flip(logical_state)


def test_encoding_preserves_normalization(encoded_state):
    assert np.isclose(np.linalg.norm(encoded_state), 1.0)


def test_encoding_produces_eight_amplitudes(encoded_state):
    assert encoded_state.shape == (8,)


@pytest.mark.parametrize(
    "qubit, expected_syndrome",
    [
        (0, (-1, 1)),
        (1, (-1, -1)),
        (2, (1, -1)),
    ],
)
def test_phase_flip_detection(encoded_state, qubit, expected_syndrome):
    damaged = apply_phase_flip_error(encoded_state, qubit)
    result = detect_phase_flip_error(damaged)

    assert result["syndrome"] == expected_syndrome
    assert result["error_qubit"] == qubit
    assert result["error_detected"] is True


def test_no_error_detection(encoded_state):
    result = detect_phase_flip_error(encoded_state)

    assert result["syndrome"] == (1, 1)
    assert result["error_qubit"] is None
    assert result["error_detected"] is False


@pytest.mark.parametrize("qubit", [0, 1, 2])
def test_phase_flip_correction(encoded_state, qubit):
    damaged = apply_phase_flip_error(encoded_state, qubit)
    result = correct_phase_flip_error(damaged)

    assert np.allclose(result["corrected_state"], encoded_state)
    assert result["error_qubit"] == qubit
    assert result["error_detected"] is True


def test_correction_without_error(encoded_state):
    result = correct_phase_flip_error(encoded_state)

    assert np.allclose(result["corrected_state"], encoded_state)
    assert result["error_qubit"] is None
    assert result["error_detected"] is False


@pytest.mark.parametrize(
    "invalid_state",
    [
        np.zeros(8, dtype=complex),
        np.ones(8, dtype=complex),
        np.ones(4, dtype=complex),
        np.array([1, 2, 3, 4, 5, 6, 7, np.inf]),
    ],
)
def test_detection_rejects_invalid_states(invalid_state):
    with pytest.raises(ValueError):
        detect_phase_flip_error(invalid_state)


@pytest.mark.parametrize("qubit", [-1, 3, 1.5, True])
def test_invalid_qubit_index(encoded_state, qubit):
    with pytest.raises(ValueError):
        apply_phase_flip_error(encoded_state, qubit)


def test_encoding_rejects_invalid_logical_state():
    with pytest.raises(ValueError):
        encode_phase_flip(np.array([1, 1], dtype=complex))