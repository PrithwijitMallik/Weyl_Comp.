import numpy as np
import pytest

from weyl.quantum.computing.shor_error_correction import (
    encode_shor_code,
    apply_shor_error,
    detect_shor_error,
    correct_shor_error,
)


@pytest.fixture
def logical_state():
    return np.array(
        [1 / np.sqrt(3), 1j * np.sqrt(2 / 3)],
        dtype=complex
    )


@pytest.fixture
def encoded_state(logical_state):
    return encode_shor_code(logical_state)


def test_encoding_dimension(encoded_state):
    assert encoded_state.shape == (512,)


def test_encoding_normalization(encoded_state):
    assert np.isclose(np.linalg.norm(encoded_state), 1.0)


def test_logical_zero_has_eight_nonzero_amplitudes():
    state = encode_shor_code([1, 0])
    assert np.count_nonzero(np.abs(state) > 1e-10) == 8


def test_logical_one_has_eight_nonzero_amplitudes():
    state = encode_shor_code([0, 1])
    assert np.count_nonzero(np.abs(state) > 1e-10) == 8


@pytest.mark.parametrize("invalid_state", [
    [1, 0, 0],
    [1, 1],
    [np.nan, 0],
    [0, 0],
])
def test_invalid_logical_states(invalid_state):
    with pytest.raises(ValueError):
        encode_shor_code(invalid_state)


@pytest.mark.parametrize("error_type", ["X", "Y", "Z"])
@pytest.mark.parametrize("qubit", range(9))
def test_error_preserves_normalization(encoded_state, qubit, error_type):
    corrupted = apply_shor_error(encoded_state, qubit, error_type)
    assert np.isclose(np.linalg.norm(corrupted), 1.0)


@pytest.mark.parametrize("error_type", ["X", "Y", "Z"])
@pytest.mark.parametrize("qubit", range(9))
def test_error_detection(encoded_state, qubit, error_type):
    corrupted = apply_shor_error(encoded_state, qubit, error_type)
    detection = detect_shor_error(corrupted)

    assert detection["error_detected"] is True
    assert detection["error_type"] == error_type

    if error_type in ("X", "Y"):
        assert detection["error_qubit"] == qubit

    if error_type in ("Z", "Y"):
        assert detection["phase_block"] == qubit // 3


@pytest.mark.parametrize("error_type", ["X", "Y", "Z"])
@pytest.mark.parametrize("qubit", range(9))
def test_single_qubit_error_correction(
    encoded_state,
    qubit,
    error_type
):
    corrupted = apply_shor_error(encoded_state, qubit, error_type)
    result = correct_shor_error(corrupted)

    corrected = result["corrected_state"]

    fidelity = abs(np.vdot(encoded_state, corrected)) ** 2

    assert np.isclose(fidelity, 1.0, atol=1e-10)


def test_no_error_requires_no_correction(encoded_state):
    result = correct_shor_error(encoded_state)

    assert result["error_detected"] is False
    assert result["error_type"] == "I"
    assert np.allclose(
        result["corrected_state"],
        encoded_state
    )


@pytest.mark.parametrize("invalid_qubit", [-1, 9, 1.5, True])
def test_invalid_qubit_index(encoded_state, invalid_qubit):
    with pytest.raises(ValueError):
        apply_shor_error(encoded_state, invalid_qubit, "X")


@pytest.mark.parametrize("invalid_error", ["A", "H", "x", ""])
def test_invalid_error_type(encoded_state, invalid_error):
    with pytest.raises(ValueError):
        apply_shor_error(encoded_state, 0, invalid_error)


def test_invalid_encoded_state_shape():
    with pytest.raises(ValueError):
        detect_shor_error(np.zeros(8))


def test_unnormalized_encoded_state():
    with pytest.raises(ValueError):
        detect_shor_error(np.ones(512))