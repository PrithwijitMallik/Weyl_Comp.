
import numpy as np
import pytest

from weyl.quantum.computing.quantum_error_correction import (
    encode_bit_flip,
    apply_bit_flip_error,
    detect_bit_flip_error,
    correct_bit_flip_error,
)


@pytest.fixture
def logical_state():
    return np.array([1, 1j], dtype=complex) / np.sqrt(2)


@pytest.fixture
def encoded_state(logical_state):
    return encode_bit_flip(logical_state)


def test_encoding_preserves_normalization(encoded_state):
    assert np.isclose(np.linalg.norm(encoded_state), 1.0)


def test_encoding_basis_states():
    zero = encode_bit_flip([1, 0])
    one = encode_bit_flip([0, 1])

    expected_zero = np.zeros(8, dtype=complex)
    expected_one = np.zeros(8, dtype=complex)

    expected_zero[0] = 1
    expected_one[7] = 1

    assert np.allclose(zero, expected_zero)
    assert np.allclose(one, expected_one)


@pytest.mark.parametrize(
    ("qubit", "expected_indices"),
    [
        (0, [4, 3]),
        (1, [2, 5]),
        (2, [1, 6]),
    ],
)
def test_bit_flip_error(encoded_state, qubit, expected_indices):
    corrupted = apply_bit_flip_error(encoded_state, qubit)

    actual_indices = np.flatnonzero(
        np.abs(corrupted) > 1e-10
    )

    assert set(actual_indices) == set(expected_indices)
    assert np.isclose(np.linalg.norm(corrupted), 1.0)


@pytest.mark.parametrize(
    ("qubit", "expected_syndrome"),
    [
        (0, (-1, 1)),
        (1, (-1, -1)),
        (2, (1, -1)),
    ],
)
def test_error_detection(encoded_state, qubit, expected_syndrome):
    corrupted = apply_bit_flip_error(encoded_state, qubit)

    result = detect_bit_flip_error(corrupted)

    assert result["syndrome"] == expected_syndrome
    assert result["error_qubit"] == qubit
    assert result["error_detected"] is True


def test_no_error_detection(encoded_state):
    result = detect_bit_flip_error(encoded_state)

    assert result["syndrome"] == (1, 1)
    assert result["error_qubit"] is None
    assert result["error_detected"] is False


@pytest.mark.parametrize("qubit", [0, 1, 2])
def test_error_correction(encoded_state, qubit):
    corrupted = apply_bit_flip_error(encoded_state, qubit)

    result = correct_bit_flip_error(corrupted)

    assert np.allclose(
        result["corrected_state"],
        encoded_state,
    )


def test_correction_without_error(encoded_state):
    result = correct_bit_flip_error(encoded_state)

    assert np.allclose(result["corrected_state"], encoded_state)
    assert result["error_detected"] is False


@pytest.mark.parametrize(
    "invalid_state",
    [
        [1, 0],
        np.zeros(8),
        np.full(8, np.nan),
    ],
)
def test_invalid_encoded_state(invalid_state):
    with pytest.raises(ValueError):
        detect_bit_flip_error(invalid_state)


@pytest.mark.parametrize("qubit", [-1, 3, 1.5, True])
def test_invalid_qubit(qubit, encoded_state):
    with pytest.raises(ValueError):
        apply_bit_flip_error(encoded_state, qubit)


def test_invalid_logical_state():
    with pytest.raises(ValueError):
        encode_bit_flip([1, 1])
