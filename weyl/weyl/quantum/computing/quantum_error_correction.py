
import numpy as np


def encode_bit_flip(logical_state):
    """
    Encode one logical qubit into three physical qubits
    using the three-qubit bit-flip repetition code.

    |0> -> |000>
    |1> -> |111>

    Parameters
    ----------
    logical_state : array-like
        Normalized two-component complex quantum state.

    Returns
    -------
    numpy.ndarray
        Encoded eight-component quantum state.
    """

    state = np.asarray(logical_state, dtype=complex)

    if state.shape != (2,):
        raise ValueError("logical_state must have two components")

    if not np.all(np.isfinite(state)):
        raise ValueError("logical_state must contain finite values")

    norm = np.linalg.norm(state)

    if not np.isclose(norm, 1.0):
        raise ValueError("logical_state must be normalized")

    encoded_state = np.zeros(8, dtype=complex)

    encoded_state[0] = state[0]  # |000>
    encoded_state[7] = state[1]  # |111>

    return encoded_state

def apply_bit_flip_error(encoded_state, qubit):
    """
    Apply a Pauli-X bit-flip error to one physical qubit.

    Qubit ordering:
        0 = leftmost qubit
        1 = middle qubit
        2 = rightmost qubit
    """

    state = np.asarray(encoded_state, dtype=complex)

    if state.shape != (8,):
        raise ValueError("encoded_state must have eight components")

    if not np.all(np.isfinite(state)):
        raise ValueError("encoded_state must contain finite values")

    if not np.isclose(np.linalg.norm(state), 1.0):
        raise ValueError("encoded_state must be normalized")

    if (
        isinstance(qubit, bool)
        or not isinstance(qubit, (int, np.integer))
        or qubit not in (0, 1, 2)
    ):
        raise ValueError("qubit must be 0, 1, or 2")

    result = np.zeros(8, dtype=complex)

    for index, amplitude in enumerate(state):
        flipped_index = index ^ (1 << (2 - qubit))
        result[flipped_index] = amplitude

    return result

def detect_bit_flip_error(encoded_state):
    """
    Detect a single bit-flip error using two stabilizer
    measurements: Z0 Z1 and Z1 Z2.

    Returns
    -------
    dict
        Syndrome outcomes and detected error location.
    """

    state = np.asarray(encoded_state, dtype=complex)

    if state.shape != (8,):
        raise ValueError("encoded_state must have eight components")

    if not np.all(np.isfinite(state)):
        raise ValueError("encoded_state must contain finite values")

    if not np.isclose(np.linalg.norm(state), 1.0):
        raise ValueError("encoded_state must be normalized")

    basis_indices = np.arange(8)

    bit0 = (basis_indices >> 2) & 1
    bit1 = (basis_indices >> 1) & 1
    bit2 = basis_indices & 1

    probabilities = np.abs(state) ** 2

    syndrome_1 = (-1) ** (bit0 + bit1)
    syndrome_2 = (-1) ** (bit1 + bit2)

    measured_1 = np.sum(probabilities * syndrome_1)
    measured_2 = np.sum(probabilities * syndrome_2)

    if not (
        np.isclose(abs(measured_1), 1.0)
        and np.isclose(abs(measured_2), 1.0)
    ):
        raise ValueError(
            "State does not have a definite error syndrome"
        )

    syndrome = (
        int(np.sign(measured_1)),
        int(np.sign(measured_2))
    )

    error_map = {
        (1, 1): None,
        (-1, 1): 0,
        (-1, -1): 1,
        (1, -1): 2,
    }

    return {
        "syndrome": syndrome,
        "error_qubit": error_map[syndrome],
        "error_detected": syndrome != (1, 1),
    }

def correct_bit_flip_error(encoded_state):
    """
    Detect and correct a single bit-flip error.

    Returns
    -------
    dict
        Corrected state, detected error, and syndrome.
    """

    detection = detect_bit_flip_error(encoded_state)

    error_qubit = detection["error_qubit"]

    if error_qubit is None:
        corrected_state = np.asarray(
            encoded_state,
            dtype=complex
        ).copy()
    else:
        corrected_state = apply_bit_flip_error(
            encoded_state,
            error_qubit
        )

    return {
        "corrected_state": corrected_state,
        "syndrome": detection["syndrome"],
        "error_qubit": error_qubit,
        "error_detected": detection["error_detected"],
    }


