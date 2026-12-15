import numpy as np


def encode_phase_flip(logical_state):
    """
    Encode one logical qubit using the three-qubit phase-flip code.

    Logical basis states:
        |0_L> = |+++>
        |1_L> = |--->

    Parameters
    ----------
    logical_state : array-like
        Normalized two-component complex state vector.

    Returns
    -------
    numpy.ndarray
        Encoded eight-dimensional state vector.
    """

    logical_state = np.asarray(logical_state, dtype=complex)

    if logical_state.shape != (2,):
        raise ValueError("Logical state must have exactly two amplitudes.")

    if not np.all(np.isfinite(logical_state)):
        raise ValueError("Logical state must contain finite values.")

    norm = np.linalg.norm(logical_state)

    if not np.isclose(norm, 1.0):
        raise ValueError("Logical state must be normalized.")

    alpha, beta = logical_state

    plus = np.array([1, 1], dtype=complex) / np.sqrt(2)
    minus = np.array([1, -1], dtype=complex) / np.sqrt(2)

    zero_logical = np.kron(np.kron(plus, plus), plus)
    one_logical = np.kron(np.kron(minus, minus), minus)

    encoded_state = (
        alpha * zero_logical
        + beta * one_logical
    )

    return encoded_state
def apply_phase_flip_error(encoded_state, qubit):
    """
    Apply a Pauli-Z phase-flip error to one physical qubit.

    Qubit ordering:
        0 = most significant bit
        2 = least significant bit
    """

    encoded_state = np.asarray(encoded_state, dtype=complex)

    if encoded_state.shape != (8,):
        raise ValueError("Encoded state must have exactly eight amplitudes.")

    if not np.all(np.isfinite(encoded_state)):
        raise ValueError("Encoded state must contain finite values.")

    if not np.isclose(np.linalg.norm(encoded_state), 1.0):
        raise ValueError("Encoded state must be normalized.")

    if isinstance(qubit, bool) or not isinstance(qubit, (int, np.integer)):
        raise ValueError("Qubit must be an integer: 0, 1, or 2.")

    if qubit not in (0, 1, 2):
        raise ValueError("Qubit must be 0, 1, or 2.")

    result = encoded_state.copy()

    for index in range(8):
        bit = (index >> (2 - qubit)) & 1

        if bit == 1:
            result[index] *= -1

    return result
def detect_phase_flip_error(encoded_state):
    """
    Detect a phase-flip error using stabilizers X0X1 and X1X2.

    This calculates stabilizer expectation values and identifies
    states with a definite syndrome. It does not simulate
    projective measurement or state collapse.
    """

    encoded_state = np.asarray(encoded_state, dtype=complex)

    if encoded_state.shape != (8,):
        raise ValueError("Encoded state must have exactly eight amplitudes.")

    if not np.all(np.isfinite(encoded_state)):
        raise ValueError("Encoded state must contain finite values.")

    if not np.isclose(np.linalg.norm(encoded_state), 1.0):
        raise ValueError("Encoded state must be normalized.")

    def stabilizer_expectation(first_qubit, second_qubit):
        expectation = 0.0 + 0.0j

        for index in range(8):
            first_bit = (index >> (2 - first_qubit)) & 1
            second_bit = (index >> (2 - second_qubit)) & 1

            flipped_index = index
            flipped_index ^= 1 << (2 - first_qubit)
            flipped_index ^= 1 << (2 - second_qubit)

            expectation += (
                np.conjugate(encoded_state[flipped_index])
                * encoded_state[index]
            )

        return float(np.real_if_close(expectation))

    expectation_1 = stabilizer_expectation(0, 1)
    expectation_2 = stabilizer_expectation(1, 2)

    def get_eigenvalue(expectation):
        if np.isclose(expectation, 1.0):
            return 1
        if np.isclose(expectation, -1.0):
            return -1
        return None

    syndrome_1 = get_eigenvalue(expectation_1)
    syndrome_2 = get_eigenvalue(expectation_2)

    if syndrome_1 is None or syndrome_2 is None:
        raise ValueError("State does not have a definite error syndrome.")

    syndrome = (syndrome_1, syndrome_2)

    error_map = {
        (1, 1): None,
        (-1, 1): 0,
        (-1, -1): 1,
        (1, -1): 2,
    }

    error_qubit = error_map[syndrome]

    return {
        "syndrome": syndrome,
        "error_qubit": error_qubit,
        "error_detected": error_qubit is not None,
    }
def correct_phase_flip_error(encoded_state):
    """
    Detect and correct one phase-flip error.

    Returns the corrected state and syndrome information.
    """

    detection = detect_phase_flip_error(encoded_state)

    corrected_state = np.asarray(
        encoded_state, dtype=complex
    ).copy()

    error_qubit = detection["error_qubit"]

    if error_qubit is not None:
        corrected_state = apply_phase_flip_error(
            corrected_state,
            error_qubit
        )

    return {
        "corrected_state": corrected_state,
        "syndrome": detection["syndrome"],
        "error_qubit": error_qubit,
        "error_detected": detection["error_detected"],
    }
