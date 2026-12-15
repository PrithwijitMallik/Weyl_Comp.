import numpy as np


def encode_shor_code(logical_state):
    """
    Encode one logical qubit into the nine-qubit Shor code.

    |0_L> = (|000> + |111>)^⊗3 / (2√2)
    |1_L> = (|000> - |111>)^⊗3 / (2√2)
    """

    logical_state = np.asarray(logical_state, dtype=complex)

    if logical_state.shape != (2,):
        raise ValueError("Logical state must have exactly two amplitudes.")

    if not np.all(np.isfinite(logical_state)):
        raise ValueError("Logical state must contain finite amplitudes.")

    norm = np.linalg.norm(logical_state)

    if not np.isclose(norm, 1.0):
        raise ValueError("Logical state must be normalized.")

    alpha, beta = logical_state

    # Construct the three-qubit GHZ states.
    plus_state = np.zeros(8, dtype=complex)
    minus_state = np.zeros(8, dtype=complex)

    plus_state[0] = 1 / np.sqrt(2)
    plus_state[7] = 1 / np.sqrt(2)

    minus_state[0] = 1 / np.sqrt(2)
    minus_state[7] = -1 / np.sqrt(2)

    # Form three-block logical codewords.
    logical_zero = np.kron(
        np.kron(plus_state, plus_state),
        plus_state
    )

    logical_one = np.kron(
        np.kron(minus_state, minus_state),
        minus_state
    )

    encoded_state = alpha * logical_zero + beta * logical_one

    return encoded_state
def apply_shor_error(encoded_state, qubit, error_type):
    """
    Apply a Pauli X, Y, or Z error to one physical qubit.

    Qubits are numbered 0 to 8.
    Qubit 0 is the most significant qubit.
    """

    encoded_state = np.asarray(encoded_state, dtype=complex)

    if encoded_state.shape != (512,):
        raise ValueError("Encoded state must contain 512 amplitudes.")

    if not np.all(np.isfinite(encoded_state)):
        raise ValueError("Encoded state must contain finite amplitudes.")

    if not np.isclose(np.linalg.norm(encoded_state), 1.0):
        raise ValueError("Encoded state must be normalized.")

    if not isinstance(qubit, (int, np.integer)) or isinstance(qubit, (bool, np.bool_)):
        raise ValueError("Qubit index must be an integer.")

    if qubit < 0 or qubit > 8:
        raise ValueError("Qubit index must be between 0 and 8.")

    if error_type not in ("X", "Y", "Z"):
        raise ValueError("Error type must be X, Y, or Z.")

    result = encoded_state.copy()

    bit_position = 8 - qubit
    mask = 1 << bit_position

    if error_type == "X":
        for index in range(512):
            flipped_index = index ^ mask
            result[flipped_index] = encoded_state[index]

    elif error_type == "Z":
        for index in range(512):
            if index & mask:
                result[index] *= -1

    elif error_type == "Y":
        for index in range(512):
            flipped_index = index ^ mask

            if index & mask:
                result[flipped_index] = -1j * encoded_state[index]
            else:
                result[flipped_index] = 1j * encoded_state[index]

    return result
def detect_shor_error(encoded_state):
    """
    Detect a single-qubit Pauli error using the eight
    Shor-code stabilizer generators.

    Returns the stabilizer syndrome and inferred error.
    """

    encoded_state = np.asarray(encoded_state, dtype=complex)

    if encoded_state.shape != (512,):
        raise ValueError("Encoded state must contain 512 amplitudes.")

    if not np.all(np.isfinite(encoded_state)):
        raise ValueError("State must contain finite amplitudes.")

    if not np.isclose(np.linalg.norm(encoded_state), 1.0):
        raise ValueError("State must be normalized.")

    def stabilizer_expectation(x_qubits=(), z_qubits=()):
        expectation = 0j

        for index in range(512):
            transformed_index = index
            phase = 1

            for qubit in x_qubits:
                transformed_index ^= 1 << (8 - qubit)

            for qubit in z_qubits:
                if index & (1 << (8 - qubit)):
                    phase *= -1

            expectation += (
                np.conjugate(encoded_state[transformed_index])
                * phase
                * encoded_state[index]
            )

        return float(np.real(expectation))

    stabilizers = [
        stabilizer_expectation(z_qubits=(0, 1)),
        stabilizer_expectation(z_qubits=(1, 2)),
        stabilizer_expectation(z_qubits=(3, 4)),
        stabilizer_expectation(z_qubits=(4, 5)),
        stabilizer_expectation(z_qubits=(6, 7)),
        stabilizer_expectation(z_qubits=(7, 8)),
        stabilizer_expectation(x_qubits=(0, 1, 2, 3, 4, 5)),
        stabilizer_expectation(x_qubits=(3, 4, 5, 6, 7, 8)),
    ]

    syndrome = []

    for value in stabilizers:
        if np.isclose(value, 1.0, atol=1e-8):
            syndrome.append(1)
        elif np.isclose(value, -1.0, atol=1e-8):
            syndrome.append(-1)
        else:
            raise ValueError(
                "The state does not have a definite Shor-code syndrome."
            )

    bit_syndrome = tuple(syndrome[:6])
    phase_syndrome = tuple(syndrome[6:])

    error_qubit = None
    error_type = None
    phase_block = None

    bit_patterns = {
        (-1, 1): 0,
        (-1, -1): 1,
        (1, -1): 2,
    }

    for block in range(3):
        pattern = bit_syndrome[2 * block:2 * block + 2]

        if pattern != (1, 1):
            if pattern not in bit_patterns:
                raise ValueError("Invalid bit-flip syndrome.")

            error_qubit = 3 * block + bit_patterns[pattern]
            error_type = "X"

    phase_patterns = {
        (-1, 1): 0,
        (-1, -1): 1,
        (1, -1): 2,
    }

    if phase_syndrome != (1, 1):
        if phase_syndrome not in phase_patterns:
            raise ValueError("Invalid phase-flip syndrome.")

        phase_block = phase_patterns[phase_syndrome]

        if error_type is None:
            error_type = "Z"

    if error_type is None:
        error_type = "I"

    if error_type == "X" and phase_block is not None:
        error_type = "Y"

    return {
        "syndrome": tuple(syndrome),
        "error_type": error_type,
        "error_qubit": error_qubit,
        "phase_block": phase_block,
        "error_detected": error_type != "I",
    }
def correct_shor_error(encoded_state):
    """
    Correct a single-qubit Pauli error using the Shor code.

    Returns the corrected state and error information.
    """

    encoded_state = np.asarray(encoded_state, dtype=complex)

    # Detect the error first.
    detection = detect_shor_error(encoded_state)

    corrected_state = encoded_state.copy()

    error_type = detection["error_type"]
    error_qubit = detection["error_qubit"]
    phase_block = detection["phase_block"]

    # Correct the bit-flip component.
    if error_type in ("X", "Y"):
        corrected_state = apply_shor_error(
            corrected_state,
            error_qubit,
            "X"
        )

    # Correct the phase-flip component.
    if error_type in ("Z", "Y"):
        representative_qubit = 3 * phase_block

        corrected_state = apply_shor_error(
            corrected_state,
            representative_qubit,
            "Z"
        )

    return {
        "corrected_state": corrected_state,
        "syndrome": detection["syndrome"],
        "error_type": error_type,
        "error_qubit": error_qubit,
        "phase_block": phase_block,
        "error_detected": detection["error_detected"],
    }