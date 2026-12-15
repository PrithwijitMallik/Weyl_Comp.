import numpy as np


def bit_flip_noise(density_matrix, probability):
    """
    Apply a bit-flip noise channel to a single-qubit density matrix.

    Parameters
    ----------
    density_matrix : numpy.ndarray
        A 2x2 quantum density matrix.

    probability : float
        Probability of a bit-flip error, between 0 and 1.

    Returns
    -------
    numpy.ndarray
        The density matrix after bit-flip noise.
    """

    rho = np.asarray(density_matrix, dtype=complex)

    if rho.shape != (2, 2):
        raise ValueError("Density matrix must have shape (2, 2).")

    if not np.all(np.isfinite(rho)):
        raise ValueError("Density matrix must contain finite values.")

    if not np.allclose(rho, rho.conj().T):
        raise ValueError("Density matrix must be Hermitian.")

    if not np.isclose(np.trace(rho), 1.0):
        raise ValueError("Density matrix must have trace equal to 1.")

    eigenvalues = np.linalg.eigvalsh(rho)

    if np.any(eigenvalues < -1e-10):
        raise ValueError("Density matrix must be positive semidefinite.")

    if (
        not np.isscalar(probability)
        or isinstance(probability, (bool, np.bool_))
        or not np.isfinite(probability)
        or not 0 <= probability <= 1
    ):
        raise ValueError("Probability must be between 0 and 1.")

    pauli_x = np.array(
        [[0, 1],
         [1, 0]],
        dtype=complex
    )

    flipped_state = pauli_x @ rho @ pauli_x.conj().T

    result = (
        (1 - probability) * rho
        + probability * flipped_state
    )

    return result

def phase_flip_noise(density_matrix, probability):
    """
    Apply a phase-flip noise channel to a single-qubit density matrix.

    A phase flip applies the Pauli-Z operator with the given probability.
    """

    rho = np.asarray(density_matrix, dtype=complex)

    if rho.shape != (2, 2):
        raise ValueError("Density matrix must have shape (2, 2).")

    if not np.all(np.isfinite(rho)):
        raise ValueError("Density matrix must contain finite values.")

    if not np.allclose(rho, rho.conj().T):
        raise ValueError("Density matrix must be Hermitian.")

    if not np.isclose(np.trace(rho), 1.0):
        raise ValueError("Density matrix must have trace equal to 1.")

    eigenvalues = np.linalg.eigvalsh(rho)

    if np.any(eigenvalues < -1e-10):
        raise ValueError("Density matrix must be positive semidefinite.")

    if (
        not np.isscalar(probability)
        or isinstance(probability, (bool, np.bool_))
        or not np.isfinite(probability)
        or not 0 <= probability <= 1
    ):
        raise ValueError("Probability must be between 0 and 1.")

    pauli_z = np.array(
        [[1, 0],
         [0, -1]],
        dtype=complex
    )

    flipped_state = pauli_z @ rho @ pauli_z.conj().T

    result = (
        (1 - probability) * rho
        + probability * flipped_state
    )

    return result

def depolarizing_noise(density_matrix, probability):
    """
    Apply a single-qubit depolarizing noise channel.

    With probability (1 - p), the state remains unchanged.
    With probability p, one of the Pauli X, Y, or Z errors
    occurs with equal probability.
    """

    rho = np.asarray(density_matrix, dtype=complex)

    if rho.shape != (2, 2):
        raise ValueError("Density matrix must have shape (2, 2).")

    if not np.all(np.isfinite(rho)):
        raise ValueError("Density matrix must contain finite values.")

    if not np.allclose(rho, rho.conj().T):
        raise ValueError("Density matrix must be Hermitian.")

    if not np.isclose(np.trace(rho), 1.0):
        raise ValueError("Density matrix must have trace equal to 1.")

    eigenvalues = np.linalg.eigvalsh(rho)

    if np.any(eigenvalues < -1e-10):
        raise ValueError("Density matrix must be positive semidefinite.")

    if (
        not np.isscalar(probability)
        or isinstance(probability, (bool, np.bool_))
        or not np.isfinite(probability)
        or not 0 <= probability <= 1
    ):
        raise ValueError("Probability must be between 0 and 1.")

    pauli_x = np.array([[0, 1], [1, 0]], dtype=complex)
    pauli_y = np.array([[0, -1j], [1j, 0]], dtype=complex)
    pauli_z = np.array([[1, 0], [0, -1]], dtype=complex)

    x_error = pauli_x @ rho @ pauli_x.conj().T
    y_error = pauli_y @ rho @ pauli_y.conj().T
    z_error = pauli_z @ rho @ pauli_z.conj().T

    result = (
        (1 - probability) * rho
        + (probability / 3) * (
            x_error + y_error + z_error
        )
    )

    return result

def apply_kraus_channel(density_matrix, kraus_operators):
    """
    Apply a general quantum channel using Kraus operators.

    The operators must satisfy:
        sum(K† K) = I

    Parameters
    ----------
    density_matrix : numpy.ndarray
        A valid single-qubit 2x2 density matrix.

    kraus_operators : list or tuple
        A collection of 2x2 Kraus operators.

    Returns
    -------
    numpy.ndarray
        The density matrix after the quantum channel.
    """

    rho = np.asarray(density_matrix, dtype=complex)

    if rho.shape != (2, 2):
        raise ValueError("Density matrix must have shape (2, 2).")

    if not np.all(np.isfinite(rho)):
        raise ValueError("Density matrix must contain finite values.")

    if not np.allclose(rho, rho.conj().T):
        raise ValueError("Density matrix must be Hermitian.")

    if not np.isclose(np.trace(rho), 1.0):
        raise ValueError("Density matrix must have trace equal to 1.")

    eigenvalues = np.linalg.eigvalsh(rho)

    if np.any(eigenvalues < -1e-10):
        raise ValueError("Density matrix must be positive semidefinite.")

    if not isinstance(kraus_operators, (list, tuple)) or not kraus_operators:
        raise ValueError("Kraus operators must be a non-empty list or tuple.")

    operators = []

    for operator in kraus_operators:
        operator = np.asarray(operator, dtype=complex)

        if operator.shape != (2, 2):
            raise ValueError("Each Kraus operator must have shape (2, 2).")

        if not np.all(np.isfinite(operator)):
            raise ValueError("Kraus operators must contain finite values.")

        operators.append(operator)

    completeness = np.zeros((2, 2), dtype=complex)

    for operator in operators:
        completeness += operator.conj().T @ operator

    if not np.allclose(completeness, np.eye(2)):
        raise ValueError(
            "Kraus operators must satisfy the completeness condition."
        )

    result = np.zeros((2, 2), dtype=complex)

    for operator in operators:
        result += operator @ rho @ operator.conj().T

    return result
