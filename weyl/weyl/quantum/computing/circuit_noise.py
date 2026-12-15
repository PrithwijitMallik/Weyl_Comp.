
import numpy as np

from .simulator import (
    apply_single_qubit_gate,
    apply_two_qubit_gate,
)
from .gates import IDENTITY, PAULI_X, PAULI_Y, PAULI_Z


NOISE_CHANNELS = (
    "bit_flip",
    "phase_flip",
    "depolarizing",
)


def validate_density_matrix(density_matrix, number_of_qubits):
    """Validate a multi-qubit density matrix."""

    if (
        not isinstance(number_of_qubits, int)
        or isinstance(number_of_qubits, bool)
        or number_of_qubits < 1
    ):
        raise ValueError("Number of qubits must be a positive integer.")

    rho = np.asarray(density_matrix, dtype=complex)
    dimension = 2 ** number_of_qubits

    if rho.shape != (dimension, dimension):
        raise ValueError("Density matrix has an incorrect shape.")

    if not np.all(np.isfinite(rho)):
        raise ValueError("Density matrix must contain finite values.")

    if not np.allclose(rho, rho.conj().T):
        raise ValueError("Density matrix must be Hermitian.")

    if not np.isclose(np.trace(rho), 1.0):
        raise ValueError("Density matrix must have trace equal to 1.")

    eigenvalues = np.linalg.eigvalsh(rho)

    if np.any(eigenvalues < -1e-10):
        raise ValueError(
            "Density matrix must be positive semidefinite."
        )

    return rho.copy()


def state_to_density_matrix(state):
    """Convert a normalized state vector into a pure density matrix."""

    state = np.asarray(state, dtype=complex)

    if state.ndim != 1 or state.size < 2:
        raise ValueError("State must be a one-dimensional vector.")

    if state.size & (state.size - 1):
        raise ValueError("State dimension must be a power of two.")

    if not np.all(np.isfinite(state)):
        raise ValueError("State must contain finite values.")

    norm = np.linalg.norm(state)

    if not np.isclose(norm, 1.0):
        raise ValueError("State must be normalized.")

    return np.outer(state, state.conj())


def create_noise_model(
    bit_flip=0.0,
    phase_flip=0.0,
    depolarizing=0.0,
):
    """
    Create a circuit noise model.

    Each probability is applied independently after every gate,
    to each qubit targeted by that gate.

    Depolarizing convention:
        E(rho) = (1-p)rho + p/3 * (XrhoX + YrhoY + ZrhoZ)
    """

    probabilities = {
        "bit_flip": bit_flip,
        "phase_flip": phase_flip,
        "depolarizing": depolarizing,
    }

    for name, probability in probabilities.items():
        if (
            not np.isscalar(probability)
            or isinstance(probability, (bool, np.bool_))
            or not np.isfinite(probability)
            or not 0 <= probability <= 1
        ):
            raise ValueError(
                f"{name} probability must be between 0 and 1."
            )

    return {
        name: float(probability)
        for name, probability in probabilities.items()
        if probability > 0
    }


def _validate_noise_model(noise_model):
    """Validate and normalize a user-provided noise model."""

    if noise_model is None:
        return {}

    if not isinstance(noise_model, dict):
        raise TypeError("Noise model must be a dictionary or None.")

    normalized = {}

    for name, probability in noise_model.items():
        if name not in NOISE_CHANNELS:
            raise ValueError(f"Unsupported noise channel: {name}")

        if (
            not np.isscalar(probability)
            or isinstance(probability, (bool, np.bool_))
            or not np.isfinite(probability)
            or not 0 <= probability <= 1
        ):
            raise ValueError(
                f"{name} probability must be between 0 and 1."
            )

        if probability > 0:
            normalized[name] = float(probability)

    return normalized


def _kraus_operators(channel, probability):
    """Construct Kraus operators for a single-qubit noise channel."""

    identity = np.asarray(IDENTITY, dtype=complex)
    x = np.asarray(PAULI_X, dtype=complex)
    y = np.asarray(PAULI_Y, dtype=complex)
    z = np.asarray(PAULI_Z, dtype=complex)

    if channel == "bit_flip":
        return [
            np.sqrt(1 - probability) * identity,
            np.sqrt(probability) * x,
        ]

    if channel == "phase_flip":
        return [
            np.sqrt(1 - probability) * identity,
            np.sqrt(probability) * z,
        ]

    if channel == "depolarizing":
        return [
            np.sqrt(1 - probability) * identity,
            np.sqrt(probability / 3) * x,
            np.sqrt(probability / 3) * y,
            np.sqrt(probability / 3) * z,
        ]

    raise ValueError(f"Unsupported noise channel: {channel}")



def _embed_single_qubit_operator(operator, target_qubit, number_of_qubits):
    """
    Embed a single-qubit operator into the full Hilbert space.

    Unlike the statevector gate simulator, this function also supports
    non-unitary Kraus operators.
    """

    operator = np.asarray(operator, dtype=complex)

    if operator.shape != (2, 2):
        raise ValueError("Operator must have shape (2, 2).")

    factors = []

    for qubit in range(number_of_qubits):
        if qubit == target_qubit:
            factors.append(operator)
        else:
            factors.append(np.eye(2, dtype=complex))

    full_operator = factors[0]

    for factor in factors[1:]:
        full_operator = np.kron(full_operator, factor)

    return full_operator



def apply_local_kraus_channel(
    density_matrix,
    kraus_operators,
    target_qubit,
    number_of_qubits,
):
    """
    Apply a single-qubit Kraus channel to one qubit of a
    multi-qubit density matrix.
    """

    rho = validate_density_matrix(
        density_matrix,
        number_of_qubits,
    )

    if (
        not isinstance(target_qubit, int)
        or isinstance(target_qubit, bool)
        or not 0 <= target_qubit < number_of_qubits
    ):
        raise ValueError("Invalid target qubit.")

    if not isinstance(kraus_operators, (list, tuple)) or not kraus_operators:
        raise ValueError(
            "Kraus operators must be a non-empty list or tuple."
        )

    operators = []

    for operator in kraus_operators:
        operator = np.asarray(operator, dtype=complex)

        if operator.shape != (2, 2):
            raise ValueError(
                "Each local Kraus operator must be a 2x2 matrix."
            )

        if not np.all(np.isfinite(operator)):
            raise ValueError(
                "Kraus operators must contain finite values."
            )

        operators.append(operator)

    completeness = sum(
        (
            operator.conj().T @ operator
            for operator in operators
        ),
        np.zeros((2, 2), dtype=complex),
    )

    if not np.allclose(completeness, np.eye(2)):
        raise ValueError(
            "Kraus operators must satisfy the completeness condition."
        )

    dimension = 2 ** number_of_qubits
    result = np.zeros_like(rho)

    for operator in operators:
        full_operator = _embed_single_qubit_operator(
            operator,
            target_qubit,
            number_of_qubits,
        )

        result += (
            full_operator
            @ rho
            @ full_operator.conj().T
        )

    return result


def _apply_noise_model(rho, targets, number_of_qubits, noise_model):
    """Apply all configured noise channels to the targeted qubits."""

    result = rho

    for target in targets:
        for channel, probability in noise_model.items():
            kraus = _kraus_operators(channel, probability)

            result = apply_local_kraus_channel(
                result,
                kraus,
                target,
                number_of_qubits,
            )

    return result


def _apply_gate_to_density_matrix(rho, operation, number_of_qubits):
    """Apply a circuit gate to a density matrix."""

    kind, gate, targets = operation

    dimension = 2 ** number_of_qubits
    unitary = np.zeros(
        (dimension, dimension),
        dtype=complex,
    )

    for column in range(dimension):
        basis_state = np.zeros(dimension, dtype=complex)
        basis_state[column] = 1.0

        if kind == "single":
            transformed = apply_single_qubit_gate(
                gate,
                basis_state,
                targets,
                number_of_qubits,
            )

        elif kind == "two":
            transformed = apply_two_qubit_gate(
                gate,
                basis_state,
                targets,
                number_of_qubits,
            )

        else:
            raise ValueError("Unknown circuit operation.")

        unitary[:, column] = transformed

    result = unitary @ rho @ unitary.conj().T

    return result, targets if kind == "two" else (targets,)


def simulate_circuit_density_matrix(
    circuit,
    initial_state=None,
    initial_density_matrix=None,
    return_history=False,
):
    """
    Simulate a quantum circuit using density matrices without noise.

    Supply either initial_state or initial_density_matrix, not both.

    Returns the final density matrix, or (final_density_matrix, history)
    when return_history=True.
    """

    if not isinstance(return_history, bool):
        raise TypeError("return_history must be a boolean.")

    number_of_qubits = circuit.number_of_qubits

    if initial_state is not None and initial_density_matrix is not None:
        raise ValueError(
            "Provide an initial state or density matrix, not both."
        )

    if initial_density_matrix is not None:
        rho = validate_density_matrix(
            initial_density_matrix,
            number_of_qubits,
        )

    elif initial_state is not None:
        state = np.asarray(initial_state, dtype=complex)

        if state.shape != (2 ** number_of_qubits,):
            raise ValueError("Initial state dimension is incorrect.")

        rho = state_to_density_matrix(state)

    else:
        state = np.zeros(2 ** number_of_qubits, dtype=complex)
        state[0] = 1.0
        rho = state_to_density_matrix(state)

    history = [rho.copy()]

    for operation in circuit.operations:
        rho, _ = _apply_gate_to_density_matrix(
            rho,
            operation,
            number_of_qubits,
        )

        history.append(rho.copy())

    rho = validate_density_matrix(rho, number_of_qubits)

    if return_history:
        return rho, history

    return rho


def simulate_noisy_circuit(
    circuit,
    initial_state=None,
    initial_density_matrix=None,
    noise_model=None,
    return_history=False,
):
    """
    Simulate a circuit with noise applied after each gate.

    Noise is independently applied to every qubit targeted by a gate.

    Supported noise model keys:
        bit_flip
        phase_flip
        depolarizing

    Supply either initial_state or initial_density_matrix, not both.
    """

    if not isinstance(return_history, bool):
        raise TypeError("return_history must be a boolean.")

    number_of_qubits = circuit.number_of_qubits
    model = _validate_noise_model(noise_model)

    if initial_state is not None and initial_density_matrix is not None:
        raise ValueError(
            "Provide an initial state or density matrix, not both."
        )

    if initial_density_matrix is not None:
        rho = validate_density_matrix(
            initial_density_matrix,
            number_of_qubits,
        )

    elif initial_state is not None:
        state = np.asarray(initial_state, dtype=complex)

        if state.shape != (2 ** number_of_qubits,):
            raise ValueError("Initial state dimension is incorrect.")

        rho = state_to_density_matrix(state)

    else:
        state = np.zeros(2 ** number_of_qubits, dtype=complex)
        state[0] = 1.0
        rho = state_to_density_matrix(state)

    history = [rho.copy()]

    for operation in circuit.operations:
        rho, targets = _apply_gate_to_density_matrix(
            rho,
            operation,
            number_of_qubits,
        )

        if model:
            rho = _apply_noise_model(
                rho,
                targets,
                number_of_qubits,
                model,
            )

        rho = validate_density_matrix(rho, number_of_qubits)
        history.append(rho.copy())

    if return_history:
        return rho, history

    return rho


def state_fidelity(rho, sigma, tolerance=1e-10):
    """
    Calculate squared Uhlmann fidelity between two density matrices.

    F(rho, sigma) = (Tr(sqrt(sqrt(rho) sigma sqrt(rho))))**2
    """

    rho = np.asarray(rho, dtype=complex)
    sigma = np.asarray(sigma, dtype=complex)

    if rho.ndim != 2 or rho.shape[0] != rho.shape[1]:
        raise ValueError("First density matrix must be square.")

    if sigma.shape != rho.shape:
        raise ValueError("Density matrices must have matching shapes.")

    if not np.all(np.isfinite(rho)) or not np.all(np.isfinite(sigma)):
        raise ValueError("Density matrices must contain finite values.")

    if not np.allclose(rho, rho.conj().T):
        raise ValueError("First matrix must be Hermitian.")

    if not np.allclose(sigma, sigma.conj().T):
        raise ValueError("Second matrix must be Hermitian.")

    if not np.isclose(np.trace(rho), 1.0):
        raise ValueError("First matrix must have trace equal to 1.")

    if not np.isclose(np.trace(sigma), 1.0):
        raise ValueError("Second matrix must have trace equal to 1.")

    if np.any(np.linalg.eigvalsh(rho) < -tolerance):
        raise ValueError("First matrix must be positive semidefinite.")

    if np.any(np.linalg.eigvalsh(sigma) < -tolerance):
        raise ValueError("Second matrix must be positive semidefinite.")

    eigenvalues, eigenvectors = np.linalg.eigh(rho)
    eigenvalues = np.clip(eigenvalues, 0.0, None)

    sqrt_rho = (
        eigenvectors
        @ np.diag(np.sqrt(eigenvalues))
        @ eigenvectors.conj().T
    )

    middle = sqrt_rho @ sigma @ sqrt_rho
    middle = (middle + middle.conj().T) / 2

    middle_eigenvalues = np.linalg.eigvalsh(middle)
    middle_eigenvalues = np.clip(middle_eigenvalues, 0.0, None)

    fidelity = np.sum(np.sqrt(middle_eigenvalues)) ** 2

    return float(np.clip(fidelity, 0.0, 1.0))


def density_matrix_purity(density_matrix):
    """Calculate Tr(rho^2), a measure of quantum-state purity."""

    rho = np.asarray(density_matrix, dtype=complex)

    if rho.ndim != 2 or rho.shape[0] != rho.shape[1]:
        raise ValueError("Density matrix must be square.")

    if not np.allclose(rho, rho.conj().T):
        raise ValueError("Density matrix must be Hermitian.")

    return float(np.real(np.trace(rho @ rho)))


def density_matrix_trace_distance(rho, sigma):
    """
    Calculate trace distance:
        D(rho, sigma) = 1/2 * Tr(|rho - sigma|)
    """

    rho = np.asarray(rho, dtype=complex)
    sigma = np.asarray(sigma, dtype=complex)

    if rho.ndim != 2 or rho.shape[0] != rho.shape[1]:
        raise ValueError("First matrix must be square.")

    if sigma.shape != rho.shape:
        raise ValueError("Density matrices must have matching shapes.")

    if not np.allclose(rho, rho.conj().T):
        raise ValueError("First matrix must be Hermitian.")

    if not np.allclose(sigma, sigma.conj().T):
        raise ValueError("Second matrix must be Hermitian.")

    difference = rho - sigma
    eigenvalues = np.linalg.eigvalsh(difference)

    return float(0.5 * np.sum(np.abs(eigenvalues)))


def compare_ideal_and_noisy_circuits(
    circuit,
    initial_state=None,
    initial_density_matrix=None,
    noise_model=None,
):
    """Compare ideal and noisy circuit execution."""

    ideal = simulate_circuit_density_matrix(
        circuit,
        initial_state=initial_state,
        initial_density_matrix=initial_density_matrix,
    )

    noisy = simulate_noisy_circuit(
        circuit,
        initial_state=initial_state,
        initial_density_matrix=initial_density_matrix,
        noise_model=noise_model,
    )

    return {
        "ideal_density_matrix": ideal,
        "noisy_density_matrix": noisy,
        "fidelity": state_fidelity(ideal, noisy),
        "ideal_purity": density_matrix_purity(ideal),
        "noisy_purity": density_matrix_purity(noisy),
        "trace_distance": density_matrix_trace_distance(
            ideal,
            noisy,
        ),
    }
