import numpy as np

from .qft import quantum_fourier_transform


def estimate_phase(unitary, eigenstate, number_of_counting_qubits):
    """
    Estimate the eigenphase of a unitary operator.

    The eigenstate must satisfy:

        U |psi> = exp(2*pi*i*phi) |psi>

    Parameters
    ----------
    unitary : numpy.ndarray
        A unitary matrix.

    eigenstate : numpy.ndarray
        A normalized eigenvector of the unitary matrix.

    number_of_counting_qubits : int
        Number of counting qubits.

    Returns
    -------
    dict
        Estimated phase, measurement probabilities,
        and measurement integer.
    """

    if (
        not isinstance(number_of_counting_qubits, (int, np.integer))
        or isinstance(number_of_counting_qubits, (bool, np.bool_))
        or number_of_counting_qubits < 1
    ):
        raise ValueError(
            "number_of_counting_qubits must be a positive integer."
        )

    U = np.asarray(unitary, dtype=complex)
    state = np.asarray(eigenstate, dtype=complex)

    if U.ndim != 2 or U.shape[0] != U.shape[1]:
        raise ValueError("Unitary operator must be a square matrix.")

    dimension = U.shape[0]

    if dimension < 2 or dimension & (dimension - 1):
        raise ValueError(
            "Unitary dimension must be a power of two."
        )

    if state.shape != (dimension,):
        raise ValueError(
            "Eigenstate dimension must match the unitary operator."
        )

    if not np.all(np.isfinite(U)) or not np.all(np.isfinite(state)):
        raise ValueError("Inputs must contain finite values.")

    if not np.allclose(U.conj().T @ U, np.eye(dimension)):
        raise ValueError("Operator must be unitary.")

    if not np.isclose(np.linalg.norm(state), 1.0):
        raise ValueError("Eigenstate must be normalized.")

    eigenvalue_action = U @ state

    eigenvalue = np.vdot(state, eigenvalue_action)

    if not np.allclose(
        eigenvalue_action,
        eigenvalue * state
    ):
        raise ValueError(
            "Input state must be an eigenstate of the unitary operator."
        )

    if not np.isclose(abs(eigenvalue), 1.0):
        raise ValueError("Eigenvalue must have magnitude one.")

    phase = (np.angle(eigenvalue) / (2 * np.pi)) % 1.0

    number_of_states = 2 ** number_of_counting_qubits

    qft = quantum_fourier_transform(number_of_counting_qubits)

    inverse_qft = qft.conj().T

    counting_probabilities = np.zeros(
        number_of_states,
        dtype=float
    )

    for measurement_integer in range(number_of_states):

        amplitude = np.sum(
            np.exp(
                2j * np.pi * np.arange(number_of_states)
                * (phase - measurement_integer / number_of_states)
            )
        ) / number_of_states

        counting_probabilities[measurement_integer] = (
            abs(amplitude) ** 2
        )

    counting_probabilities = np.maximum(
        counting_probabilities,
        0.0
    )

    counting_probabilities /= np.sum(counting_probabilities)

    estimated_integer = int(
        np.argmax(counting_probabilities)
    )

    estimated_phase = (
        estimated_integer / number_of_states
    )

    return {
        "phase": phase,
        "estimated_phase": estimated_phase,
        "measurement_integer": estimated_integer,
        "measurement_binary": format(
            estimated_integer,
            f"0{number_of_counting_qubits}b"
        ),
        "probabilities": counting_probabilities,
        "number_of_counting_qubits": number_of_counting_qubits,
        "phase_resolution": 1 / number_of_states,
    }

def controlled_unitary(unitary):
    """
    Construct a controlled version of a single-qubit unitary.

    The first qubit is the control.
    The second qubit is the target.
    """

    U = np.asarray(unitary, dtype=complex)

    if U.shape != (2, 2):
        raise ValueError("Unitary must be a 2x2 matrix.")

    if not np.all(np.isfinite(U)):
        raise ValueError("Unitary must contain finite values.")

    if not np.allclose(U.conj().T @ U, np.eye(2)):
        raise ValueError("Operator must be unitary.")

    controlled = np.eye(4, dtype=complex)

    controlled[2:4, 2:4] = U

    return controlled

def controlled_unitary_powers(unitary, number_of_counting_qubits):
    """
    Generate controlled powers U^(2^j).

    Returns a list ordered by increasing power:
    U, U^2, U^4, ...
    """

    U = np.asarray(unitary, dtype=complex)

    if U.shape != (2, 2):
        raise ValueError("Unitary must be a 2x2 matrix.")

    if not np.all(np.isfinite(U)):
        raise ValueError("Unitary must contain finite values.")

    if not np.allclose(U.conj().T @ U, np.eye(2)):
        raise ValueError("Operator must be unitary.")

    if (
        not isinstance(number_of_counting_qubits, (int, np.integer))
        or isinstance(number_of_counting_qubits, (bool, np.bool_))
        or number_of_counting_qubits < 1
    ):
        raise ValueError(
            "number_of_counting_qubits must be a positive integer."
        )

    controlled_powers = []

    current_power = U.copy()

    for _ in range(number_of_counting_qubits):

        controlled_powers.append(
            controlled_unitary(current_power)
        )

        current_power = current_power @ current_power

    return controlled_powers

from .circuits import QuantumCircuit
from .gates import HADAMARD
from .qft import build_inverse_qft_circuit


def build_phase_estimation_circuit(
    unitary,
    number_of_counting_qubits
):
    """
    Construct a circuit for single-qubit quantum phase estimation.

    Counting qubits occupy indices 0 to n-1.
    The eigenstate qubit occupies index n.
    """

    controlled_powers = controlled_unitary_powers(
        unitary,
        number_of_counting_qubits
    )

    circuit = QuantumCircuit(
        number_of_counting_qubits + 1
    )

    # Prepare the counting register in uniform superposition.
    for qubit in range(number_of_counting_qubits):
        circuit.add_single_qubit_gate(
            HADAMARD,
            qubit
        )

    # Apply controlled powers of the unitary.
    eigenstate_qubit = number_of_counting_qubits

    for control_qubit, controlled_gate in enumerate(
    reversed(controlled_powers)
):
        circuit.add_two_qubit_gate(
            controlled_gate,
            (control_qubit, eigenstate_qubit)
        )

    # Apply inverse QFT to the counting register.
    inverse_qft = build_inverse_qft_circuit(
        number_of_counting_qubits
    )

    for operation in inverse_qft.operations:

        if operation[0] == "single":
            _, gate, target = operation

            circuit.add_single_qubit_gate(
                gate,
                target
            )

        elif operation[0] == "two":
            _, gate, targets = operation

            circuit.add_two_qubit_gate(
                gate,
                targets
            )

    return circuit
