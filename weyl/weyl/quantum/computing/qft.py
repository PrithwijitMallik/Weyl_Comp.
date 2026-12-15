import numpy as np


def quantum_fourier_transform(number_of_qubits):
    """
    Construct the Quantum Fourier Transform matrix.

    Parameters
    ----------
    number_of_qubits : int
        Number of qubits in the system.

    Returns
    -------
    numpy.ndarray
        The QFT unitary matrix.
    """

    if (
        not isinstance(number_of_qubits, (int, np.integer))
        or isinstance(number_of_qubits, (bool, np.bool_))
        or number_of_qubits < 1
    ):
        raise ValueError("number_of_qubits must be a positive integer.")

    dimension = 2 ** number_of_qubits

    indices = np.arange(dimension)

    phase = np.exp(
        2j * np.pi
        * np.outer(indices, indices)
        / dimension
    )

    qft_matrix = phase / np.sqrt(dimension)

    return qft_matrix

from .circuits import QuantumCircuit
from .gates import HADAMARD
from .multi_qubit_gates import SWAP


def build_qft_circuit(number_of_qubits):
    """
    Construct a gate-by-gate QFT circuit.

    Uses Weyl's most-significant-qubit-first convention
    and the positive-exponent QFT convention.
    """

    if (
        not isinstance(number_of_qubits, (int, np.integer))
        or isinstance(number_of_qubits, (bool, np.bool_))
        or number_of_qubits < 1
    ):
        raise ValueError("number_of_qubits must be a positive integer.")

    circuit = QuantumCircuit(int(number_of_qubits))

    for j in range(number_of_qubits):

        # Apply Hadamard to the current qubit.
        circuit.add_single_qubit_gate(HADAMARD, j)

        # Apply controlled-phase rotations.
        for k in range(j + 1, number_of_qubits):

            angle = 2 * np.pi / (2 ** (k - j + 1))

            controlled_phase = np.diag([
                1,
                1,
                1,
                np.exp(1j * angle)
            ]).astype(complex)

            circuit.add_two_qubit_gate(
                controlled_phase,
                (j, k)
            )

    # Reverse qubit order.
    for j in range(number_of_qubits // 2):

        circuit.add_two_qubit_gate(
            SWAP,
            (j, number_of_qubits - 1 - j)
        )

    return circuit

def build_approximate_qft_circuit(number_of_qubits, approximation_degree):
    """
    Construct an approximate Quantum Fourier Transform circuit.

    Controlled-phase rotations are retained only when the
    separation between their qubits is <= approximation_degree.

    A degree of number_of_qubits - 1 produces the exact QFT.
    """

    if (
        not isinstance(number_of_qubits, (int, np.integer))
        or isinstance(number_of_qubits, (bool, np.bool_))
        or number_of_qubits < 1
    ):
        raise ValueError("number_of_qubits must be a positive integer.")

    if (
        not isinstance(approximation_degree, (int, np.integer))
        or isinstance(approximation_degree, (bool, np.bool_))
        or approximation_degree < 1
    ):
        raise ValueError("approximation_degree must be a positive integer.")

    circuit = QuantumCircuit(int(number_of_qubits))

    for j in range(number_of_qubits):

        # Apply Hadamard to the current qubit.
        circuit.add_single_qubit_gate(HADAMARD, j)

        # Retain only controlled-phase rotations within the cutoff.
        for k in range(
            j + 1,
            min(number_of_qubits, j + approximation_degree + 1)
        ):

            angle = 2 * np.pi / (2 ** (k - j + 1))

            controlled_phase = np.diag([
                1,
                1,
                1,
                np.exp(1j * angle)
            ]).astype(complex)

            circuit.add_two_qubit_gate(
                controlled_phase,
                (j, k)
            )

    # Reverse qubit order.
    for j in range(number_of_qubits // 2):
        circuit.add_two_qubit_gate(
            SWAP,
            (j, number_of_qubits - 1 - j)
        )

    return circuit

def build_inverse_qft_circuit(number_of_qubits):
    """
    Construct the inverse Quantum Fourier Transform circuit.

    The inverse circuit is obtained by reversing the exact
    QFT operations and taking the conjugate transpose of
    every gate.
    """

    forward_circuit = build_qft_circuit(number_of_qubits)

    inverse_circuit = QuantumCircuit(number_of_qubits)

    for operation in reversed(forward_circuit.operations):

        operation_type = operation[0]

        if operation_type == "single":
            _, gate, target = operation

            inverse_circuit.add_single_qubit_gate(
                gate.conj().T,
                target
            )

        elif operation_type == "two":
            _, gate, targets = operation

            inverse_circuit.add_two_qubit_gate(
                gate.conj().T,
                targets
            )

    return inverse_circuit

