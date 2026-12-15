import numpy as np

from .gates import is_unitary


class QuantumCircuit:
    """
    Store an ordered sequence of quantum gate operations.

    Qubits are indexed from 0 to number_of_qubits - 1.
    Qubit 0 is the most significant qubit.
    """

    def __init__(self, number_of_qubits):
        if (
            not isinstance(number_of_qubits, int)
            or isinstance(number_of_qubits, bool)
            or number_of_qubits < 1
        ):
            raise ValueError("A circuit must have at least one qubit.")

        self.number_of_qubits = number_of_qubits
        self.operations = []

    def add_single_qubit_gate(self, gate, target_qubit):
        """Add a unitary gate acting on one qubit."""

        if (
            not isinstance(target_qubit, int)
            or isinstance(target_qubit, bool)
            or not 0 <= target_qubit < self.number_of_qubits
        ):
            raise ValueError("Invalid target qubit.")

        gate = np.asarray(gate, dtype=complex)

        if gate.shape != (2, 2):
            raise ValueError("A single-qubit gate must be a 2x2 matrix.")

        if not np.all(np.isfinite(gate)) or not is_unitary(gate):
            raise ValueError("Gate must be a finite unitary matrix.")

        self.operations.append(("single", gate.copy(), target_qubit))

    def add_two_qubit_gate(self, gate, qubits):
        """Add a unitary gate acting on two distinct qubits."""

        if not isinstance(qubits, (tuple, list)) or len(qubits) != 2:
            raise ValueError("Exactly two qubit indices are required.")

        first_qubit, second_qubit = qubits

        for qubit in qubits:
            if (
                not isinstance(qubit, int)
                or isinstance(qubit, bool)
                or not 0 <= qubit < self.number_of_qubits
            ):
                raise ValueError("Invalid qubit index.")

        if first_qubit == second_qubit:
            raise ValueError("A two-qubit gate needs distinct qubits.")

        gate = np.asarray(gate, dtype=complex)

        if gate.shape != (4, 4):
            raise ValueError("A two-qubit gate must be a 4x4 matrix.")

        if not np.all(np.isfinite(gate)) or not is_unitary(gate):
            raise ValueError("Gate must be a finite unitary matrix.")

        self.operations.append(
            ("two", gate.copy(), (first_qubit, second_qubit))
        )

    def add_multi_qubit_gate(self, gate, target_qubits):
        """
        Add a unitary gate acting on two or more selected qubits.

        The order of target_qubits defines the order of the gate's
        input and output tensor-product subsystems.
        """

        if not isinstance(target_qubits, (tuple, list)):
            raise ValueError("target_qubits must be a tuple or list.")

        if len(target_qubits) < 2:
            raise ValueError("A multi-qubit gate needs at least two qubits.")

        if len(set(target_qubits)) != len(target_qubits):
            raise ValueError("Target qubits must be unique.")

        for qubit in target_qubits:
            if (
                not isinstance(qubit, int)
                or isinstance(qubit, bool)
                or not 0 <= qubit < self.number_of_qubits
            ):
                raise ValueError("Invalid qubit index.")

        gate = np.asarray(gate, dtype=complex)
        dimension = 2 ** len(target_qubits)

        if gate.shape != (dimension, dimension):
            raise ValueError(
                "Gate dimension must match the number of target qubits."
            )

        if not np.all(np.isfinite(gate)) or not is_unitary(gate):
            raise ValueError("Gate must be a finite unitary matrix.")

        self.operations.append(
            ("multi", gate.copy(), tuple(target_qubits))
        )