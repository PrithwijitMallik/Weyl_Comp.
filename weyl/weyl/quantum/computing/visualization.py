
import numpy as np
import matplotlib.pyplot as plt

from .gates import (
    IDENTITY,
    PAULI_X,
    PAULI_Y,
    PAULI_Z,
    HADAMARD,
    PHASE_S,
)
from .multi_qubit_gates import CNOT, CONTROLLED_Z, SWAP


def identify_gate(gate):
    """Return a readable name for a supported quantum gate."""

    gate = np.asarray(gate, dtype=complex)

    single_qubit_gates = {
        "I": IDENTITY,
        "X": PAULI_X,
        "Y": PAULI_Y,
        "Z": PAULI_Z,
        "H": HADAMARD,
        "S": PHASE_S,
    }

    two_qubit_gates = {
        "CNOT": CNOT,
        "CZ": CONTROLLED_Z,
        "SWAP": SWAP,
    }

    if gate.shape == (2, 2):
        for name, known_gate in single_qubit_gates.items():
            if np.allclose(gate, known_gate):
                return name

    if gate.shape == (4, 4):
        for name, known_gate in two_qubit_gates.items():
            if np.allclose(gate, known_gate):
                return name

    return "U"


def plot_quantum_circuit(circuit):
    """
    Draw a quantum circuit using Matplotlib.

    Recognizes Weyl's standard single-qubit and two-qubit gates.
    Unknown unitary gates are labelled U.
    """

    if not hasattr(circuit, "number_of_qubits"):
        raise ValueError("Invalid quantum circuit.")

    if not hasattr(circuit, "operations"):
        raise ValueError("Circuit has no operations list.")

    number_of_qubits = circuit.number_of_qubits
    operations = circuit.operations

    if number_of_qubits < 1:
        raise ValueError("Circuit must contain at least one qubit.")

    figure_width = max(6, 1.5 * (len(operations) + 1))

    fig, ax = plt.subplots(
        figsize=(figure_width, max(2, number_of_qubits * 1.2))
    )

    # Draw horizontal qubit wires.
    for qubit in range(number_of_qubits):
        ax.plot(
            [0, len(operations) + 1],
            [-qubit, -qubit],
            color="black",
            linewidth=1
        )

        ax.text(
            -0.3,
            -qubit,
            f"q{qubit}",
            ha="right",
            va="center"
        )

    # Draw each operation.
    for index, operation in enumerate(operations):

        if not isinstance(operation, tuple) or len(operation) != 3:
            raise ValueError("Invalid circuit operation format.")

        operation_type, gate, targets = operation
        x_position = index + 1
        gate_name = identify_gate(gate)

        if operation_type == "single":

            target = targets

            ax.scatter(
                x_position,
                -target,
                s=600,
                marker="s",
                facecolor="white",
                edgecolor="black",
                zorder=3
            )

            ax.text(
                x_position,
                -target,
                gate_name,
                ha="center",
                va="center",
                zorder=4
            )

        elif operation_type == "two":

            first, second = targets

            # Connect the two qubits.
            ax.plot(
                [x_position, x_position],
                [-first, -second],
                color="black",
                linewidth=1.5
            )

            # Draw one joint gate box on each affected qubit.
            for target in (first, second):

                ax.scatter(
                    x_position,
                    -target,
                    s=600,
                    marker="s",
                    facecolor="white",
                    edgecolor="black",
                    zorder=3
                )

                ax.text(
                    x_position,
                    -target,
                    gate_name,
                    ha="center",
                    va="center",
                    fontsize=8,
                    zorder=4
                )

        else:
            raise ValueError("Unknown circuit operation type.")

    ax.set_title("Weyl Quantum Circuit")
    ax.set_xlim(-0.7, len(operations) + 1.5)
    ax.set_ylim(-number_of_qubits + 0.5, 0.5)
    ax.axis("off")

    plt.tight_layout()

    return fig, ax
