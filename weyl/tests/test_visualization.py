
import matplotlib.pyplot as plt
import pytest

from weyl.quantum.computing.circuits import QuantumCircuit
from weyl.quantum.computing.gates import (
    HADAMARD,
    PAULI_X,
)
from weyl.quantum.computing.multi_qubit_gates import CNOT
from weyl.quantum.computing.visualization import (
    identify_gate,
    plot_quantum_circuit,
)


def test_identify_standard_single_qubit_gates():
    assert identify_gate(HADAMARD) == "H"
    assert identify_gate(PAULI_X) == "X"


def test_identify_standard_two_qubit_gate():
    assert identify_gate(CNOT) == "CNOT"


def test_identify_unknown_gate():
    unknown_gate = HADAMARD @ PAULI_X
    assert identify_gate(unknown_gate) == "U"


def test_plot_empty_circuit():
    circuit = QuantumCircuit(2)

    fig, ax = plot_quantum_circuit(circuit)

    assert fig is not None
    assert ax is not None

    plt.close(fig)


def test_plot_single_qubit_gate():
    circuit = QuantumCircuit(1)
    circuit.add_single_qubit_gate(HADAMARD, 0)

    fig, ax = plot_quantum_circuit(circuit)

    assert fig is not None
    assert ax is not None

    plt.close(fig)


def test_plot_two_qubit_gate():
    circuit = QuantumCircuit(2)
    circuit.add_two_qubit_gate(CNOT, (0, 1))

    fig, ax = plot_quantum_circuit(circuit)

    assert fig is not None
    assert ax is not None

    plt.close(fig)


def test_invalid_circuit():
    with pytest.raises(ValueError):
        plot_quantum_circuit(object())
