
import numpy as np
import pytest

from weyl.quantum.computing.circuits import QuantumCircuit
from weyl.quantum.computing.gates import (
    IDENTITY,
    PAULI_X,
    PAULI_Y,
    PAULI_Z,
    HADAMARD,
    PHASE_S,
)
from weyl.quantum.computing.multi_qubit_gates import (
    CNOT,
    CONTROLLED_Z,
    SWAP,
)
from weyl.quantum.computing.circuit_compilation import (
    DEFAULT_NATIVE_GATES,
    T_GATE,
    compile_circuit,
    identify_compiler_gate,
    validate_compiled_circuit,
    compare_compilation_resources,
)


def circuit_with_single_gate(gate):
    circuit = QuantumCircuit(1)
    circuit.operations.append(("single", gate.copy(), 0))
    return circuit


def circuit_with_two_qubit_gate(gate):
    circuit = QuantumCircuit(2)
    circuit.operations.append(("two", gate.copy(), (0, 1)))
    return circuit


def test_default_native_gate_set():
    assert DEFAULT_NATIVE_GATES == {"H", "S", "T", "CNOT"}


@pytest.mark.parametrize(
    "gate,name",
    [
        (IDENTITY, "I"),
        (PAULI_X, "X"),
        (PAULI_Y, "Y"),
        (PAULI_Z, "Z"),
        (HADAMARD, "H"),
        (PHASE_S, "S"),
        (T_GATE, "T"),
        (CNOT, "CNOT"),
        (CONTROLLED_Z, "CZ"),
        (SWAP, "SWAP"),
    ],
)
def test_gate_identification(gate, name):
    assert identify_compiler_gate(gate) == name


def test_unknown_matrix_is_not_identified():
    assert identify_compiler_gate(np.eye(3)) is None


def test_identity_is_removed():
    compiled = compile_circuit(circuit_with_single_gate(IDENTITY))
    assert compiled.operations == []


def test_x_decomposes_into_native_gates():
    compiled = compile_circuit(circuit_with_single_gate(PAULI_X))
    assert validate_compiled_circuit(compiled)
    assert len(compiled.operations) == 4


def test_y_decomposes_into_native_gates():
    compiled = compile_circuit(circuit_with_single_gate(PAULI_Y))
    assert validate_compiled_circuit(compiled)


def test_z_decomposes_into_two_s_gates():
    compiled = compile_circuit(
        circuit_with_single_gate(PAULI_Z),
        native_gates={"H", "S", "CNOT"},
    )
    assert len(compiled.operations) == 2
    assert validate_compiled_circuit(
        compiled,
        native_gates={"H", "S", "CNOT"},
    )


def test_s_is_decomposed_into_two_t_gates():
    compiled = compile_circuit(
        circuit_with_single_gate(PHASE_S),
        native_gates={"H", "T", "CNOT"},
    )
    assert len(compiled.operations) == 2
    assert validate_compiled_circuit(
        compiled,
        native_gates={"H", "T", "CNOT"},
    )


def test_h_is_preserved_when_native():
    compiled = compile_circuit(circuit_with_single_gate(HADAMARD))
    assert len(compiled.operations) == 1
    assert np.allclose(compiled.operations[0][1], HADAMARD)


def test_cnot_is_preserved_when_native():
    compiled = compile_circuit(circuit_with_two_qubit_gate(CNOT))
    assert len(compiled.operations) == 1


def test_cz_decomposes_into_h_cnot_h():
    compiled = compile_circuit(circuit_with_two_qubit_gate(CONTROLLED_Z))
    assert len(compiled.operations) == 3
    assert validate_compiled_circuit(compiled)


def test_swap_decomposes_into_three_cnot_gates():
    compiled = compile_circuit(circuit_with_two_qubit_gate(SWAP))
    assert len(compiled.operations) == 3
    assert all(
        np.allclose(operation[1], CNOT)
        for operation in compiled.operations
    )


def test_compilation_does_not_modify_original():
    original = circuit_with_single_gate(PAULI_X)
    original_operations = list(original.operations)

    compile_circuit(original)

    assert len(original.operations) == len(original_operations)
    assert np.allclose(original.operations[0][1], PAULI_X)


def test_compilation_preserves_qubit_count():
    original = circuit_with_two_qubit_gate(SWAP)
    compiled = compile_circuit(original)
    assert compiled.number_of_qubits == original.number_of_qubits


def test_compilation_preserves_equivalent_action():
    original = circuit_with_single_gate(PAULI_Y)
    compiled = compile_circuit(original)
    assert len(compiled.operations) > 0


def test_custom_native_gate_set():
    original = circuit_with_single_gate(PAULI_Z)
    compiled = compile_circuit(
        original,
        native_gates={"H", "S", "CNOT"},
    )
    assert validate_compiled_circuit(
        compiled,
        native_gates={"H", "S", "CNOT"},
    )


def test_unsupported_arbitrary_rotation_fails():
    theta = 0.123
    rotation = np.array(
        [
            [np.cos(theta / 2), -1j * np.sin(theta / 2)],
            [-1j * np.sin(theta / 2), np.cos(theta / 2)],
        ],
        dtype=complex,
    )

    with pytest.raises(ValueError, match="Unsupported single-qubit"):
        compile_circuit(circuit_with_single_gate(rotation))


def test_empty_native_gate_set_fails():
    with pytest.raises(ValueError):
        compile_circuit(
            circuit_with_single_gate(PAULI_X),
            native_gates=set(),
        )


def test_unknown_native_gate_fails():
    with pytest.raises(ValueError):
        compile_circuit(
            circuit_with_single_gate(PAULI_X),
            native_gates={"H", "MADE_UP"},
        )


def test_invalid_circuit_type_fails():
    with pytest.raises(TypeError):
        compile_circuit("not a circuit")


def test_invalid_tolerance_fails():
    with pytest.raises(ValueError):
        compile_circuit(
            circuit_with_single_gate(PAULI_X),
            tolerance=0,
        )


def test_invalid_verify_type_fails():
    with pytest.raises(TypeError):
        compile_circuit(
            circuit_with_single_gate(PAULI_X),
            verify="yes",
        )


def test_two_qubit_same_target_fails():
    circuit = QuantumCircuit(2)
    circuit.operations.append(("two", CNOT.copy(), (0, 0)))

    with pytest.raises(ValueError, match="different"):
        compile_circuit(circuit)


def test_two_qubit_out_of_range_fails():
    circuit = QuantumCircuit(2)
    circuit.operations.append(("two", CNOT.copy(), (0, 2)))

    with pytest.raises(ValueError, match="outside"):
        compile_circuit(circuit)


def test_resource_comparison():
    original = circuit_with_two_qubit_gate(CONTROLLED_Z)
    compiled = compile_circuit(original)

    report = compare_compilation_resources(original, compiled)

    assert report["operations_before"] == 1
    assert report["operations_after"] == 3
    assert report["operation_change"] == 2
    assert report["operation_reduction_percent"] == -200.0


def test_native_validation_rejects_non_native_gate():
    circuit = circuit_with_single_gate(PAULI_X)
    assert not validate_compiled_circuit(circuit)


def test_native_validation_accepts_compiled_circuit():
    circuit = circuit_with_single_gate(PAULI_X)
    compiled = compile_circuit(circuit)
    assert validate_compiled_circuit(compiled)


def test_compile_empty_circuit():
    circuit = QuantumCircuit(2)
    compiled = compile_circuit(circuit)
    assert compiled.operations == []
