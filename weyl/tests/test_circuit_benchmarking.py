
import numpy as np
import pytest

from weyl.quantum.computing.circuits import QuantumCircuit
from weyl.quantum.computing.gates import HADAMARD, PAULI_X
from weyl.quantum.computing.multi_qubit_gates import CNOT, SWAP

from weyl.quantum.computing.circuit_benchmarking import (
    profile_circuit,
    benchmark_circuit,
    benchmark_circuits,
    benchmark_qubit_scaling,
    create_benchmark_report,
)


def create_simple_circuit(number_of_qubits=2):
    circuit = QuantumCircuit(number_of_qubits)

    for qubit in range(number_of_qubits):
        circuit.add_single_qubit_gate(HADAMARD, qubit)

    return circuit


def test_profile_empty_circuit():
    circuit = QuantumCircuit(2)

    result = profile_circuit(circuit)

    assert result["number_of_qubits"] == 2
    assert result["total_gates"] == 0
    assert result["circuit_depth"] == 0


def test_profile_single_qubit_gates():
    circuit = QuantumCircuit(2)

    circuit.add_single_qubit_gate(HADAMARD, 0)
    circuit.add_single_qubit_gate(PAULI_X, 1)

    result = profile_circuit(circuit)

    assert result["single_qubit_gates"] == 2
    assert result["two_qubit_gates"] == 0
    assert result["multi_qubit_gates"] == 0
    assert result["total_gates"] == 2
    assert result["circuit_depth"] == 1


def test_profile_sequential_gates():
    circuit = QuantumCircuit(1)

    circuit.add_single_qubit_gate(HADAMARD, 0)
    circuit.add_single_qubit_gate(PAULI_X, 0)

    result = profile_circuit(circuit)

    assert result["total_gates"] == 2
    assert result["circuit_depth"] == 2


def test_profile_two_qubit_gate():
    circuit = QuantumCircuit(2)
    circuit.add_two_qubit_gate(CNOT, (0, 1))

    result = profile_circuit(circuit)

    assert result["two_qubit_gates"] == 1
    assert result["circuit_depth"] == 1


def test_profile_multi_qubit_gate():
    circuit = QuantumCircuit(3)

    circuit.add_multi_qubit_gate(
        np.eye(8, dtype=complex),
        (0, 1, 2),
    )

    result = profile_circuit(circuit)

    assert result["multi_qubit_gates"] == 1
    assert result["total_gates"] == 1
    assert result["circuit_depth"] == 1


def test_profile_parallel_operations():
    circuit = QuantumCircuit(3)

    circuit.add_single_qubit_gate(HADAMARD, 0)
    circuit.add_single_qubit_gate(HADAMARD, 1)
    circuit.add_single_qubit_gate(HADAMARD, 2)

    result = profile_circuit(circuit)

    assert result["circuit_depth"] == 1


def test_profile_mixed_operations():
    circuit = QuantumCircuit(3)

    circuit.add_single_qubit_gate(HADAMARD, 0)
    circuit.add_two_qubit_gate(CNOT, (0, 1))
    circuit.add_single_qubit_gate(PAULI_X, 2)

    result = profile_circuit(circuit)

    assert result["single_qubit_gates"] == 2
    assert result["two_qubit_gates"] == 1
    assert result["total_gates"] == 3
    assert result["circuit_depth"] == 2


def test_profile_statevector_memory():
    circuit = QuantumCircuit(3)

    result = profile_circuit(circuit)

    assert result["statevector_memory_bytes"] == 128
    assert result["statevector_memory_mebibytes"] > 0


def test_profile_dense_operator_memory():
    circuit = QuantumCircuit(2)

    result = profile_circuit(circuit)

    assert result["dense_operator_memory_bytes"] == 256


def test_benchmark_basic_circuit():
    circuit = create_simple_circuit()

    result = benchmark_circuit(
        circuit,
        repetitions=3,
        warmup=1,
    )

    assert result["number_of_qubits"] == 2
    assert result["total_gates"] == 2
    assert len(result["execution_times_seconds"]) == 3
    assert result["median_execution_time_seconds"] > 0


def test_benchmark_timing_statistics():
    circuit = create_simple_circuit()

    result = benchmark_circuit(
        circuit,
        repetitions=4,
        warmup=1,
    )

    times = result["execution_times_seconds"]

    assert result["minimum_execution_time_seconds"] == min(times)
    assert result["maximum_execution_time_seconds"] == max(times)
    assert result["median_execution_time_seconds"] == np.median(times)
    assert result["standard_deviation_seconds"] >= 0


def test_benchmark_memory_fields():
    circuit = create_simple_circuit()

    result = benchmark_circuit(
        circuit,
        repetitions=2,
        warmup=0,
    )

    assert "python_traced_current_bytes" in result
    assert "python_traced_peak_bytes" in result
    assert result["python_traced_peak_bytes"] >= 0
    assert "memory_measurement" in result


def test_benchmark_initial_state():
    circuit = QuantumCircuit(1)

    circuit.add_single_qubit_gate(HADAMARD, 0)

    initial_state = np.array([0, 1], dtype=complex)

    result = benchmark_circuit(
        circuit,
        initial_state=initial_state,
        repetitions=2,
        warmup=0,
    )

    assert result["number_of_qubits"] == 1


def test_benchmark_reproducibility_metadata():
    circuit = create_simple_circuit()

    result = benchmark_circuit(
        circuit,
        repetitions=2,
        warmup=0,
        seed=42,
    )

    assert result["seed"] == 42
    assert result["python_version"]
    assert result["numpy_version"]
    assert result["platform"]


def test_benchmark_multiple_circuits():
    circuits = [
        create_simple_circuit(1),
        create_simple_circuit(2),
    ]

    results = benchmark_circuits(
        circuits,
        repetitions=2,
        warmup=0,
    )

    assert len(results) == 2
    assert results[0]["circuit_index"] == 0
    assert results[1]["circuit_index"] == 1


def test_benchmark_qubit_scaling():
    def factory(number_of_qubits):
        return create_simple_circuit(number_of_qubits)

    results = benchmark_qubit_scaling(
        factory,
        [1, 2, 3],
        repetitions=2,
        warmup=0,
    )

    assert len(results) == 3

    assert [
        result["number_of_qubits"]
        for result in results
    ] == [1, 2, 3]


def test_benchmark_report():
    circuit = create_simple_circuit()

    result = benchmark_circuit(
        circuit,
        repetitions=2,
        warmup=0,
    )

    report = create_benchmark_report([result])

    assert report["benchmark_count"] == 1
    assert len(report["benchmarks"]) == 1
    assert report["benchmarks"][0]["number_of_qubits"] == 2


def test_profile_invalid_circuit():
    with pytest.raises(ValueError):
        profile_circuit(None)


def test_benchmark_invalid_repetitions():
    circuit = create_simple_circuit()

    with pytest.raises(ValueError):
        benchmark_circuit(circuit, repetitions=0)


def test_benchmark_invalid_warmup():
    circuit = create_simple_circuit()

    with pytest.raises(ValueError):
        benchmark_circuit(circuit, warmup=-1)


def test_benchmark_invalid_initial_state_dimension():
    circuit = QuantumCircuit(2)

    with pytest.raises(ValueError):
        benchmark_circuit(
            circuit,
            initial_state=np.array([1, 0], dtype=complex),
            repetitions=1,
            warmup=0,
        )


def test_benchmark_unnormalized_initial_state():
    circuit = QuantumCircuit(1)

    with pytest.raises(ValueError):
        benchmark_circuit(
            circuit,
            initial_state=np.array([2, 0], dtype=complex),
            repetitions=1,
            warmup=0,
        )


def test_benchmark_empty_circuit_list():
    with pytest.raises(ValueError):
        benchmark_circuits([])


def test_scaling_invalid_factory():
    with pytest.raises(ValueError):
        benchmark_qubit_scaling(
            None,
            [1, 2],
        )


def test_scaling_duplicate_qubit_counts():
    def factory(number_of_qubits):
        return QuantumCircuit(number_of_qubits)

    with pytest.raises(ValueError):
        benchmark_qubit_scaling(
            factory,
            [1, 1],
        )


def test_scaling_wrong_factory_dimension():
    def factory(number_of_qubits):
        return QuantumCircuit(1)

    with pytest.raises(ValueError):
        benchmark_qubit_scaling(
            factory,
            [2],
            repetitions=1,
            warmup=0,
        )


def test_invalid_benchmark_report():
    with pytest.raises(ValueError):
        create_benchmark_report([])


def test_invalid_gate_unitarity_in_profile():
    circuit = QuantumCircuit(1)

    circuit.operations.append(
        ("single", np.array([[2, 0], [0, 2]], dtype=complex), 0)
    )

    with pytest.raises(ValueError):
        profile_circuit(circuit)


def test_swap_gate_benchmark():
    circuit = QuantumCircuit(2)
    circuit.add_two_qubit_gate(SWAP, (0, 1))

    result = benchmark_circuit(
        circuit,
        repetitions=2,
        warmup=0,
    )

    assert result["two_qubit_gates"] == 1
