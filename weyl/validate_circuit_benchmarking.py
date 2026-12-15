
import numpy as np

from weyl.quantum.computing.circuits import QuantumCircuit
from weyl.quantum.computing.gates import HADAMARD, PAULI_X
from weyl.quantum.computing.multi_qubit_gates import CNOT

from weyl.quantum.computing.circuit_benchmarking import (
    profile_circuit,
    benchmark_circuit,
    benchmark_qubit_scaling,
    create_benchmark_report,
)


def check(condition, message):
    if not condition:
        raise AssertionError(message)

    print(f"PASS: {message}")


# Experiment 1: Parallel gate depth
circuit = QuantumCircuit(3)

circuit.add_single_qubit_gate(HADAMARD, 0)
circuit.add_single_qubit_gate(HADAMARD, 1)
circuit.add_single_qubit_gate(HADAMARD, 2)

profile = profile_circuit(circuit)

check(
    profile["circuit_depth"] == 1,
    "Independent gates occupy one parallel layer",
)


# Experiment 2: Sequential gate depth
circuit2 = QuantumCircuit(1)

circuit2.add_single_qubit_gate(HADAMARD, 0)
circuit2.add_single_qubit_gate(PAULI_X, 0)

profile2 = profile_circuit(circuit2)

check(
    profile2["circuit_depth"] == 2,
    "Sequential gates occupy separate layers",
)


# Experiment 3: Two-qubit gate profiling
circuit3 = QuantumCircuit(2)

circuit3.add_two_qubit_gate(CNOT, (0, 1))

profile3 = profile_circuit(circuit3)

check(
    profile3["two_qubit_gates"] == 1,
    "Two-qubit gates are counted correctly",
)


# Experiment 4: Statevector memory scaling
memory2 = profile_circuit(QuantumCircuit(2))
memory3 = profile_circuit(QuantumCircuit(3))

check(
    memory3["statevector_memory_bytes"]
    == 2 * memory2["statevector_memory_bytes"],
    "Statevector memory doubles when one qubit is added",
)


# Experiment 5: Dense operator memory scaling
check(
    memory3["dense_operator_memory_bytes"]
    == 4 * memory2["dense_operator_memory_bytes"],
    "Dense operator memory quadruples when one qubit is added",
)


# Experiment 6: Execution benchmark
benchmark = benchmark_circuit(
    circuit,
    repetitions=5,
    warmup=2,
)

check(
    len(benchmark["execution_times_seconds"]) == 5,
    "Benchmark records all five timing repetitions",
)


# Experiment 7: Timing statistics
check(
    benchmark["minimum_execution_time_seconds"]
    <= benchmark["median_execution_time_seconds"]
    <= benchmark["maximum_execution_time_seconds"],
    "Timing statistics are internally consistent",
)


# Experiment 8: Memory reporting
check(
    benchmark["python_traced_peak_bytes"] >= 0,
    "Python-tracked peak memory is reported",
)


# Experiment 9: Qubit scaling
def circuit_factory(number_of_qubits):
    result = QuantumCircuit(number_of_qubits)

    for qubit in range(number_of_qubits):
        result.add_single_qubit_gate(HADAMARD, qubit)

    return result


scaling = benchmark_qubit_scaling(
    circuit_factory,
    [1, 2, 3, 4],
    repetitions=3,
    warmup=1,
)

check(
    [item["number_of_qubits"] for item in scaling]
    == [1, 2, 3, 4],
    "Qubit scaling benchmark covers all requested sizes",
)


# Experiment 10: Reproducible report structure
report = create_benchmark_report(scaling)

check(
    report["benchmark_count"] == 4,
    "Benchmark report contains all scaling experiments",
)


# Experiment 11: Positive execution times
check(
    all(
        item["median_execution_time_seconds"] > 0
        for item in scaling
    ),
    "All measured circuit execution times are positive",
)


# Experiment 12: Gate count consistency
check(
    all(
        item["total_gates"] == item["number_of_qubits"]
        for item in scaling
    ),
    "Generated scaling circuits have the expected gate counts",
)


print("\nAll 12 circuit benchmarking validation checks passed.")
