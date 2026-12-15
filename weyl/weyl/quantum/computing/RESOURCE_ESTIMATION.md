
# Quantum Resource Estimation

## 1. Overview

This module estimates the computational resources required by
quantum circuits.

It reports:

- Qubit count
- Gate counts
- Circuit depth
- Statevector memory requirements
- Measurement counts
- Estimated shot requirements
- Statevector scaling with qubit count

## 2. Gate Counts

For a circuit with operations \(G_1,\ldots,G_m\), the gate count
is the number of non-measurement operations.

The module groups operations by their gate labels.

Unknown operations are retained under an `UNKNOWN` or `CUSTOM`
category rather than silently discarded.

## 3. Circuit Depth

Circuit depth estimates the number of sequential gate layers.

Operations on disjoint qubits can be placed in the same layer.
Operations sharing a qubit must occupy different layers.

The implementation uses a greedy earliest-available scheduling
algorithm.

This is a structural estimate. It does not include hardware
connectivity constraints, routing, SWAP insertion, or device-specific
scheduling.

## 4. Statevector Memory

An \(n\)-qubit pure state requires \(2^n\) complex amplitudes.

For complex128 storage:

\[
M=16\cdot 2^n\text{ bytes}
\]

The estimate can be adjusted for different amplitude sizes and
multiple statevector copies.

It excludes temporary arrays, Python object overhead, gate matrices,
simulator caches, and operating-system memory overhead.

## 5. Measurement Resources

For \(N\) independently measured observables, \(S\) shots per
observable and \(R\) repetitions:

\[
S_{\mathrm{total}}=N S R
\]

This simple estimate does not account for grouping commuting
observables, adaptive measurement, readout mitigation, or
measurement overhead on particular devices.

## 6. Qubit Scaling

Statevector storage grows exponentially:

\[
M(n)\propto 2^n
\]

Increasing the number of qubits by one doubles the amplitude
storage requirement.

This makes statevector simulation increasingly demanding even
when a circuit has relatively few gates.

## 7. API Examples

```python
from weyl.quantum.computing.resource_estimation import (
    estimate_circuit_resources,
    estimate_qubit_scaling,
    format_resource_report,
)

report = estimate_circuit_resources(
    circuit,
    shots_per_measurement=1000,
)

print(format_resource_report(report))

scaling = estimate_qubit_scaling([5, 10, 15, 20])
for row in scaling:
    print(row)
```

## 8. Supported Operation Formats

The estimator accepts common operation representations:

```python
("H", 0)
("CNOT", 0, 1)
("CNOT", (0, 1))
{"gate": "H", "target": 0}
{"name": "CNOT", "qubits": [0, 1]}
```

It also accepts circuit objects exposing an `operations`
collection and a qubit-count attribute such as `number_of_qubits`.

## 9. Limitations

1. No hardware-specific runtime prediction.
2. No hardware connectivity or routing model.
3. No SWAP overhead estimation.
4. No error-rate or fault-tolerance estimate.
5. No GPU memory or distributed-memory model.
6. No observable grouping optimization.
7. Circuit depth is based on logical qubit dependencies.
8. Statevector memory excludes simulator overhead.

## 10. Scientific Scope

These are transparent analytical estimates for comparing circuit
structures and understanding simulation scaling.

They are not hardware benchmarks and should not be presented as
measured execution times or guaranteed device resource requirements.