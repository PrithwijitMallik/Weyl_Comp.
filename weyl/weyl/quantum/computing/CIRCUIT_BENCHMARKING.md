# Quantum Circuit Benchmarking

## Overview

Weyl provides tools for profiling and benchmarking quantum circuits simulated by its statevector backend.

The benchmarking module measures circuit structure, execution time, memory estimates, and performance scaling with increasing qubit counts.

## Features

- Single-qubit, two-qubit, and multi-qubit gate counts.
- Parallel circuit-depth estimation.
- Statevector memory estimation.
- Dense full-register operator memory estimation.
- Repeated execution-time measurements.
- Median, mean, minimum, maximum, and standard deviation statistics.
- Python-tracked memory measurements using `tracemalloc`.
- Multiple-circuit benchmarking.
- Qubit-scaling experiments.
- Structured benchmark reports.
- Python, NumPy, and platform metadata.

## Public API

### `profile_circuit(circuit)`

Calculates circuit structure and memory estimates.

Returns:
- Number of qubits.
- Total and categorized gate counts.
- Circuit depth.
- Statevector memory estimates.
- Dense operator memory estimate.

### `benchmark_circuit(circuit, initial_state=None, repetitions=10, warmup=2, seed=None)`

Measures the execution performance of a circuit.

Uses `time.perf_counter()` for timing and reports repeated execution measurements.

The `seed` argument is recorded as benchmark metadata; it does not currently control simulator randomness.

### `benchmark_circuits(circuits, repetitions=10, warmup=2)`

Benchmarks multiple circuits independently.

### `benchmark_qubit_scaling(circuit_factory, qubit_counts, repetitions=5, warmup=1)`

Benchmarks circuits generated for different qubit counts using a circuit factory.

### `create_benchmark_report(results)`

Creates a compact structured report containing key measurements from benchmark results.

## Measurement Methodology

### Execution time

The benchmark performs warm-up simulations before collecting repeated execution times.

The reported statistics include:
- Mean execution time.
- Median execution time.
- Minimum and maximum execution times.
- Standard deviation.

### Statevector memory

A statevector containing \(n\) qubits requires \(2^n\) complex amplitudes.

For complex128 values:

\[
M_{\mathrm{state}}=16\times 2^n\text{ bytes}
\]

### Dense operator memory

A full-register dense operator has dimensions \(2^n\times 2^n\).

Its estimated memory requirement is:

\[
M_{\mathrm{operator}}=16\times 4^n\text{ bytes}
\]

This is a theoretical full-register dense matrix estimate, not a claim that every simulation operation allocates such a matrix.

### Python memory tracing

`tracemalloc` measures Python-tracked memory allocations. It does not necessarily capture all native memory allocated internally by NumPy or other compiled libraries.

Consequently, traced memory must not be interpreted as total process memory or complete hardware memory usage.

## Validation

The feature was validated through:

- 29 targeted automated tests.
- 12 manual validation experiments.
- Public API import verification.
- Full project regression testing.

Experiments checked circuit depth, gate counts, memory scaling, execution timing, benchmark statistics, qubit scaling, and report generation.

## Limitations

- Timing measurements depend on the host machine and system load.
- Results describe the current Weyl simulator, not physical quantum hardware.
- Statevector simulation has exponential memory scaling.
- Dense operator memory is an estimate of a full-register matrix.
- Python memory tracing does not capture every native allocation.
- The `seed` parameter is metadata only in the current implementation.

## Scientific Context

Circuit benchmarking helps characterize the computational cost of quantum simulation.

It provides a foundation for comparing circuit structures, studying scaling behavior, identifying simulation bottlenecks, and evaluating future simulator optimizations.

It does not establish quantum advantage or predict the performance of a physical quantum processor.

## Status

Quantum Circuit Benchmarking has passed targeted tests, manual validation, public API verification, and full project regression testing.