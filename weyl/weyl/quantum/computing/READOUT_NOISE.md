# Measurement and Readout Noise

## Overview

This module models classical readout errors in quantum measurement.

The quantum circuit is simulated ideally. Readout noise is applied after
the ideal measurement outcomes are sampled.

## Readout error convention

Each qubit has a 2 × 2 confusion matrix:

    [[P(0 observed | 0 true), P(0 observed | 1 true)],
     [P(1 observed | 0 true), P(1 observed | 1 true)]]

The model supports asymmetric probabilities:

- `p_0_to_1`: probability that a true zero is recorded as one.
- `p_1_to_0`: probability that a true one is recorded as zero.

Errors are independent between qubits.

## Calibration

Prepare the computational basis states:

- `|00...0>` to estimate zero-to-one errors.
- `|11...1>` to estimate one-to-zero errors.

Use the resulting calibration counts with
`calibrate_readout_error_model`.

This estimates per-qubit confusion matrices from observed frequencies.

## Readout mitigation

`mitigate_readout_counts` constructs the full multi-qubit confusion matrix
and applies a pseudoinverse to the observed probability distribution.

The returned values are floating-point corrected counts.

Finite sampling and matrix inversion can produce negative corrected
probabilities. These values are not silently clipped because clipping
would change the estimator.

## Limitations

- Readout errors are assumed independent between qubits.
- Calibration is assumed stable between calibration and measurement.
- Only computational-basis readout is modelled.
- Quantum gate noise is not included in this module.
- Mitigation uses linear inversion and does not enforce positivity.
- The full confusion matrix grows exponentially with qubit count.

This is a classical readout-noise model, not a hardware measurement
backend.