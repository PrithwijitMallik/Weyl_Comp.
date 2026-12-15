# Quantum Arithmetic

## Overview

Weyl provides reversible quantum arithmetic operations using unitary permutation matrices. These operations implement modular arithmetic on computational basis states and preserve quantum superpositions.

For an \(n\)-qubit register, the arithmetic operates modulo \(2^n\).

## Mathematical Foundations

### Modular Addition

The addition unitary implements:

\[
U_{\mathrm{add}}|a\rangle|b\rangle
=
|a\rangle|a+b \bmod 2^n\rangle
\]

The first register is preserved while the second register stores the modular sum.

### Modular Subtraction

The subtraction unitary implements:

\[
U_{\mathrm{sub}}|a\rangle|b\rangle
=
|a\rangle|b-a \bmod 2^n\rangle
\]

### Constant Addition

For a fixed integer constant \(c\):

\[
U_c|b\rangle
=
|b+c \bmod 2^n\rangle
\]

### Controlled Addition

Controlled addition uses a control qubit:

\[
U_{\mathrm{c-add}}|c\rangle|a\rangle|b\rangle
=
|c\rangle|a\rangle|b+ca \bmod 2^n\rangle
\]

When the control qubit is zero, the target register remains unchanged. When it is one, addition is performed.

### Controlled Subtraction

\[
U_{\mathrm{c-sub}}|c\rangle|a\rangle|b\rangle
=
|c\rangle|a\rangle|b-ca \bmod 2^n\rangle
\]

### Controlled Constant Addition

\[
U_{\mathrm{c-const}}|c\rangle|b\rangle
=
|c\rangle|b+c\,k \bmod 2^n\rangle
\]

where \(k\) is a fixed integer constant.

## Implementation

The module is located at:

`weyl/quantum/computing/quantum_arithmetic.py`

It constructs dense unitary permutation matrices representing reversible arithmetic transformations.

The implementation supports:
- Modular addition.
- Modular subtraction.
- Constant addition.
- Controlled addition.
- Controlled subtraction.
- Controlled constant addition.
- Quantum circuit construction.
- Statevector simulation.

## Public API

```python
from weyl.quantum.computing import (
    build_addition_unitary,
    build_subtraction_unitary,
    build_constant_addition_unitary,
    build_controlled_addition_unitary,
    build_controlled_subtraction_unitary,
    build_controlled_constant_addition_unitary,
    build_quantum_arithmetic_circuit,
    simulate_quantum_arithmetic,
)
```

## Example

```python
import numpy as np

from weyl.quantum