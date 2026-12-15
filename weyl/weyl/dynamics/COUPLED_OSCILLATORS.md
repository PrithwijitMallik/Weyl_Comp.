# Coupled Harmonic Oscillators

## 1. Overview

This module simulates two equal masses connected by three identical springs. It investigates coupled motion, normal modes, numerical integration, and mechanical energy conservation.

The model is part of the Weyl Computation Dynamics module.

## 2. Physical Model

The system consists of:
- Two equal masses, each with mass \(m\).
- Three identical springs, each with spring constant \(k\).
- Two fixed outer supports.
- One spring connecting the two masses.

### Assumptions

- Springs obey Hooke's law.
- Oscillations are one-dimensional.
- There is no damping.
- There are no external forces.
- The masses and spring constants are identical.
- Displacements are measured from equilibrium.

## 3. Governing Equations

Applying Newton's second law gives:

\[
m\ddot{x}_1=-2kx_1+kx_2
\]

\[
m\ddot{x}_2=kx_1-2kx_2
\]

The state vector is:

\[
\mathbf{y}=[x_1,v_1,x_2,v_2]
\]

where \(x_1,x_2\) are positions and \(v_1,v_2\) are velocities.

## 4. Normal Modes

The system has two normal modes.

### In-phase mode

Both masses move in the same direction.

\[
\omega_1=\sqrt{\frac{k}{m}}
\]

### Out-of-phase mode

The masses move in opposite directions.

\[
\omega_2=\sqrt{\frac{3k}{m}}
\]

For the simulation parameters \(m=1\) and \(k=4\):

- In-phase angular frequency: 2 rad/s.
- Out-of-phase angular frequency: 3.4641 rad/s.

## 5. Numerical Method

The system is integrated using the classical fourth-order Runge–Kutta (RK4) method.

The implementation reuses the shared RK4 solver in `ode.py`.

The initial condition used in the combined-mode simulation is:

\[
[x_1,v_1,x_2,v_2]=[1,0,0,0]
\]

The simulation runs over 20 seconds with 2,001 time points.

## 6. Energy Conservation

The total mechanical energy is:

\[
E=\frac12m(v_1^2+v_2^2)
+\frac12kx_1^2
+\frac12k(x_2-x_1)^2
+\frac12kx_2^2
\]

For an ideal undamped system without external forces, total mechanical energy should remain constant.

### Preliminary numerical result

For \(m=1\), \(k=4\), and the initial condition above:

| Quantity | Result |
|---|---:|
| Initial energy | 4.0 |
| Final energy | 3.9999998542 |
| Maximum absolute energy drift | \(1.4576\times10^{-7}\) |
| Maximum relative energy drift | \(3.6439\times10^{-8}\) |

These results indicate good energy conservation for this particular numerical experiment. They do not establish accuracy for every parameter choice or time step.

## 7. Visualizations

The module provides:
- Position versus time for both masses.
- Total mechanical energy versus time.
- Relative energy error versus time.

Generated plots:
- `coupled_oscillators.png`
- `coupled_oscillator_energy.png`
- `coupled_oscillator_energy_error.png`

## 8. Automated Testing

The Dynamics test suite includes checks for:
- Normal-mode behaviour.
- Numerical solution validity.
- Energy conservation.
- Correct initial energy.
- Finite and non-negative energy values.

The coupled-oscillator energy-conservation test uses a relative drift tolerance of \(10^{-6}\).

## 9. Limitations

The current implementation assumes:
- Equal masses.
- Identical springs.
- Linear spring forces.
- No damping.
- No external driving force.

It has not yet undergone a comprehensive convergence study or independent scientific validation.

## 10. Future Improvements

Potential extensions include:
- Unequal masses and spring constants.
- Damped coupled oscillators.
- Externally driven systems.
- Larger oscillator networks.
- Matrix-based normal-mode analysis.
- Eigenvalue-based frequency calculations.
- Systematic time-step convergence studies.

---

**Weyl Computation — Dynamics Module**

Status: Preliminary implementation with basic numerical tests.