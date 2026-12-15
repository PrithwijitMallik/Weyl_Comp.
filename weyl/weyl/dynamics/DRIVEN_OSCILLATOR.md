# Driven Harmonic Oscillator

## 1. Governing Equation

The driven, damped harmonic oscillator is described by:

\[
m\ddot{x}+b\dot{x}+kx=F_0\cos(\Omega t)
\]

Where:

- \(m\): mass
- \(b\): damping coefficient
- \(k\): spring constant
- \(F_0\): driving-force amplitude
- \(\Omega\): driving angular frequency

## 2. Numerical Method

The equations of motion were solved using the classical fourth-order Runge–Kutta (RK4) method implemented in Weyl Computation.

Initial conditions:

\[
x(0)=0,\qquad \dot{x}(0)=0
\]

Simulation interval: 0–100 seconds.

Time steps: 10,000.

Numerical amplitude was measured during the final 20 seconds to reduce transient effects.

## 3. Physical Parameters

| Parameter | Value |
|---|---:|
| Mass | 1.0 |
| Spring constant | 4.0 |
| Damping coefficient | 0.2 |
| Force amplitude | 1.0 |

Driving frequencies tested: 1.0, 1.5, 2.0, 2.5, and 3.0 rad/s.

## 4. Analytical Reference

The theoretical steady-state amplitude is:

\[
A(\Omega)=
\frac{F_0}
{\sqrt{(k-m\Omega^2)^2+(b\Omega)^2}}
\]

## 5. Numerical Results

| Frequency | Numerical amplitude | Theoretical amplitude |
|---:|---:|---:|
| 1.0 | 0.332663 | 0.332595 |
| 1.5 | 0.563355 | 0.563213 |
| 2.0 | 2.499789 | 2.500000 |
| 2.5 | 0.433976 | 0.433861 |
| 3.0 | 0.198607 | 0.198575 |

The numerical results show close agreement with the analytical steady-state amplitudes.

## 6. Interpretation

The strongest response among the tested frequencies occurs at 2.0 rad/s, close to the undamped natural frequency:

\[
\omega_0=\sqrt{\frac{k}{m}}=2
\]

Damping limits the response and shifts the frequency of maximum steady-state amplitude slightly below the undamped natural frequency.

## 7. Limitations

- Only five driving frequencies were tested.
- The frequency of maximum response has not yet been determined precisely.
- The amplitude comparison is a preliminary validation, not a complete numerical convergence study.
- The measurement uses discrete time samples.

## 8. Status

**Preliminary numerical validation completed.**

Further work should include a finer frequency sweep, time-step convergence testing, and additional automated tests.

**Frequency Sweep and Resonance Analysis**

- 101 driving frequencies from 1.0 to 3.0 rad/s.
- Frequency interval of 0.02 rad/s.
- Numerical peak frequency: 2.00 rad/s.
- Numerical maximum amplitude: 2.499789.
- Theoretical amplitude at 2.00 rad/s: 2.500000.
- Numerical and theoretical curves show close agreement.
- The resonance response rises, reaches a peak, and then decreases.