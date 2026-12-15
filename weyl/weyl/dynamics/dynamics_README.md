# Weyl Computation — Dynamics Module

**Status:** First-version implementation  
**Language:** Python

## 1. Overview

The Dynamics module provides numerical tools for studying ordinary differential equations (ODEs) and classical dynamical systems.

It currently supports:

- Numerical integration using Euler and fourth-order Runge–Kutta (RK4) methods.
- Harmonic and damped harmonic oscillators.
- Coupled harmonic oscillators and normal modes.
- Driven harmonic oscillators and resonance analysis.
- Energy diagnostics and numerical-versus-analytical comparisons.
- Visualization of trajectories, velocities, energies, and frequency responses.

## 2. Numerical methods

### Forward Euler method

For an initial-value problem

\[
\frac{dy}{dt}=f(t,y),
\]

the Euler method advances the solution using

\[
y_{n+1}=y_n+\Delta t\,f(t_n,y_n).
\]

Euler integration is simple and useful for introductory numerical experiments. It generally has first-order global accuracy.

### Fourth-order Runge–Kutta method

The RK4 method calculates four intermediate slopes:

\[
k_1=f(t_n,y_n),
\]

\[
k_2=f(t_n+\frac{h}{2},y_n+\frac{hk_1}{2}),
\]

\[
k_3=f(t_n+\frac{h}{2},y_n+\frac{hk_2}{2}),
\]

\[
k_4=f(t_n+h,y_n+hk_3).
\]

The solution is updated using

\[
y_{n+1}=y_n+\frac{h}{6}(k_1+2k_2+2k_3+k_4).
\]

RK4 has fourth-order global accuracy for sufficiently smooth problems under suitable step-size conditions.

## 3. Supported physical systems

### Harmonic oscillator

\[
m\ddot{x}+kx=0
\]

Natural angular frequency:

\[
\omega_0=\sqrt{\frac{k}{m}}.
\]

### Damped harmonic oscillator

\[
m\ddot{x}+b\dot{x}+kx=0.
\]

The damping coefficient controls the rate of energy dissipation.

### Coupled harmonic oscillators

The current implementation models two equal masses connected by three identical springs.

\[
m\ddot{x}_1=-2kx_1+kx_2
\]

\[
m\ddot{x}_2=kx_1-2kx_2.
\]

The normal-mode angular frequencies are

\[
\omega_1=\sqrt{\frac{k}{m}},
\qquad
\omega_2=\sqrt{\frac{3k}{m}}.
\]

### Driven harmonic oscillator

\[
m\ddot{x}+b\dot{x}+kx
=F_0\cos(\Omega t).
\]

The theoretical steady-state amplitude is

\[
A(\Omega)=
\frac{F_0}
{\sqrt{(k-m\Omega^2)^2+(b\Omega)^2}}.
\]

This model is used to investigate resonance and frequency response.

## 4. Energy diagnostics

For the undamped harmonic oscillator:

\[
E=\frac{1}{2}mv^2+\frac{1}{2}kx^2.
\]

For the coupled oscillator:

\[
E=
\frac{1}{2}m(v_1^2+v_2^2)
+\frac{1}{2}kx_1^2
+\frac{1}{2}k(x_2-x_1)^2
+\frac{1}{2}kx_2^2.
\]

For damped systems, mechanical energy is expected to decrease over time.

Energy diagnostics help identify numerical drift and assess whether a simulation behaves consistently with the governing equations.

## 5. Package structure

```text
dynamics/
├── __init__.py
├── ode.py
├── visualization.py
├── coupled_oscillator.py
├── driven_oscillator.py
├── COUPLED_OSCILLATORS.md
├── DRIVEN_OSCILLATOR.md
└── README.md
```

## 6. Basic usage

From the Weyl project root:

```python
import numpy as np

from weyl.dynamics import (
    rk4_ode,
    harmonic_oscillator
)

time_points = np.linspace(0, 10, 1001)

solution = rk4_ode(
    harmonic_oscillator,
    [1.0, 0.0],
    time_points
)

position = solution[:, 0]
velocity = solution[:, 1]
```

The initial state is `[position, velocity]`.

The solver returns one solution row for each requested time point.

## 7. Testing

Run the Dynamics tests:

```powershell
python -m pytest .\tests\test_dynamics.py -v
```

Run the complete project test suite:

```powershell
python -m pytest .\tests -v
```

The tests cover solver behaviour, output dimensions, invalid inputs, energy diagnostics, oscillator behaviour, and resonance.

## 8. Dependencies

The current implementation uses:

- NumPy
- Matplotlib
- pytest for automated testing

The Dynamics module does not currently require SciPy.

## 9. Current limitations

This is the first implementation of the module, not a fully validated research-grade numerical package.

Current limitations include:

- Fixed time-step integration.
- No adaptive time-step solver.
- No general-purpose stiff ODE solver.
- Limited coverage of nonlinear dynamical systems.
- No comprehensive parameter uncertainty analysis.
- No systematic stability and convergence benchmark across all models.
- Physical units are not enforced automatically.

These limitations will guide future development and validation.

## 10. Future development

Potential extensions include:

- Adaptive Runge–Kutta integration.
- Nonlinear oscillators.
- Chaotic dynamical systems.
- Hamiltonian systems and symplectic integrators.
- Phase-space analysis.
- Stability and bifurcation analysis.
- More extensive convergence and conservation studies.

---

**Weyl Computation — Dynamics Module**

An open-source computational physics component for reproducible numerical experiments.
