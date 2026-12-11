# Frequency-domain laws and adapters

Author frequency-domain models as ordinary functions. Choose a circuit adapter
separately. There is no source descriptor object or separate model hierarchy.

## Delay scattering

```python
from circulax.components import delay_line_scattering
from circulax import sax_component

S, port_map = delay_line_scattering(-1e9, length_um=100.0, loss_dB_cm=0.0)
assert port_map == {"p1": 0, "p2": 1}
Delay = sax_component(delay_line_scattering, frequency_param="f")
```

`delay_line_scattering` returns a standard `sax.SDense`: the complex S matrix
and an explicit name-to-index port map. Rows are outgoing waves and columns
incident waves: `b = S @ a`, both ordered `(p1, p2)`. The common reference is
real 1 ohm, with power-wave amplitudes in sqrt(W):

```text
a = (V + Z*I)/(2*sqrt(Z)); b = (V - Z*I)/(2*sqrt(Z))
```

Terminal current I is positive into the device. `f` is **signed signal
frequency in Hz**, never an optical carrier frequency or wavelength. Both
transmissions are `10**(-loss_dB_cm*length_um/10000/20) * exp(-j*2*pi*f*tau)`,
where `tau=length_um*n_group/2.99792458e14` seconds. Diagonal reflections are
zero. Carrier phase is excluded. This is the single canonical delay law.

The existing `delay_line_fdomain` remains its backward-compatible Y adapter
on main, calling `s_to_y` with the historical `z0=1+1e-12j`. Evaluate the S
function directly to preserve ideal limits. Lossless DC and zero length give
an ideal through; infinite attenuation at positive length gives zero S (a
matched absorber). Its even/odd ideal-through eigenchannels have open/short
boundary conditions. An ideal short must not be encoded as infinite Y. No
artificial loss or epsilon is added to the S law.

[Issue #112](https://github.com/gdsfactory/circulax/issues/112) changes the
existing `sax_component` adapter to retained power-wave constraints. On its
feature branch, the same functional example realizes S directly without
S-to-Y inversion; static positive-real normalization is supplied by the
adapter's `r0` argument. That work owns circuit realization and migration.
This change exposes a standard SAX function it can consume, rather than a
parallel source abstraction. Main's current frequency-driven SAX adapter
still converts S to Y; the example alone does not establish a conversion-free
realization on main. Its explicit `frequency_param="f"` selects the signal
frequency at each solver point instead of freezing it as a model parameter.

## Rational admittance

```python
from functools import partial
import numpy as np
from circulax.components.rational import rational_admittance

# One-port series RC; a fitted SSModel supplies the same A/B/C/D/E arrays.
Y = partial(rational_admittance,
            ss_A=np.array([-1e9]), ss_B=np.array([[1.0]]),
            ss_C=np.array([[-2e7]]), ss_D=np.array([[0.02]]),
            ss_E=np.array([[0.0]]))
admittance = Y(-1e9)
```

`rational_admittance(f, *, ss_A, ss_B, ss_C, ss_D, ss_E)` returns Y in siemens:
`I=Y@V`, with rows currents into the device and columns terminal voltages.
Both axes are ordered `p1, p2, ...`; there is no reference impedance or wave
normalization. `f` is signed signal frequency in Hz, `s=j*2*pi*f`, and
`Y(s)=C @ diag(1/(s-A)) @ B + D + s*E`.

A is a diagonal pole vector `(Ns,)`, B `(Ns,Np)`, C `(Np,Ns)`, D/E `(Np,Np)`.
Arrays retain complex values; zero-state models are valid. Bind fixed arrays
with `functools.partial` for artifact preparation. `rational_fdomain_component`
uses this same function and preserves its full complex128 array defaults and
settable instance fields `ss_A/B/C/D/E`; its factory checks array shapes.
Passing instance arrays explicitly evaluates instance overrides. No scalar
placeholders or Y/S conversions are introduced.

Electrical real-signal laws satisfy `H(-f)=conj(H(f))`. Real or correctly paired
poles/residues can meet that condition. Arbitrary complex state-space models
are preserved without symmetrization. Signed-frequency semantics alone do
not assert that a model represents a real signal.

## Qualification and remaining work

Source tests compare complete complex matrices with propagation/attenuation
and independent RC references, including unequal off-diagonals and a
proportional term. They cover array overrides, JIT/vmap, real-signal symmetry,
arbitrary complex coefficients, ideal-through open/short eigenchannels and
zero S/Y limits. The existing skin-effect fixture is preserved exactly:
`R=R0+a*sqrt(abs(f)+1e-30)`, a real even resistance, without adding the reactive
surface impedance of a different conductor model.

These checks do not establish external source capture, provider residuals or
Jacobians, retained sweep binding, browser execution or integration acceptance.
Nonlinear DC-to-AC/HB integration and transient realization remain out of scope.

Audit revisions: main `d28c49394155532f63800074a663cb7efd57e114`; open
signal-layout PR #119 `b6067e93de795d8c629365d54140a8cb4c99f8ac`; issue #112
feature branch `1cb547ee165b906fa4f41dfb512b2d6466cfd299`; its dependent PR #116
`a5b3954111521cbc984154b7e35c1acb9d66a42a`. Feature implementations are not
incorporated into this main-targeting change.
