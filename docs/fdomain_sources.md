# Frequency-domain source laws

Stationary matrix laws are available through `Component.fdomain_source`, a
`circulax.FdomainSource` descriptor. It records the callable `evaluate`, ordered
`ports`, `representation` (`"S"` or `"Y"`), `reference_impedance` and
`normalization`. It is source metadata, not an execution or solver API.

`evaluate(f, **parameters)` returns one complex `(Np, Np)` matrix. `f` is in Hz
and is **signed signal frequency** (`frequency_semantics="signed_signal"`),
not an optical carrier frequency or wavelength. Batch with `jax.vmap` where
needed. Rows are outputs and columns inputs (`matrix_convention=
"rows_output_columns_input"`); both axes use the exact declared port order.

- **Y:** `I = Y @ V`, with terminal currents directed into the device. Values
  are in siemens; there is no reference impedance. Normalization is
  `"terminal_voltage_current"`.
- **S:** `b = S @ a`, with incident `a` and outgoing `b`. Normalization is
  `"power_waves"`, at the common finite positive real impedance `Z` in ohms:
  `a = (V + Z*I)/(2*sqrt(Z))`, `b = (V - Z*I)/(2*sqrt(Z))`. Wave amplitudes
  have units sqrt(W) in the chosen phasor convention. The descriptor does not
  rescale S or convert between representations.

`@fdomain_component(ports=...)` retains its original Y callable as
`fdomain_source.evaluate`. Native `solver_call(f, args)` behavior is unchanged.
A source may instead preserve an earlier representation, as the delay does
below; inspect the descriptor rather than assuming it returns native solver Y.
The descriptor validates the declared port layout and reference, not the law's
values, matrix shape, passivity or domain. A consumer must check the evaluated
shape and finite values in its own admission/execution boundary.

## Delay line

```python
from circulax.components import delay_line_fdomain, delay_line_scattering

source = delay_line_fdomain.fdomain_source
assert source.evaluate is delay_line_scattering
assert source.ports == ("p1", "p2")
assert source.reference_impedance == 1.0
S = source.evaluate(-1e9, length_um=100.0, loss_dB_cm=0.0, n_group=4.0)
```

This is the original reciprocal S law: diagonal entries zero and both
transmissions `10**(-loss_dB_cm*length_um/10000/20) * exp(-j*2*pi*f*tau)`,
where `tau=length_um*n_group/2.99792458e14` seconds. It contains no optical
carrier phase. Native `delay_line_fdomain` still calls `s_to_y` with its
historical default `z0=1+1e-12j`, preserving existing behavior. Source evaluation
uses the canonical S callable directly, with **real** reference 1; it never
uses that legacy conversion or its imaginary offset.

Lossless DC and zero length give an ideal through S matrix. Infinite
attenuation at positive length gives zero S (a matched absorber). These are
finite source values, even where an equivalent finite Y matrix does not exist.
For a one-port S source, open, short and match are respectively `+1`, `-1`, `0`.
An open is also valid as zero Y. An ideal short must not be encoded as infinite
Y. No artificial loss or epsilon is added to the source law.

## Rational admittance

```python
import inspect
from types import SimpleNamespace
import numpy as np
from circulax.components.rational import rational_fdomain_component

# One-port series RC admittance; a fitted SSModel supplies the same arrays.
ss = SimpleNamespace(A=np.array([-1e9]), B=np.array([[1.0]]),
                     C=np.array([[-2e7]]), D=np.array([[0.02]]),
                     E=np.array([[0.0]]))
Model = rational_fdomain_component(ss)
source = Model.fdomain_source
Y = source.evaluate(-1e9)
arrays = {p: v.default for p, v in inspect.signature(source.evaluate).parameters.items()
          if p.startswith("ss_")}
Y_changed = source.evaluate(1e9, ss_D=arrays["ss_D"] * 2)
```

The law is `Y(s)=C @ diag(1/(s-A)) @ B + D + s*E`, with `s=j*2*pi*f`.
Ports are `p1, p2, ...`; A is a diagonal pole **vector**, not a dense state
matrix. Shapes are A `(Ns,)`, B `(Ns,Np)`, C `(Np,Ns)`, D/E `(Np,Np)`.
The factory checks these shapes and preserves complex128 arrays, including
empty state arrays for a static or purely proportional model. Defaults are
snapshots of the factory input. Instance fields `ss_A/B/C/D/E` remain array
valued and settable; source defaults do not follow a separately modified
instance. Pass instance arrays explicitly when using those overrides.
A consumer may specialize fixed arrays while preparing an artifact; replacing
them with scalar placeholders changes the model and is not supported.

Electrical real-signal laws satisfy `H(-f)=conj(H(f))`. Real or correctly paired
poles/residues can meet that condition. Arbitrary complex state-space models
are preserved as authored; the API does not symmetrize them. Signed-frequency
semantics alone do not assert that a source represents a real signal.

## Qualification and boundary

`tests/test_fdomain_source.py` checks complete complex delay responses against
propagation time and attenuation, rational Y against independent RC responses
with unequal off-diagonals and a proportional term, complex coefficients,
array defaults/overrides, JIT/vmap, real-signal symmetry and ideal source limits.
`tests/test_fdomain_model.py` additionally qualifies the existing skin-effect
fixture: `R=R0+a*sqrt(abs(f)+1e-30)`, a purely real even resistance, without
adding the reactive surface impedance of a different conductor model.

These are source-level checks. They do not establish external source capture,
electrical provider residuals/Jacobians, retained binding, sweep planning,
transactional failures, browser execution or integration acceptance. Nonlinear
DC-to-AC/HB integration and transient realization are outside this contract.

Audit baseline: Circulax main `d28c49394155532f63800074a663cb7efd57e114`;
related open signal-layout PR #119 head
`b6067e93de795d8c629365d54140a8cb4c99f8ac` was inspected, not incorporated.
That PR's optional F/Q coordinate metadata does not declare frequency-domain
matrix representations or electrical wave normalization.
