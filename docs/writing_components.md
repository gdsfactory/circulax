## Writing Components

Components are pure Python functions with a decorator. They are automatically compatible with `jax.jit`, `jax.vmap`, and `jax.grad`.

`@component` and `@source` validate signatures and create component classes without
executing their physics or setup functions. Constructing an instance only stores
its parameters; physics runs when the instance or solver interface is evaluated.
Errors in the function body therefore surface on evaluation with the supplied
parameters, rather than during an artificial evaluation of defaults at import.

---

## Quick Reference

| Decorator | Use case | DC | Transient | HB |
|---|---|:--:|:--:|:--:|
| `@component` | Electrical & photonic — time-invariant physics | ✓ | ✓ | ✓ |
| `@source` | Time-varying sources (AC, pulse, modulated optical) | ✓ | ✓ | ✓ |
| `@fdomain_component` | Electrically frequency-dependent impedance (skin effect, wideband interconnect) | ✓ | ✗ | ✓ |
| `sax_component` | Photonic models already written for the SAX library | ✓ | ✓ | ✓ |
| `osdi_component` | Verilog-A compact models compiled with OpenVAF | ✓ | ✓ | ✗ |

---

### Function Signature

Every component computes the instantaneous balance equations for its ports and states:

```python
def MyComponent(signals, [t], **params):
    # 1. Calculate physics
    # 2. Return (Flows, Storage)
```

!!! note "CamelCase function names"
    Component functions use **CamelCase** (`Resistor`, `VoltageSourceAC`) because the decorator promotes them into `equinox.Module` **classes** — Python convention for classes. In the netlist `"component"` key you reference them by whatever string key you pass to `compile_netlist`'s `models` dict, which is typically the lowercase name (e.g. `"resistor"`). The two names are independent.


### Arguments

 1) ```signals```: A unified view of every port and internal state declared by
 the decorator. Current values use attribute access (for example,
 `signals.p1` or `signals.i_L`), and delayed values use
 `signals.at_delay(tau)`.

 2) ```t``` (Time): Optional. Only present if you use the `@source` decorator.

 3) ```**params```: Keyword arguments defining the physical properties (Resistance, Length, Refractive Index).

### Return Values

The function must return a tuple of two dictionaries: ```(f_dict, q_dict)```.

* ```f_dict``` (The Flow/Balance Vector):

    * For Ports: Represents the "Flow" (Current) entering the node.

    * For internal state variables: Represents the algebraic constraint (should sum to 0).

* ```q_dict``` (The Storage Vector):

    * Represents the time-dependent quantity (Charge, Flux) stored in a variable.

    * The solver computes $\frac{d}{dt}(q\_dict)$.

---

## `@component` — Time-Invariant Physics

For components that do not depend explicitly on time (resistors, transistors, diodes, etc.).

#### Example: A Simple Resistor

```python
import jax.numpy as jnp
from circulax.components.base_component import component, Signals

@component(ports={"p1": float, "p2": float})
def Resistor(signals: Signals, R: float = 1e3):
    """Ohm's Law: I = V / R"""
    i = (signals.p1 - signals.p2) / (R + 1e-12)
    return {"p1": i, "p2": -i}, {}
```

#### Example: A Capacitor (Storage Term)

Reactive components use `q_dict` for the quantity differentiated with respect to time.

```python
@component(ports={"p1": float, "p2": float})
def Capacitor(signals: Signals, C: float = 1e-12):
    """I = C * dV/dt  →  I = dQ/dt"""
    v_drop = signals.p1 - signals.p2
    q_val = C * v_drop
    return {}, {"p1": q_val, "p2": -q_val}
```

#### Example: An Inductor (Internal State Variable)

When a component requires a state variable not directly tied to a port voltage (e.g. the current through an inductor), declare it in `states=`. The solver adds it to the global state vector.

```python
@component(ports={"p1": float, "p2": float}, states={"i_L": float})
def Inductor(signals: Signals, L: float = 1e-9):
    """V = L * di/dt  →  flux φ = L * i_L"""
    v_drop = signals.p1 - signals.p2
    # f_dict: KCL at ports, algebraic constraint on i_L
    # q_dict: flux = L * i_L  →  solver computes V = dφ/dt
    return (
        {"p1": signals.i_L, "p2": -signals.i_L, "i_L": v_drop},
        {"i_L": -L * signals.i_L},
    )
```

#### Example: Coupled Inductors and an Ideal Transformer

`CoupledInductors` and `IdealTransformer` (in `circulax.components.electronic`) are two-winding primitives with the same terminal contract: primary `p1`/`p2`, secondary `s1`/`s2`, **dots on `p1` and `s1`**, winding currents positive into the dotted terminal. Swap `s1`/`s2` (or negate `k`) to reverse polarity.

| Component | Parameters | Valid range | Equations |
|-----------|------------|-------------|-----------|
| `CoupledInductors` | `L1`, `L2`, `k` | `L1, L2 > 0`, `-1 <= k <= 1` | `v1 = L1 di1/dt + M di2/dt`, `v2 = M di1/dt + L2 di2/dt`, `M = k sqrt(L1 L2)` |
| `IdealTransformer` | `n = N1/N2` | `n > 0` | `v1 = n v2`, `i2 = -n i1` |

Instances with different `L1`/`L2`/`k`/`n` share one batched component group.

DC and singular limits:

- At DC each winding of `CoupledInductors` is a short circuit. A winding with no DC path to a reference leaves its nodes floating and the DC Jacobian singular, so ground `p2` and `s2` (or set `g_leak`).
- `|k| = 1` makes the inductance matrix singular: inconsistent winding voltages have no solution and transient/AC solves are ill-posed. For perfect coupling use an `IdealTransformer` plus a magnetizing `Inductor` on the primary.
- `IdealTransformer` has no frequency dependence and **passes DC** (`v1 = n v2` at `ω = 0`), unlike a physical transformer. Add a magnetizing inductor for low-frequency roll-off.

---

## Declaring real and complex signals

Use ordered mappings in `@component` and `@source` to declare each signal once.
`float` means one real baseband coordinate; `complex` means real and imaginary
coordinates. Dictionary insertion order defines port order and internal-unknown
order. The generated class retains the existing `ports` and `states` name tuples.

```python
@component(
    ports={
        "p1": complex,
        "p2": complex,
        "heater": float,
        "heater_return": float,
    },
    states={"a1": complex, "a2": complex, "temperature": float},
    holomorphic=False,
)
def HeatedSection(signals: Signals, transmission: float = 0.8,
                  resistance: float = 100.0, thermal_tau: float = 1e-6):
    voltage = signals.heater - signals.heater_return
    current = voltage / resistance
    return {
        "p1": signals.a1 - transmission * signals.a2,
        "p2": signals.a2 - transmission * signals.a1,
        "a1": signals.a1 + transmission * signals.a2 - signals.p1,
        "a2": signals.a2 + transmission * signals.a1 - signals.p2,
        "heater": current,
        "heater_return": -current,
        "temperature": signals.temperature - voltage * current,
    }, {"temperature": thermal_tau * signals.temperature}
```

`states` includes private algebraic unknowns, such as the incident waves `a1` and
`a2`, as well as differential states. A simple real electrical law needs no
separate representation list:

```python
@component(ports={"p": float, "n": float})
def Resistor(signals: Signals, R: float = 100.0):
    current = (signals.p - signals.n) / R
    return {"p": current, "n": -current}, {}
```

Factories can generate names and representations together. Delayed reads use the
same `Signals` interface and layout as current reads:

```python
def wave_chain(count: int):
    if count < 1:
        raise ValueError("count must be positive")
    states = {f"a{k}": complex for k in range(count)}

    @component(ports={"input": complex, "output": complex}, states=states,
               holomorphic=True)
    def Chain(signals: Signals, tau: float = 1e-12):
        previous = signals.at_delay(tau).input
        f = {"input": 0.0}
        for name in states:
            value = getattr(signals, name)
            f[name] = value - previous
            previous = value
        f["output"] = signals.output - previous
        return f, {}

    return Chain
```

Existing SAX callables remain unchanged. `sax_component(existing_callable)`
declares its generated ports and auxiliary incident waves complex automatically,
using canonical sanitized names. Aliases refer to those canonical ports; they do
not create additional signals or require another declaration.

### Compatibility and representation guarantees

Legacy name tuples remain supported. Their representation is **unspecified**
when no `complex_signals` declaration is supplied. For tuple declarations,
`complex_signals=("optical",)` declares the listed coordinates complex and all
others real; `complex_signals=()` explicitly declares an all-real layout.

Typed mappings derive this compatibility attribute on the generated class:
`None` means unspecified, `()` means all real, and a nonempty tuple names the
complex signals in port/state order. Explicit `complex_signals` and typed entries
must agree. Combining a nonempty untyped tuple with a mapping requires an explicit
complete `complex_signals` declaration; otherwise use mappings for both.
Unknown/repeated names, unsupported mapping values and conflicting declarations
fail at definition time without evaluating the physics. Only the exact built-in
`float` and `complex` type objects are supported as mapping values.

These are coordinate declarations, not runtime casts, precision settings, units,
or voltage/current classifications. Parameter annotations remain ordinary Python
annotations: `gain: complex` does not declare any field of `signals`. Mappings work
with postponed annotations because their values are ordinary decorator arguments.

Native solver dtype selection, equations and JAX derivatives are unchanged.
A real-valued exporter must require a complete declaration or an explicit caller
layout; it must not interpret `None` as all real or infer representation from one
operating point. Export evaluates the same F/Q laws on the declared coordinate
domain, retaining both quadratures of each complex signal. Real/complex layouts
are independent of `holomorphic`: non-holomorphic optical laws still need both
quadratures. A real electrical coordinate can have a complex **AC phasor** without
being a complex baseband signal. Frequency-domain admittance providers do not
acquire complex baseband declarations merely because their response is complex.

## `@source` — Time-Dependent Sources

For components that vary with time (AC sources, pulse generators, modulated optical sources). Injects `t` as the second argument.

Voltage sources need an internal state `i_src` — the voltage is prescribed, so the current is the unknown.

```python
from circulax.components.base_component import source

@source(ports={"p1": float, "p2": float}, states={"i_src": float})
def VoltageSourceAC(
    signals: Signals,
    t: float,
    V: float = 1.0,
    freq: float = 1e6,
    phase: float = 0.0,
):
    """Sinusoidal voltage source: V_s(t) = V · sin(2πf·t + φ)"""
    v_target = V * jnp.sin(2 * jnp.pi * freq * t + phase)
    constraint = (signals.p1 - signals.p2) - v_target
    return {"p1": signals.i_src, "p2": -signals.i_src, "i_src": constraint}, {}
```

### Declaring ideal source clamps

`Circuit.sp_wavelength` attaches matched boundaries to the selected ports. A port that an ideal
voltage/field source already clamps would be silently overridden, so the analysis rejects it. The
check cannot be inferred from the physics function: declare the clamped terminals on the decorator
with `ideal_voltage_constraint_ports`, naming the ports whose voltage the source prescribes.

```python
@source(ports=("p1", "p2"), states=("i_src",), ideal_voltage_constraint_ports=("p1", "p2"))
def FieldSource(signals: Signals, t: float, V: float = 1.0):
    return {"p1": signals.i_src, "p2": -signals.i_src, "i_src": (signals.p1 - signals.p2) - V}, {}
```

The built-in voltage and optical field sources declare it already. A custom source that omits it
is not detected, so wavelength characterization would replace its clamp with the matched boundary.

---

## `@Component.setup` — Deferred Initialisation

When a component has expensive derived quantities that depend only on a subset of its parameters (e.g. round-trip coefficients in a ring resonator), use `@Component.setup` to compute them separately. The setup function runs inside the JAX trace, so gradients flow through it.

Declare `init` immediately after `signals`, then register a setup function:

```python
@component(ports=("in_", "thru", "drop"))
def RingMod(signals, init, kappa=0.3, neff=2.4, L=62.8, V_pi=2.0, V=0.0):
    phi = init["phi"] * (1.0 + V / V_pi)
    # ... use init["a"], init["t"], phi in CMT equations

@RingMod.setup
def _(kappa=0.3, neff=2.4, L=62.8):
    a = jnp.exp(-1e-3 * L / 2.0)
    t = jnp.sqrt(1.0 - kappa**2)
    return {"a": a, "t": t, "phi": 2.0 * jnp.pi * neff * L}
```

The setup function only needs to declare the parameters it uses — extra physics params are silently dropped. See the [Ring Modulator example](examples/ring_modulator.md) for a full worked example with gradient verification.

---

## Fixed propagation delay

Use `signals.at_delay(tau)` to read every component-local port and state at
`t - tau`. The delay is a non-negative duration in seconds and may depend on
differentiable component parameters.

```python
@component(ports=("p1", "p2"), states=("a1", "a2"))
def TransmissionLine(signals: Signals, tau: float = 1e-9, z0: float = 50.0):
    past = signals.at_delay(tau)
    b1 = past.a2
    b2 = past.a1
    return {
        "p1": (signals.a1 - b1) / z0,
        "p2": (signals.a2 - b2) / z0,
        "a1": signals.p1 - signals.a1 - b1,
        "a2": signals.p2 - signals.a2 - b2,
    }, {}
```

The same declaration is interpreted as an identity at DC, accepted-history
interpolation in transient analysis, and an exact spectral phase shift in AC
and harmonic balance. A component may currently use one unique delay; reuse
the returned snapshot when reading several values.

---

## Holomorphic Components and AC Analysis

When running S-parameter (AC) analysis on complex-valued circuits, circulax needs to know whether a component's physics function is **holomorphic** (complex-differentiable). This determines whether the fast N×N Wirtinger system or the full 2N×2N real-block system is used.

### What is holomorphic?

A function is holomorphic if it only uses operations that are complex-differentiable: addition, multiplication, division, `jnp.exp`, `jnp.sin`, `jnp.sqrt`, matrix operations, etc.

Operations like `jnp.real()`, `jnp.imag()`, `jnp.conj()`, and `jnp.abs()` (on complex inputs) are **not** holomorphic — they couple the field and its conjugate, so the Jacobian cannot be collapsed into a single N×N complex matrix.

### Default: `holomorphic=False` (safe)

By default, components are marked `holomorphic=False`. This means any circuit containing them will use the full 2N×2N real-block system for AC analysis, which is **always correct** but slower (2N×2N vs N×N).

```python
@component(ports=("p1", "p2", "v_e"), states=("a", "i_out"))
def RingModulator(signals, ...):
    voltage = jnp.real(signals.v_e)  # non-holomorphic operation
    ...
```

### Opting in: `holomorphic=True` (fast)

When you know your component only uses holomorphic operations, set `holomorphic=True` to enable the faster N×N path. If *every* component in a circuit is holomorphic, `circuit.sp()` will automatically use the fast path.

```python
@component(ports=("p1", "p2"), holomorphic=True)
def Resistor(signals, R=1e3):
    i = (signals.p1 - signals.p2) / R
    return {"p1": i, "p2": -i}, {}
```

All built-in passive components (resistors, capacitors, inductors, waveguides, couplers) and linear sources are marked `holomorphic=True`. Non-linear components that use clipping or comparisons on signal values (diodes, MOSFETs) default to `holomorphic=False`.

### Compile-time validation

When compiling a complex-valued circuit, circulax traces each `holomorphic=True` component with complex inputs and inspects the JAX computation graph (jaxpr) for non-holomorphic primitives. If a mismatch is detected, a warning is emitted:

```
UserWarning: Component group 'ring_eo' is marked holomorphic=True but uses
non-holomorphic operations: real. Set holomorphic=False on its
@component/@source decorator.
```

### Auto-detection at circuit level

`circuit.sp()` defaults to `holomorphic="auto"`, which inspects all component groups:

- If every group has `holomorphic=True` → uses the fast N×N Wirtinger system
- If any group has `holomorphic=False` → uses the full 2N×2N real-block system

You can override with `circuit.sp(..., holomorphic=True)` or `circuit.sp(..., holomorphic=False)`.

---

## `@fdomain_component` — Frequency-Domain Components

For components whose admittance depends on the electrical signal frequency and cannot be expressed as an instantaneous time-domain relation.

Examples: skin-effect resistors ($Z(f) = R_0 + a\sqrt{f}$), wideband interconnect models from EM simulation, or alternative reactive formulations ($Y_C(f) = j2\pi f C$).

### Signature contract

The decorated function must:

1. Accept `f` (frequency in Hz) as its **first** positional argument.
2. Accept any number of keyword parameters, **all with defaults**.
3. Return a square Y-matrix of shape `(n_ports, n_ports)` with `dtype=complex128`.

```python
from circulax import fdomain_component
import jax.numpy as jnp

@fdomain_component(ports=("p1", "p2"))
def SkinEffectResistor(f: float, R0: float = 1.0, a: float = 1e-4):
    """Z(f) = R0 + a·√|f| — resistance rises with frequency."""
    Z = R0 + a * jnp.sqrt(jnp.abs(f) + 1e-30)  # +ε avoids √0 at DC
    Y = 1.0 / Z
    return jnp.array([[Y, -Y], [-Y, Y]], dtype=jnp.complex128)
```

### Solver behaviour

| Solver | Behaviour |
|--------|-----------|
| **DC** | Evaluated at `f = 0`. Skin-effect reduces to `R₀`; a capacitor (`Y = j2πfC`) becomes an open circuit. Make sure `Y(0)` is finite — add a small series resistance for components that would otherwise diverge (e.g. pure inductors). |
| **Harmonic Balance** | Evaluated at each harmonic `k·f₀`. The contribution `Y(k·f₀) @ V_k` is added directly to the frequency-domain residual `R_k` before the inverse FFT. |
| **Transient** | **Not supported.** A frequency-dependent admittance requires convolving `h(t) = IFFT{Y(f)}` with the voltage waveform, which is incompatible with the per-time-step Newton loop. Calling `circuit.transient()` or low-level `setup_transient()` with an f-domain component raises `RuntimeError`. |

### Equivalence with time-domain reactive components

For linear components, both formulations produce **identical Harmonic Balance results**:

| Time-domain (`@component`) | F-domain (`@fdomain_component`) | HB contribution at harmonic k |
|---|---|---|
| `q_C = C·V` → solver adds `jkω₀·C·V_k` | `Y_C(f) = j2πfC` → adds `j2πkf₀·C·V_k` | identical |
| flux `φ = L·i_L` → solver adds `jkω₀·L·I_k` | `Y_L(f) = 1/(j2πfL)` → adds `V_k/(j2πkf₀L)` | identical |

The `harmonic_balance` example notebook (Part 3) demonstrates this numerically: replacing the time-domain `Capacitor` and `Inductor` with `@fdomain_component` equivalents gives waveform errors below solver tolerance (~10⁻¹⁰ V).

The f-domain path has one practical advantage: the inductor no longer needs an internal state variable `i_L`, reducing the system size by one variable.

---

## Photonic Components

Optical field amplitudes are treated as complex-valued "voltages" and S-parameter-derived admittances as "conductances". Since photonic S-parameters describe the steady state at a given wavelength — the Y-matrix is constant w.r.t. the electrical solver frequency — photonic components use `@component`, not `@fdomain_component`.

### A: Manual `@component` with `s_to_y()`

Build the S-matrix, convert to Y via `s_to_y`, return `I = Y @ V`.

```python
from circulax.s_transforms import s_to_y

@component(ports={"p1": float, "p2": float})
def OpticalWaveguide(
    signals: Signals,
    length_um: float = 100.0,
    neff: float = 2.4,
    wavelength_nm: float = 1310.0,
    loss_dB_cm: float = 1.0,
):
    """Single-mode waveguide with propagation loss and phase shift."""
    phi = 2.0 * jnp.pi * neff * (length_um / wavelength_nm) * 1000.0
    loss = loss_dB_cm * (length_um / 10000.0)
    T = 10.0 ** (-loss / 20.0) * jnp.exp(-1j * phi)

    S = jnp.array([[0.0, T], [T, 0.0]], dtype=jnp.complex128)
    Y = s_to_y(S)

    v_vec = jnp.array([signals.p1, signals.p2], dtype=jnp.complex128)
    i_vec = Y @ v_vec
    return {"p1": i_vec[0], "p2": i_vec[1]}, {}
```

Use this approach for new photonic components.

### B: `sax_component` — importing SAX models

Wraps existing [SAX](https://flaport.github.io/sax/) models (e.g. from gdsfactory PDK libraries) without rewriting physics. Auto-detects port names and handles S→Y conversion.

```python
from circulax.s_transforms import sax_component

# A pure SAX model function (no circulax dependency)
def sax_coupler(coupling: float = 0.5):
    kappa = coupling ** 0.5
    tau = (1 - coupling) ** 0.5
    return {
        ("in0", "out0"): tau,
        ("in0", "out1"): 1j * kappa,
        ("in1", "out0"): 1j * kappa,
        ("in1", "out1"): tau,
    }

# Ports ('in0', 'in1', 'out0', 'out1') are detected automatically
Coupler = sax_component(sax_coupler)
```

Use `sax_component` only for reusing existing SAX models. For new components, prefer the explicit `@component` pattern.

---

## `osdi_component` — Verilog-A Compact Models

Load industry-standard Verilog-A models (PSP, BSIM, JUNCAP, etc.) compiled to `.osdi` binaries by [OpenVAF](https://openvaf.semimod.de/). Requires the optional `bosdi` package:

```sh
pip install circulax[verilog-a]
```

```python
from circulax import osdi_component

PSP103 = osdi_component(
    osdi_path="psp103.osdi",
    ports=("D", "G", "S", "B"),
    default_params={"LEVEL": 103, "TNOM": 27.0, ...},
)
```

Simulator settings queried through Verilog-A `$simparam` are separate from device
parameters. Supply finite numeric values when compiling the circuit:

```python
circuit = compile_circuit(
    netlist,
    models_map,
    simparams={"scale": 2.0, "tnom": 27.0},
)
```

These settings apply to all native OSDI devices and carry through DC, AC and
transient analyses, including device parameter updates. `osdi_component(...,
simparams={...})` can supply descriptor defaults; circuit-wide entries override
matching defaults. `resolved.compile(simparams={...})` supports the same mapping
for parsed netlists. Names are case-sensitive and omitted settings use the
model's own defaults. Units follow the model's query (the SPICE `tnom` query
uses degrees Celsius, while `temperature=` uses kelvin).

The mapping is copied at registration. For a sweep, use `set_simparams` outside
JIT and rerun the analysis on the returned circuit:

```python
for scale in [1.0, 2.0, 3.0]:
    updated = circuit.set_simparams(scale=scale)
    result = updated.dc()
```

`set_simparams({"scale": 2.0}, tnom=30.0)` also accepts a mapping and keyword
arguments; keywords take precedence. Updates merge into the existing settings.
The method returns a new circuit and leaves the original and its JIT callables
valid. It rebuilds native setup and analysis variants, reusing registrations for
matching settings; Verilog-A binaries are not recompiled. These are static
configuration rather than differentiable device parameters, and they do not
change the host solver's `rtol`, `atol` or `g_leak`.

OSDI models bypass the standard `@component` decorator — they are evaluated via FFI and use finite-difference sensitivities rather than AD. See the [OSDI Ring Oscillator](examples/ring_oscillator_osdi.md) and [PSP103 Parameter Fitting](examples/05_psp103_ring_param_fitting.md) examples.

---

## Under the Hood

The `@component` decorator dynamically generates an `equinox.Module` subclass.

When you write:

```python
@component(ports=("a", "b"))
def MyResistor(signals, R=100.0):
```

The decorator:

1. **Introspects** the function signature to find parameters (`R`) and defaults (`100.0`).
2. **Generates** an `eqx.Module` class named `MyResistor`.
3. **Registers** the parameters as module fields, making them JAX-differentiable.
4. **Creates** a `_fast_physics` method that unrolls dict lookups into raw array ops for use inside `jax.jit` / `jax.vmap`.

## Differential/common-mode adapter

`DifferentialAdapter` connects full differential/common-mode electrical ports
`d`, `c` to physical conductor ports `a`, `b`. It is bidirectional and preserves
power, including unequal or nonlinear loads on the physical ports:

```python
from circulax.components import DifferentialAdapter
# Va = Vc + Vd/2; Vb = Vc - Vd/2
models = {"adapter": DifferentialAdapter}
```

Currents are positive **into the adapter** at every port. Its constraints are
`Id = -(Ia-Ib)/2` and `Ic = -(Ia+Ib)`, so the sum of instantaneous port powers
is zero. The modal impedances use `Zd=2*Zodd` and `Zc=Zeven/2`. Connect adapters
at each distributed load location when two modal lines drive individual devices.

## Buffered analog filters

`LowPass1`, `Biquad`, and `Bessel3` are continuous-time voltage components with
`inp` and `out` ports, unity DC gain, infinite input impedance and ideal zero
output impedance. They are useful for driver and behavioral models. They are
active buffered blocks; put a resistor after the output when a finite driver
impedance is needed.

```python
from circulax.components import Bessel3, Biquad, LowPass1

models = {"driver_filter": Bessel3}
instances = {
    "FILTER": {"component": "driver_filter", "settings": {"f3db": 35e9}},
}
```

All three use a positive `f3db` in Hz at which the voltage magnitude is
`1/sqrt(2)` of its DC value. `Biquad` additionally takes positive `Q`; its
natural frequency is adjusted to maintain that cutoff as Q changes. Large Q
can produce peaking. `Bessel3` matches the third-order analog Bessel prototype
with magnitude normalization, as in
[`scipy.signal.bessel(..., analog=True, norm="mag")`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.signal.bessel.html).
The complex response, including phase, is part of each model. At 35 GHz,
`Bessel3` has about 7.98 ps DC group delay; maximally flat delay does not mean
zero delay. The same equations apply to DC, AC and transient analyses.

### Filters and traveling-wave models

These buffered blocks can model driver bandwidth and its associated phase lag.
For distributed electrodes, use `mode_transmission_line` with attenuation, RF
phase effective index and characteristic impedance versus frequency. The MZM
tutorial uses that workflow and checks the loaded RF phase index against the
optical group index. It has no Bessel shaping in its propagation or drivers.
