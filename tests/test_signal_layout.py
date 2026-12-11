"""Optional source-interchange layouts preserve native equations and derivatives."""

# Copyright 2026 Circulax authors

from collections.abc import Callable
from functools import partial
from types import MappingProxyType, SimpleNamespace
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from circulax.components.base_component import CircuitComponent, PhysicsReturn, Signals, component, source
from circulax.components.electronic import Resistor
from circulax.components.laser_sections import ThermoOpticPhaseShifter, sampled_bragg_grating
from circulax.components.rational import rational_component
from circulax.components.soa import SemiconductorOpticalAmplifier
from circulax.components.traveling_wave_laser import traveling_wave_laser
from circulax.s_transforms import fdomain_component, sax_component


def test_representation_metadata_does_not_change_physics_or_jacobians() -> None:
    def law(signals: Signals, gain: float = 2.0) -> PhysicsReturn:
        return {"p": gain * signals.p + 1j * signals.state, "state": signals.state}, {"state": signals.state}

    plain = component(ports=("p",), states=("state",))(law)
    declared = component(ports=("p",), states=("state",), complex_signals=("p",))(law)
    assert plain.complex_signals is None
    assert declared.complex_signals == ("p",)

    def evaluate(model: type[CircuitComponent], coordinates: jax.Array) -> jax.Array:
        y = jnp.array([coordinates[0] + 1j * coordinates[1], coordinates[2]])
        f, q = model.solver_call(0.0, y, {"gain": 2.0})
        return jnp.concatenate((jnp.real(f), jnp.imag(f), jnp.real(q), jnp.imag(q)))

    x = jnp.array([1.0, 0.3, 0.5])
    np.testing.assert_array_equal(evaluate(plain, x), evaluate(declared, x))
    np.testing.assert_array_equal(jax.jacfwd(lambda v: evaluate(plain, v))(x), jax.jacfwd(lambda v: evaluate(declared, v))(x))


@pytest.mark.parametrize("decorator", [component, source])
@pytest.mark.parametrize("signals", [("unknown",), ("p", "p"), ["p"], (1,)])
def test_invalid_layout_fails_during_declaration(decorator: Callable[..., Any], signals: Any) -> None:
    def law(signals: Signals) -> PhysicsReturn:
        return {"p": signals.p}, {}

    with pytest.raises(ValueError, match="complex_signals"):
        decorator(ports=("p",), complex_signals=signals)(law)


def test_mixed_models_describe_fields_without_promoting_real_physical_states() -> None:
    assert Resistor.complex_signals == ()
    assert ThermoOpticPhaseShifter.complex_signals == ("p1", "p2", "a1", "a2")
    assert SemiconductorOpticalAmplifier.complex_signals == ("optical_in", "optical_out", "wave_optical_in", "wave_optical_out")
    assert "temperature" not in ThermoOpticPhaseShifter.complex_signals
    assert "h" not in SemiconductorOpticalAmplifier.complex_signals


def test_time_source_retains_layout_metadata() -> None:
    @source(ports={"p": complex})
    def timed(signals: Signals, t: float, gain: float = 1.0) -> PhysicsReturn:
        return {"p": signals.p - gain * t}, {}

    assert timed.complex_signals == ("p",)
    f, _ = timed.solver_call(2.0, jnp.array([3.0]), {"gain": 1.0})
    np.testing.assert_allclose(f, [1.0])


@pytest.mark.parametrize("decorator", [component, source])
def test_typed_order_aliases_and_explicit_all_real(decorator: Callable[..., Any]) -> None:
    def law(signals: Signals, t: float = 0.0) -> PhysicsReturn:
        del t
        return {"z": signals.z, "a": signals.a, "state": signals.state}, {}

    def static(signals: Signals) -> PhysicsReturn:
        return law(signals)

    model = decorator(
        ports=MappingProxyType({"z": complex, "a": float}),
        states={"state": complex},
        port_aliases={"z": "Z"},
    )(law if decorator is source else static)
    assert model.ports == ("z", "a")
    assert model.states == ("state",)
    assert model.complex_signals == ("z", "state")
    assert model._sanitized_to_raw_ports == {"z": ("Z",)}  # noqa: SLF001
    all_real = decorator(ports={"z": float, "a": float}, states={"state": float})(law if decorator is source else static)
    assert all_real.complex_signals == ()


@pytest.mark.parametrize(
    ("ports", "states", "layout", "message"),
    [
        ({"p": int}, (), None, "float or complex"),
        ({"p": "complex"}, (), None, "float or complex"),
        ({1: float}, (), None, "signal names"),
        (("p", "p"), (), None, "distinct"),
        ({"p": float}, {"p": complex}, None, "distinct"),
        ({"p": complex}, ("s",), None, "every nonempty"),
        (("p",), {"s": float}, None, "every nonempty"),
        ({"p": complex}, (), (), "conflicts"),
        ({"p": float}, (), ("p",), "conflicts"),
        ({"p": complex}, (), ("alias",), "declared ports/states"),
    ],
)
@pytest.mark.parametrize("decorator", [component, source])
def test_invalid_typed_declarations(ports: Any, states: Any, layout: Any, message: str, decorator: Callable[..., Any]) -> None:
    def law(signals: Signals) -> PhysicsReturn:
        del signals
        pytest.fail("declaration validation must not evaluate physics")

    with pytest.raises(ValueError, match=message):
        decorator(ports=ports, states=states, complex_signals=layout)(law)


def test_legacy_and_typed_layouts_have_no_implicit_precedence() -> None:
    def law(signals: Signals) -> PhysicsReturn:
        return {"p": signals.p}, {}

    assert component(ports=("p",))(law).complex_signals is None
    assert component(ports=("p",), complex_signals=())(law).complex_signals == ()
    assert component(ports={"p": complex}, complex_signals=("p",))(law).complex_signals == ("p",)
    assert component(ports={"p": complex}, states=("s",), complex_signals=("p",))(law).states == ("s",)


def test_mapping_declarations_are_snapshots_without_eager_physics() -> None:
    ports = {"p": complex}

    def law(signals: Signals) -> PhysicsReturn:
        del signals
        pytest.fail("declaration and construction must not evaluate physics")

    model = component(ports=ports)(law)
    ports["p"] = float
    ports["extra"] = complex
    model()
    assert model.ports == ("p",)
    assert model.complex_signals == ("p",)


def test_postponed_parameter_annotations_do_not_describe_signals() -> None:
    @component(ports={"p": float})
    def real(signals: "Signals", gain: "complex" = 1.0) -> PhysicsReturn:
        return {"p": gain * signals.p}, {}

    assert real.complex_signals == ()
    np.testing.assert_allclose(real(gain=2.0)(p=3.0)[0]["p"], 6.0)


def test_mixed_batched_fq_current_history_and_parameter_derivatives() -> None:
    def law(signals: Signals, gain: float = 2.0, tau: float = 0.5) -> PhysicsReturn:
        past = signals.at_delay(tau)
        wave = signals.wave
        return {
            "wave": gain * wave + 1j * jnp.conj(wave) + past.wave,
            "temperature": signals.temperature - jnp.abs(wave) ** 2 + gain * past.temperature,
        }, {"wave": tau * wave, "temperature": tau * signals.temperature}

    plain = component(ports=("wave",), states=("temperature",))(law)
    typed = component(ports={"wave": complex}, states={"temperature": float})(law)

    def evaluate(model: type[CircuitComponent], x: jax.Array, h: jax.Array, p: jax.Array) -> jax.Array:
        values = jnp.array([x[0] + 1j * x[1], x[2]])
        history = jnp.array([h[0] + 1j * h[1], h[2]])
        f, q = model.solver_call(0.0, values, {"gain": p[0], "tau": p[1]}, history)
        return jnp.concatenate((f.real, f.imag, q.real, q.imag))

    x = jnp.array([[1.0, 0.3, 0.5], [-0.4, 0.8, 1.2], [0.2, -0.5, 0.7]])
    h = x * 0.7
    p = jnp.array([[2.0, 0.5], [1.5, 0.2], [0.9, 0.4]])
    results = []
    for model in (plain, typed):
        fn = partial(evaluate, model)
        primal = jax.jit(jax.vmap(fn))(x, h, p)
        jacobians = jax.jit(jax.vmap(jax.jacfwd(fn, argnums=(0, 1, 2))))(x, h, p)
        results.append((primal, jacobians))
        np.testing.assert_allclose(model.delay_values({"gain": 2.0, "tau": 0.5}), [0.5])
    np.testing.assert_array_equal(results[0][0], results[1][0])
    for plain_jac, typed_jac in zip(results[0][1], results[1][1], strict=True):
        np.testing.assert_array_equal(plain_jac, typed_jac)
    # Each lane has complete local columns, including both wave quadratures.
    assert results[1][1][0].shape == (3, 8, 3)
    np.testing.assert_allclose(results[1][1][0][:, 1, 1], -2 * x[:, 1])
    np.testing.assert_allclose(results[1][1][1][:, 0, 0], 1.0)
    np.testing.assert_allclose(results[1][1][2][:, 4, 1], x[:, 0])


@pytest.mark.parametrize("transmission", [0.5, 1.0])
def test_unchanged_sax_callable_declares_sanitized_ports_and_wave_unknowns(transmission: float) -> None:
    def straight(amplitude: float = transmission) -> dict:
        return {("2", "1"): amplitude, ("1", "2"): amplitude}

    wrapped = sax_component(straight)
    assert wrapped.ports == ("p1", "p2")
    assert wrapped.states == (("wave_p1", "wave_p2") if transmission == 1.0 else ())
    assert wrapped.complex_signals == wrapped.ports + wrapped.states
    assert wrapped._raw_to_sanitized_ports == {"1": "p1", "2": "p2"}  # noqa: SLF001


@pytest.mark.parametrize("segments", [1, 3])
@pytest.mark.parametrize("tunable", [False, True])
def test_factory_layouts_follow_generated_unknowns(segments: int, *, tunable: bool) -> None:
    model = traveling_wave_laser(segments, tunable_mirrors=tunable)
    assert model.states[:3] == ("v_j", "i_left", "i_right")
    assert model.complex_signals is not None
    for j in range(segments):
        assert f"f{j}" in model.complex_signals
        assert f"b{j}" in model.complex_signals
        assert f"h{j}" not in model.complex_signals
    assert ("mirror_right" in model.complex_signals) == tunable
    grating = sampled_bragg_grating(segments + 2)
    assert grating.complex_signals is not None
    assert "temperature" not in grating.complex_signals
    assert f"f{segments + 1}" in grating.complex_signals


def test_complex_frequency_response_does_not_declare_complex_baseband_coordinates() -> None:
    @fdomain_component(ports=("p", "n"))
    def electrical(f: float, C: float = 1.0) -> jax.Array:
        y = 1j * 2 * jnp.pi * f * C
        return jnp.array([[y, -y], [-y, y]])

    assert electrical.complex_signals is None


def test_rational_factory_declares_its_complex_realization() -> None:
    ss = SimpleNamespace(A=np.array([-1.0]), B=np.ones((1, 1)), C=np.ones((1, 1)), D=np.eye(1), E=np.zeros((1, 1)))
    model = rational_component(ss)
    assert model.complex_signals == model.ports + model.states == ("p1", "x0")
