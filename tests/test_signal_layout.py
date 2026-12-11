"""Optional source-interchange layouts preserve native equations and derivatives."""

# Copyright 2026 Circulax authors

from collections.abc import Callable
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from circulax.components.base_component import CircuitComponent, PhysicsReturn, Signals, component, source
from circulax.components.electronic import Resistor
from circulax.components.laser_sections import ThermoOpticPhaseShifter
from circulax.components.soa import SemiconductorOpticalAmplifier


def test_representation_metadata_does_not_change_physics_or_jacobians() -> None:
    def law(signals: Signals, gain: float = 2.0) -> PhysicsReturn:
        return {"p": gain * signals.p + 1j * signals.state, "state": signals.state}, {"state": signals.state}

    plain = component(ports=("p",), states=("state",))(law)
    declared = component(ports=("p",), states=("state",), complex_signals=("p",))(law)
    assert plain.complex_signals == ()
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
    @source(ports=("p",), complex_signals=("p",))
    def timed(signals: Signals, t: float, gain: float = 1.0) -> PhysicsReturn:
        return {"p": signals.p - gain * t}, {}

    assert timed.complex_signals == ("p",)
    f, _ = timed.solver_call(2.0, jnp.array([3.0]), {"gain": 1.0})
    np.testing.assert_allclose(f, [1.0])
