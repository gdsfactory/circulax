# Copyright 2026 Circulax authors
"""Qualification of stationary matrix sources without circuit/conversion lowering."""

import inspect
from types import SimpleNamespace
from unittest.mock import patch

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from circulax import FdomainSource, fdomain_component
from circulax.components import delay_line_fdomain, delay_line_scattering
from circulax.components.rational import rational_fdomain_component
from circulax.s_transforms import s_to_y


@pytest.mark.parametrize("f", [0.0, 1e6, -1e6, 3.7e10, -3.7e10])
@pytest.mark.parametrize(("length", "loss", "group"), [(100.0, 1.0, 4.0), (270.0, 23.0, 2.7), (0.0, 0.0, 4.0)])
def test_delay_complete_complex_physical_reference(f: float, length: float, loss: float, group: float) -> None:
    # Propagation over distance L: field attenuation from power dB, phase -omega L/v.
    distance_m = length * 1e-6
    transit_s = distance_m / (299792458.0 / group)
    amplitude = np.power(10.0, -loss * distance_m * 100.0 / 20.0)
    phase = np.cos(2 * np.pi * f * transit_s) - 1j * np.sin(2 * np.pi * f * transit_s)
    expected = np.array([[0, amplitude * phase], [amplitude * phase, 0]])
    with patch("circulax.components.photonic.s_to_y", side_effect=AssertionError("source converted")):
        actual = delay_line_fdomain.fdomain_source.evaluate(f, length, loss, group)
    np.testing.assert_allclose(actual, expected, rtol=2e-14, atol=2e-14)
    np.testing.assert_allclose(delay_line_scattering(-f, length, loss, group), np.conj(actual), atol=2e-14)


def test_delay_metadata_and_legacy_y() -> None:
    source = delay_line_fdomain.fdomain_source
    assert source.evaluate is delay_line_scattering
    assert source.ports == delay_line_fdomain.ports == ("p1", "p2")
    assert source.representation == "S"
    assert source.reference_impedance == 1.0
    assert source.normalization == "power_waves"
    assert source.frequency_unit == "Hz"
    assert source.frequency_semantics == "signed_signal"
    assert source.matrix_convention == "rows_output_columns_input"
    inst = delay_line_fdomain(length_um=240.0, loss_dB_cm=17.0, n_group=3.0)
    for f in (0.0, -7e9, 7e9):
        original_s = delay_line_scattering(f, 240.0, 17.0, 3.0)
        np.testing.assert_allclose(inst.solver_call(f, inst), s_to_y(original_s), rtol=1e-14)


@pytest.mark.parametrize(("f", "length", "loss"), [(0.0, 100.0, 0.0), (7e9, 0.0, 0.0), (7e9, 100.0, np.inf)])
def test_delay_ideal_and_zero_response(f: float, length: float, loss: float) -> None:
    source = delay_line_fdomain.fdomain_source
    result = source.evaluate(f, length, loss)
    expected = np.zeros((2, 2)) if np.isinf(loss) else np.array([[0, 1], [1, 0]])
    np.testing.assert_array_equal(result, expected)
    assert np.isfinite(result).all()
    # Infinite attenuation is a zero S response (matched absorber), not a short.


@pytest.mark.parametrize("reflection", [1.0, -1.0, 0.0])
def test_power_wave_open_short_and_match(reflection: float) -> None:
    # A one-port source can express an open, short and matched load directly.
    def scattering(f: float) -> jax.Array:  # noqa: ARG001 -- source frequency contract
        return jnp.array([[reflection]], dtype=jnp.complex128)

    source = FdomainSource(scattering, ("p",), "S", reference_impedance=50.0)
    incident = 0.7 + 0.3j
    outgoing = source.evaluate(0.0)[0, 0] * incident
    voltage = np.sqrt(50) * (incident + outgoing)
    current = (incident - outgoing) / np.sqrt(50)
    if reflection == 1:
        assert current == 0
    elif reflection == -1:
        assert voltage == 0
    else:
        np.testing.assert_allclose(voltage, 50 * current)
    assert np.isfinite([voltage, current]).all()


def _rc_source() -> SimpleNamespace:
    # Two distinct series RC branches to ground. Y = s*C/(1+s*R*C).
    # An upper triangular transformer of inputs gives unequal off-diagonals,
    # exercising row/column order independently of symmetric delay fixtures.
    resistance = np.array([43.0, 71.0])
    capacitance = np.array([2e-12, 0.7e-12])
    input_map = np.array([[1.0, 0.2], [-0.4, 1.0]])
    return SimpleNamespace(
        A=-1 / (resistance * capacitance),
        B=input_map,
        C=np.diag(-1 / (resistance**2 * capacitance)),
        D=np.diag(1 / resistance) @ input_map,
        E=np.array([[1e-14, -2e-14], [3e-14, 4e-14]]),
    )


def test_rational_source_arrays_and_independent_rc_reference() -> None:
    ss = _rc_source()
    comp = rational_fdomain_component(ss)
    source = comp.fdomain_source
    assert source.ports == ("p1", "p2")
    assert source.representation == "Y"
    assert source.reference_impedance is None
    assert source.normalization == "terminal_voltage_current"
    defaults = inspect.signature(source.evaluate).parameters
    inst = comp()
    for suffix in "ABCDE":
        key = f"ss_{suffix}"
        value = getattr(inst, key)
        np.testing.assert_array_equal(value, getattr(ss, suffix))
        np.testing.assert_array_equal(defaults[key].default, value)
        assert np.iscomplexobj(value)
    frequencies = np.array([-3e10, -1e9, 0, 1e9, 3e10])
    response = jax.jit(jax.vmap(source.evaluate))(jnp.asarray(frequencies))
    for f, actual in zip(frequencies, response, strict=True):
        s = 2j * np.pi * f
        branches = s * np.array([2e-12, 0.7e-12]) / (1 + s * np.array([43.0, 71.0]) * np.array([2e-12, 0.7e-12]))
        expected = np.diag(branches) @ ss.B + s * ss.E
        np.testing.assert_allclose(actual, expected, rtol=1e-13, atol=1e-16)
        np.testing.assert_allclose(comp.solver_call(f, inst), actual, atol=1e-16)
    np.testing.assert_allclose(response[::-1], np.conj(response), atol=1e-16)
    np.testing.assert_allclose(response[2], np.zeros((2, 2)), atol=1e-16)
    # Overrides stay array valued and affect both source and native evaluation.
    changed = comp(ss_D=inst.ss_D + 1j * np.eye(2))
    np.testing.assert_allclose(source.evaluate(1e9, ss_D=changed.ss_D), comp.solver_call(1e9, changed))


def test_arbitrary_complex_rational_is_preserved() -> None:
    ss = SimpleNamespace(
        A=np.array([-2 + 3j]), B=np.array([[1 - 2j]]), C=np.array([[4 + 1j]]), D=np.array([[0.2j]]), E=np.array([[0.03 - 0.01j]])
    )
    source = rational_fdomain_component(ss).fdomain_source
    for f in (-0.3, 0.0, 0.3):
        s = 2j * np.pi * f
        expected = (4 + 1j) * (1 - 2j) / (s + 2 - 3j) + 0.2j + s * (0.03 - 0.01j)
        np.testing.assert_allclose(source.evaluate(f), [[expected]], rtol=1e-14)
    assert not np.allclose(source.evaluate(-0.3), np.conj(source.evaluate(0.3)))


def test_empty_state_rational_open_and_array_shape_validation() -> None:
    ss = SimpleNamespace(A=np.empty(0), B=np.empty((0, 2)), C=np.empty((2, 0)), D=np.zeros((2, 2)), E=np.zeros((2, 2)))
    source = rational_fdomain_component(ss).fdomain_source
    for f in (0, -1e9, 1e9):
        np.testing.assert_array_equal(source.evaluate(f), np.zeros((2, 2)))
    ss.B = np.zeros((2, 1))
    with pytest.raises(ValueError, match="Expected A"):
        rational_fdomain_component(ss)


@pytest.mark.parametrize("z0", [None, 0, -1, 1 + 1e-12j, np.inf, np.nan])
def test_reject_ambiguous_scattering_reference(z0: complex | None) -> None:
    with pytest.raises(ValueError, match="positive real"):
        FdomainSource(delay_line_scattering, ("p1", "p2"), "S", z0)


def test_plain_admittance_component_retains_source_callable() -> None:
    def law(f: float, conductance: float = 0.02) -> jax.Array:
        return jnp.array([[conductance + 2j * jnp.pi * f * 1e-12]])

    comp = fdomain_component(ports=("p",))(law)
    assert comp.fdomain_source.evaluate is law
    assert comp.fdomain_source.representation == "Y"
    np.testing.assert_array_equal(comp.fdomain_source.evaluate(1e9), comp.solver_call(1e9, comp()))
