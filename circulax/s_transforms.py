"""Utilities for converting between S-parameters.

Utilities for converting between S-parameter and admittance representations,
and for wrapping SAX model functions as circulax components.
"""

import functools
import inspect
from typing import Any

import jax
import jax.numpy as jnp
import sax
from sax import get_ports, sdense
from sax.saxtypes import try_into

from circulax.components.base_component import CircuitComponent, Signals, _extract_param, component
from circulax.fdomain import FdomainSource


def _unwrap(fn: callable) -> callable:
    """Return the innermost wrapped callable of a ``functools.partial`` chain."""
    while isinstance(fn, functools.partial):
        fn = fn.func
    return fn


def _sanitize_port(name: str) -> str:
    """Coerce a SAX port label into a valid Python identifier.

    ``base_component`` builds a namedtuple from the port tuple, so port names
    must be valid identifiers. SAX PDKs occasionally use numeric labels
    (e.g. ``'1'``, ``'2'``); those are prefixed with ``'p'``. Other
    non-identifier characters are replaced with ``'_'``. Already-valid names
    pass through unchanged.
    """
    s = str(name)
    if s.isidentifier():
        return s
    if s and s[0].isdigit():
        s = "p" + s
    s = "".join(c if c.isalnum() or c == "_" else "_" for c in s)
    if not s.isidentifier():
        s = "p_" + s
    return s


_WAVE_STAMP_CONDITIONING_THRESHOLD = 0.02
_WAVE_STAMP_TRANSMISSION_THRESHOLD = 0.999


def _needs_wave_stamp(
    s_matrix: jax.Array,
    conditioning_threshold: float = _WAVE_STAMP_CONDITIONING_THRESHOLD,
    transmission_threshold: float = _WAVE_STAMP_TRANSMISSION_THRESHOLD,
) -> bool:
    """Return True if this S-matrix is a candidate for `s_to_y`'s (I+S)^-1 going ill-conditioned.

    Two independent, phase-invariant checks on the dry-run S-matrix; either
    is sufficient to flag the component. Both thresholds are deliberately
    tight — tripped only by matrices that are genuinely (at, or extremely
    close to) singular, e.g. ideal/lossless models, not merely "somewhat
    ill-conditioned" real components with finite loss:

    1. **Structural**: smallest singular value of ``(I + S)`` below
       ``conditioning_threshold``. This is the quantity that actually governs
       ``s_to_y``'s conditioning (``Y = (I-S)(I+S)^-1``) — it catches a
       near-degenerate *combination* of couplings even when no single
       S-matrix entry is close to unity magnitude (e.g. an ideal, lossless
       N-port splitter has ``sv_min(I+S) = 0`` exactly). A realistically lossy
       instance of the same topology (e.g. ``sax.models.mmi1x2`` at 0.3 dB
       loss, ``sv_min ~ 0.034``) sits above this threshold and stays on the
       cheaper ``s_to_y`` path.
    2. **Propagation/phase-rotation risk**: any single transmission magnitude
       above ``transmission_threshold``. Loss varies smoothly with a model's
       swept parameter (wavelength, length, ...), but phase from a
       ``exp(i*beta*length)``-type term does not — it can rotate through a
       full cycle for a tiny parameter change. So a *currently*
       well-conditioned propagation path can still cross the ``(I+S)``
       singularity at another wavelength/length/tuning value if its
       transmission magnitude is genuinely ~1 (e.g. a lossless
       ``sax.models.straight`` at its default). Magnitude is ~invariant to
       that phase, so checking it here is a reliable, sample-free proxy —
       cheaper and more robust than sampling the sweep directly, which can
       straddle a narrow near-singular dip and miss it.

    Components that trip either check are stamped with reflection-free wave
    variables instead (see ``sax_component``) so no matrix inverse is ever
    taken for them.
    """
    n = s_matrix.shape[-1]
    if n < 2:
        return False
    eye = jnp.eye(n, dtype=jnp.complex128)
    m = eye + s_matrix.astype(jnp.complex128)
    sv_min = jnp.min(jnp.linalg.svd(m, compute_uv=False))
    off_diag = jnp.abs(s_matrix)[~jnp.eye(n, dtype=bool)]
    max_transmission = jnp.max(off_diag)
    return bool(sv_min < conditioning_threshold) or bool(max_transmission > transmission_threshold)


@jax.jit
def s_to_y(S: jax.Array, z0: complex = 1.0 + 1e-12j) -> jax.Array:
    """Convert an S-parameter matrix to an admittance (Y) matrix.

    Kurokawa power-wave form: ``Y = (I - S) (z0 S + z0* I)^-1``. Reduces to
    ``(1/z0) (I - S) (I + S)^-1`` for real ``z0``. A small ``Im(z0)`` keeps
    the inverse well-conditioned when ``S`` has eigenvalues at -1 (e.g. an
    ideal lossless symmetric splitter).
    """
    n = S.shape[-1]
    eye = jnp.eye(n, dtype=jnp.complex128)
    Sc = S.astype(jnp.complex128)
    z0c = jnp.asarray(z0, dtype=jnp.complex128)
    if n == 2:
        # Two-port models can export to StableHLO/IREE without a host LAPACK
        # custom call. Preserve the Kurokawa normalization, including complex z0.
        a, b = z0c * Sc[..., 0, 0] + jnp.conj(z0c), z0c * Sc[..., 0, 1]
        c, d = z0c * Sc[..., 1, 0], z0c * Sc[..., 1, 1] + jnp.conj(z0c)
        det = a * d - b * c
        n00, n01 = 1 - Sc[..., 0, 0], -Sc[..., 0, 1]
        n10, n11 = -Sc[..., 1, 0], 1 - Sc[..., 1, 1]
        return jnp.stack((
            jnp.stack(((n00 * d - n01 * c) / det, (-n00 * b + n01 * a) / det), axis=-1),
            jnp.stack(((n10 * d - n11 * c) / det, (-n10 * b + n11 * a) / det), axis=-1),
        ), axis=-2)
    M = z0c * Sc + jnp.conj(z0c) * eye
    return jnp.linalg.solve(M.swapaxes(-1, -2), (eye - Sc).swapaxes(-1, -2)).swapaxes(-1, -2)


@jax.jit
def y_to_s(Y: jax.Array, z0: complex = 1.0 + 1e-12j) -> jax.Array:
    """Convert an admittance (Y) matrix to an S-parameter matrix.

    Exact inverse of :func:`s_to_y`: ``S = (I - z0 Y) (I + z0* Y)^-1``.
    Reduces to ``(I - z0 Y) (I + z0 Y)^-1`` for real ``z0``. ``(I + z0* Y)``
    and ``(I - z0 Y)`` are both polynomials in ``Y`` and so commute, making
    this well-defined regardless of multiplication order.
    """
    n = Y.shape[-1]
    eye = jnp.eye(n, dtype=jnp.complex128)
    Yc = Y.astype(jnp.complex128)
    z0c = jnp.asarray(z0, dtype=jnp.complex128)
    M = eye + jnp.conj(z0c) * Yc
    return jnp.linalg.solve(M.swapaxes(-1, -2), (eye - z0c * Yc).swapaxes(-1, -2)).swapaxes(-1, -2)


def fdomain_model(fn: callable, *, ports: tuple[str, ...], z0: complex = 1.0 + 1e-12j) -> callable:
    """Adapt a frequency-domain admittance function into a SAX-shaped S-parameter model.

    Bridges :func:`fdomain_component`-style physics (``fn(f, **params) ->
    Y-matrix``) into an ordinary SAX model function (``(**params) ->
    sax.SDict``) via :func:`y_to_s`. The result is meant to be passed to
    :func:`sax_component`, e.g.::

        @sax_component
        def my_rf_model(f=1e9, R0=50.0): ...  # returns a Y-matrix


        RfComp = sax_component(fdomain_model(my_rf_model, ports=("p1", "p2")))

    Once wrapped this way, the resulting component's frequency argument
    becomes an ordinary settable parameter (like ``wl`` on a photonic SAX
    model) rather than the circuit-level AC-sweep frequency: it is evaluated
    once per compile/param-update, not re-evaluated per point in a
    :meth:`~circulax.circuit.Circuit.sp` sweep. This makes it usable in the
    all-SAX, source-free :meth:`~circulax.circuit.Circuit.dc` S-parameter
    path (where the frequency becomes a batchable parameter, e.g.
    ``circuit.dc(f=jnp.linspace(...))``), but it is **not** a drop-in
    replacement for ``@fdomain_component`` inside a circuit that also has
    reactive elements (capacitors/inductors) or sources: there, the
    component's own frequency dependence is frozen at whatever value its
    parameter was last set to, decoupled from the ``freqs`` sweep argument
    driving the rest of the circuit. To explicitly restore live sweep
    semantics, wrap it as ``sax_component(fdomain_model(...),
    frequency_param="f")``; that creates a frequency-domain Circulax
    component and is consequently no longer eligible for SAX-circuit export.

    Note:
        Compiling the result with ``is_complex=True`` may emit a spurious
        "uses non-holomorphic operations: conj" warning from
        :func:`~circulax.circuit.compile_circuit`. This is a known false
        positive: ``s_to_y``/``y_to_s`` are individually ``jax.jit``-ed, so
        their default ``z0`` argument is traced as an abstract value inside
        that nested call, which trips the checker's literal-vs-traced
        heuristic. It does not indicate an actual bug — ``fn`` never
        receives port signals (only ``f`` and parameters), so its
        contribution is provably linear in the port voltages regardless.

    Args:
        fn: Admittance function with signature ``fn(f, **params) ->
            Y-matrix``, matching :func:`fdomain_component`'s contract (``f``
            first, every other parameter with a default).
        ports: Ordered tuple of port names, matching the shape of ``fn``'s
            returned Y-matrix.
        z0: Reference impedance used for the Y-to-S conversion. Defaults to
            SAX's own convention so the wrapped model composes correctly
            with other SAX models under :func:`sax_component`.

    Returns:
        A callable with the same signature as ``fn`` that returns a
        ``sax.SDict`` instead of a Y-matrix.

    Raises:
        TypeError: If ``fn``'s signature doesn't start with ``f`` or any
            other parameter lacks a default.

    """
    sig = inspect.signature(fn)
    params_list = list(sig.parameters.values())
    if not params_list or params_list[0].name != "f":
        msg = f"fdomain_model function '{fn.__name__}' must have 'f' as its first argument."
        raise TypeError(msg)
    for p in params_list[1:]:
        if p.default is inspect.Parameter.empty:
            msg = f"Parameter '{p.name}' in '{fn.__name__}' must have a default value."
            raise TypeError(msg)

    f_name = params_list[0].name

    def sax_model(*args, **kwargs) -> dict:  # noqa: ANN002, ANN003
        bound = sig.bind(*args, **kwargs)
        bound.apply_defaults()
        arguments = dict(bound.arguments)
        f = arguments.pop(f_name)
        Y = fn(f, **arguments)
        S = y_to_s(Y, z0=z0)
        return {(a, b): S[i, j] for i, a in enumerate(ports) for j, b in enumerate(ports)}

    sax_model.__name__ = fn.__name__
    sax_model.__doc__ = fn.__doc__
    sax_model.__signature__ = sig
    # Keep enough provenance for ``sax_component(..., frequency_param="f")``
    # to recover the original admittance function.  This is deliberately
    # private metadata: without the explicit ``frequency_param`` opt-in the
    # returned callable remains a completely ordinary SAX model.
    sax_model._fdomain_admittance = fn
    sax_model._fdomain_ports = ports
    sax_model._fdomain_frequency_param = f_name
    return sax_model


def sax_component(
    fn: callable,
    *,
    name: str | None = None,
    frequency_param: str | None = None,
) -> callable:
    """Decorator to convert a SAX model function into a circulax component.

    Inspects ``fn`` at decoration time to discover its port interface via a
    dry run, then wraps its S-matrix output in an admittance-based physics
    function compatible with the circulax nodal solver.

    The conversion proceeds in three stages:

    1. **Discovery** — ``fn`` is called once with its default (or dummy)
       parameter values and :func:`sax.get_ports` extracts the sorted port
       names from the resulting S-parameter dict. The same dry-run matrix is
       checked via :func:`_needs_wave_stamp` to decide, once per wrapped
       model, which physics stamp this component type gets.
    2. **Physics wrapper** — a closure is built that calls ``fn`` at runtime
       and converts the S-dict to a dense matrix via :func:`sax.sdense`.
       Components that passed the dry-run conditioning check use
       :func:`s_to_y` directly and return ``I = Y @ V``. Components flagged
       as near-lossless instead get one auxiliary "incident wave" state per
       port (``wave_<port>``) and are stamped with ``b = S @ a``,
       ``I = a - b``, ``a + b - V = 0`` — algebraically equivalent to the
       Y-matrix form (for z0=1, solving the constraint recovers
       ``I = (I-S)(I+S)^-1 V``) but never inverts ``S`` directly, so the
       ill-conditioning is resolved by the global sparse solve instead of a
       local matrix inverse.
    3. **Component registration** — the wrapper is passed to
       :func:`~circulax.components.base_component.component` with the
       discovered ports (and, for wave-stamped components, the auxiliary
       states), producing a :class:`~circulax.components.base_component.CircuitComponent`
       subclass.

    ``fn`` may be a plain function or a :class:`functools.partial` wrapping
    one (SAX PDKs typically use partials to bind fab-specific defaults).
    Partials are unwrapped to the innermost callable for ``__name__`` /
    ``__doc__`` recovery; :func:`inspect.signature` handles the parameter
    reduction.

    Args:
        fn: A SAX model function whose keyword arguments are scalar
            parameters and whose return value is a SAX S-parameter dict.
            All parameters must have defaults, or will be substituted with
            ``1.0`` during the dry run.
        name: Optional override for the resulting class name. Useful when
            wrapping :class:`functools.partial` objects where several
            partials share the same underlying ``__name__`` — e.g.
            ``{key: sax_component(val, name=key) for key, val in pdk.items()}``.
        frequency_param: Optional SAX parameter that is driven by
            :meth:`~circulax.circuit.Circuit.sp`'s frequency at every sweep
            point. This creates a Circulax frequency-domain component rather
            than a normal static SAX wrapper, so it cannot be exported via
            :meth:`~circulax.circuit.Circuit.to_sax_circuit`. Use this for an
            explicit round trip such as
            ``sax_component(fdomain_model(y_fn, ports=("p1", "p2")),
            frequency_param="f")``. For models made by
            :func:`fdomain_model`, the original Y function is recovered
            directly; arbitrary SAX models are converted from S to Y at each
            sweep point.

    Returns:
        A :class:`~circulax.components.base_component.CircuitComponent`
        subclass named after ``name`` (if given) else after the unwrapped
        function.

    Raises:
        RuntimeError: If the dry run fails for any reason.

    """
    if frequency_param is not None:
        return _build_frequency_sax_component(fn, frequency_param=frequency_param, name=name)

    sig = inspect.signature(fn)
    base_fn = _unwrap(fn)
    cls_name = name if name is not None else getattr(base_fn, "__name__", "SaxComponent")
    defaults = {
        param.name: param.default if param.default is not inspect.Parameter.empty else 1.0 for param in sig.parameters.values()
    }

    try:
        dummy_s_dict = fn(**defaults)
        detected_ports = get_ports(dummy_s_dict)
        dummy_s_matrix, _ = sdense(dummy_s_dict)
    except Exception as exc:
        msg = f"Failed to dry-run SAX component '{cls_name}': {exc}"
        raise RuntimeError(msg) from exc

    use_wave_stamp = _needs_wave_stamp(dummy_s_matrix)

    # Component variables use attribute access, which requires every port
    # name to be a valid Python identifier. Some SAX PDKs label
    # ports numerically ('1', '2'); coerce those to identifiers while keeping
    # the index ordering.
    raw_to_sanitized = {str(p): _sanitize_port(p) for p in detected_ports}
    sanitized_to_raw: dict[str, list[str]] = {}
    for raw, sanitized in raw_to_sanitized.items():
        sanitized_to_raw.setdefault(sanitized, []).append(raw)
    port_names = tuple(raw_to_sanitized[str(p)] for p in detected_ports)
    aux_state_names = tuple(f"wave_{p}" for p in port_names) if use_wave_stamp else ()

    def physics_wrapper(signals: Signals, **kwargs) -> tuple[dict, dict]:  # noqa: ANN003
        s_dict = fn(**kwargs)
        # `sdense` returns the S-matrix *and* a port_map keyed in dict-insertion
        # order (dict[raw_port, matrix_row_index]). `get_ports` returns ports
        # sorted alphabetically — the two can differ (e.g. an MMI2x2 SDict
        # built {(o1,o1):…,(o3,o3):…,(o4,o4):…,(o2,o2):…}). We must use the
        # port_map to line up v_vec with the rows/cols of the matrix; using the
        # sorted order silently scrambles coupling between non-adjacent rows.
        s_matrix, port_map = sdense(s_dict)
        matrix_order = sorted(port_map, key=port_map.get)  # raw names, matrix-row order
        sanitized_in_order = [_sanitize_port(p) for p in matrix_order]
        v_vec = jnp.array([getattr(signals, p) for p in sanitized_in_order], dtype=jnp.complex128)

        if use_wave_stamp:
            a_vec = jnp.array([getattr(signals, f"wave_{p}") for p in sanitized_in_order], dtype=jnp.complex128)
            b_vec = s_matrix.astype(jnp.complex128) @ a_vec
            i_vec = a_vec - b_vec
            constraints = a_vec + b_vec - v_vec
            f_dict = {p: i_vec[k] for k, p in enumerate(sanitized_in_order)}
            f_dict.update({f"wave_{p}": constraints[k] for k, p in enumerate(sanitized_in_order)})
            return f_dict, {}

        y_matrix = s_to_y(s_matrix)
        i_vec = y_matrix @ v_vec
        return {p: i_vec[k] for k, p in enumerate(sanitized_in_order)}, {}

    physics_wrapper.__name__ = cls_name
    physics_wrapper.__doc__ = getattr(base_fn, "__doc__", None)

    # Synthesise a signature that base_component._build_component can consume:
    # it must begin with the reserved ``signals`` arg and expose every SAX
    # parameter as a keyword-only entry with a default. The wrapper's runtime
    # body still accepts them via **kwargs.
    _sax_params = [
        inspect.Parameter(
            p.name,
            inspect.Parameter.KEYWORD_ONLY,
            default=defaults[p.name],
            annotation=p.annotation if p.annotation is not inspect.Parameter.empty else inspect.Parameter.empty,
        )
        for p in sig.parameters.values()
    ]
    physics_wrapper.__signature__ = inspect.Signature(
        parameters=[
            inspect.Parameter("signals", inspect.Parameter.POSITIONAL_OR_KEYWORD),
            *_sax_params,
        ]
    )

    cls = component(ports=port_names, states=aux_state_names, holomorphic=True)(physics_wrapper)
    cls._is_sax_wrapped = True
    cls._raw_to_sanitized_ports = raw_to_sanitized
    cls._sanitized_to_raw_ports = {sanitized: tuple(raws) for sanitized, raws in sanitized_to_raw.items()}
    return cls


def _build_fdomain_component(
    fn: callable,
    ports: tuple[str, ...],
) -> type[CircuitComponent]:
    """Compile a frequency-domain admittance function into a :class:`CircuitComponent` subclass.

    The decorated function must have signature ``fn(f, **params) -> jnp.ndarray`` where
    the return value is a Y-matrix of shape ``(n_ports, n_ports)``.

    Args:
        fn: Admittance function.  First argument must be ``f`` (frequency in Hz);
            subsequent keyword arguments are scalar parameters with defaults.
        ports: Ordered tuple of port names matching the netlist connections.

    Returns:
        A new :class:`CircuitComponent` subclass named after ``fn`` with
        ``_is_fdomain = True``.

    Raises:
        TypeError: If the signature is invalid, a parameter lacks a default, or
            the dry-run with ``f=0`` raises an exception.

    """
    sig = inspect.signature(fn)
    params_list = list(sig.parameters.values())

    if not params_list or params_list[0].name != "f":
        msg = f"fdomain_component function '{fn.__name__}' must have 'f' as its first argument."
        raise TypeError(msg)

    param_specs = params_list[1:]  # everything after 'f'
    for p in param_specs:
        if p.default is inspect.Parameter.empty:
            msg = f"Parameter '{p.name}' in '{fn.__name__}' must have a default value."
            raise TypeError(msg)

    _defaults = {p.name: p.default for p in param_specs}
    _param_names = tuple(p.name for p in param_specs)

    try:
        fn(0.0, **_defaults)
    except Exception as exc:
        raise TypeError(f"fdomain_component dry-run failed for '{fn.__name__}': {exc}") from exc

    _user_fn = fn

    def _fast_physics(f: float, args: Any) -> jnp.ndarray:
        """Evaluate admittance matrix at frequency *f*.

        Args:
            f: Frequency in Hz.
            args: Parameter container (Equinox module or dict) for this instance.

        Returns:
            Y-matrix of shape ``(n_ports, n_ports)``, dtype ``complex128``.

        """
        kw = {name: _extract_param(args, name) for name in _param_names}
        return _user_fn(f, **kw)

    annotations = {p.name: (p.annotation if p.annotation is not inspect.Parameter.empty else Any) for p in param_specs}

    namespace: dict[str, Any] = {
        "__annotations__": annotations,
        "ports": ports,
        "states": (),
        "_is_fdomain": True,
        "_uses_time": False,
        "fdomain_source": FdomainSource(fn, ports, "Y"),
        "_fast_physics": staticmethod(_fast_physics),
        **_defaults,
    }

    @classmethod  # type: ignore[misc]
    def solver_call(cls, f: float, args: Any) -> jnp.ndarray:  # noqa: ANN001
        """Evaluate admittance matrix at frequency *f* (solver entry point).

        Args:
            f: Frequency in Hz.
            args: Parameter container for this instance.

        Returns:
            Y-matrix of shape ``(n_ports, n_ports)``.

        """
        return cls._fast_physics(f, args)

    namespace["solver_call"] = solver_call

    cls = type(fn.__name__, (CircuitComponent,), namespace)
    cls.__doc__ = fn.__doc__
    return cls


def fdomain_component(ports: tuple[str, ...]) -> Any:
    """Decorator for frequency-domain (admittance) circuit components.

    Compiles the decorated admittance function into a
    :class:`~circulax.components.base_component.CircuitComponent` subclass
    that is evaluated in the frequency domain rather than the time domain.
    The component:

    - **DC analysis** — evaluated at ``f = 0`` Hz (e.g. skin-effect reduces to
      ``R₀`` at DC).
    - **Harmonic Balance** — evaluated at each harmonic frequency ``k · f₀``,
      contributing ``Y(k · f₀) @ V_k`` directly to the frequency-domain residual.
    - **Transient simulation** — raises :exc:`RuntimeError` at setup time
      (time-domain convolution not supported).

    The decorated function must accept ``f`` as its first positional argument
    (frequency in Hz) followed by any number of keyword parameters with defaults.
    It must return a square Y-matrix of shape ``(n_ports, n_ports)`` with
    ``dtype=complex128``. The original callable, ordered ports and Y convention
    are retained publicly as ``cls.fdomain_source`` (a :class:`circulax.FdomainSource`).

    Complex-mode small-signal analysis evaluates both positive and negative
    frequencies to preserve temporal phase independently of field rotation.
    Real electrical models must obey ``Y(-f) = conj(Y(f))``; a static complex
    optical coupling retains the same complex value at either frequency.

    Args:
        ports: Ordered tuple of port names matching the netlist connection keys.

    Returns:
        A decorator that accepts an admittance function and returns a
        :class:`~circulax.components.base_component.CircuitComponent` subclass.

    Example::

        @fdomain_component(ports=("p1", "p2"))
        def SkinEffectResistor(f: float, R0: float = 1.0, a: float = 0.1):
            \"\"\"Z(f) = R0 + a * sqrt(|f|)\"\"\"
            Z = R0 + a * jnp.sqrt(jnp.abs(f) + 1e-30)
            Y = 1.0 / Z
            return jnp.array([[Y, -Y], [-Y, Y]], dtype=jnp.complex128)

    """
    return lambda fn: _build_fdomain_component(fn, ports)


def _build_frequency_sax_component(
    fn: callable,
    *,
    frequency_param: str,
    name: str | None,
) -> type[CircuitComponent]:
    """Build the explicit, sweep-frequency-driven form of a SAX model.

    This is intentionally separate from the usual :func:`sax_component`
    path.  A SAX parameter has no intrinsic connection to the Circulax AC
    sweep, so only the caller's ``frequency_param=...`` opt-in permits that
    connection.
    """
    sig = inspect.signature(fn)
    params = list(sig.parameters.values())
    by_name = {param.name: param for param in params}
    if frequency_param not in by_name:
        msg = f"SAX model '{getattr(fn, '__name__', 'SaxComponent')}' has no parameter '{frequency_param}'."
        raise TypeError(msg)

    base_fn = _unwrap(fn)
    cls_name = name if name is not None else getattr(base_fn, "__name__", "SaxComponent")

    # fdomain_model preserves its source function as private provenance.  In
    # this common route, use it directly instead of numerically undoing its
    # Y -> S conversion at every sweep point.
    source_fn = getattr(fn, "_fdomain_admittance", None)
    source_frequency = getattr(fn, "_fdomain_frequency_param", None)
    if source_fn is not None and source_frequency == frequency_param:
        cls = _build_fdomain_component(source_fn, getattr(fn, "_fdomain_ports"))
        cls.__name__ = cls_name
        cls.__qualname__ = cls_name
        return cls

    defaults = {
        param.name: param.default if param.default is not inspect.Parameter.empty else 1.0
        for param in params
        if param.name != frequency_param
    }
    try:
        initial_kwargs = {**defaults, frequency_param: by_name[frequency_param].default}
        dummy_s_dict = fn(**initial_kwargs)
        detected_ports = get_ports(dummy_s_dict)
    except Exception as exc:
        msg = f"Failed to dry-run frequency-driven SAX component '{cls_name}': {exc}"
        raise RuntimeError(msg) from exc

    def sax_admittance(f: float, **kwargs: Any) -> jax.Array:
        s_dict = fn(**{**kwargs, frequency_param: f})
        s_matrix, _ = sdense(s_dict)
        return s_to_y(s_matrix)

    sax_admittance.__name__ = cls_name
    sax_admittance.__doc__ = getattr(base_fn, "__doc__", None)
    sax_admittance.__signature__ = inspect.Signature(
        parameters=[
            inspect.Parameter("f", inspect.Parameter.POSITIONAL_OR_KEYWORD),
            *[
                inspect.Parameter(
                    param.name,
                    inspect.Parameter.KEYWORD_ONLY,
                    default=defaults[param.name],
                    annotation=param.annotation if param.annotation is not inspect.Parameter.empty else inspect.Parameter.empty,
                )
                for param in params
                if param.name != frequency_param
            ],
        ]
    )
    return _build_fdomain_component(sax_admittance, tuple(_sanitize_port(port) for port in detected_ports))


# ---------------------------------------------------------------------------
# SAX model auto-detection (for compile_netlist)
# ---------------------------------------------------------------------------

# Annotated SAX return types that a model function may declare. All three
# single-mode S-matrix containers are supported because SAX PDKs use all of
# them, and `sax_component` wraps any of them via :func:`sax.sdense`.
_SAX_RETURN_TYPES: tuple = (sax.SDict, sax.SDense, sax.SCoo, sax.SType)
_SAX_RETURN_NAMES: frozenset = frozenset({"SDict", "SDense", "SCoo", "SType"})


def _is_sax_model(obj: Any) -> bool:
    """Return True if ``obj`` is a plain SAX model function.

    Two-layered check:

    1. **SAX structural validator** — ``sax.saxtypes.try_into[sax.Model](obj)``
       applies SAX's own Pydantic-based `val_model` (callable, no positional-only
       / `*args` / `**kwargs`, every parameter has a default, not a model
       factory). Delegating to SAX means we match its canonical conventions and
       inherit any future tightening automatically.
    2. **Return annotation check** — the raw return annotation must be one of
       :data:`sax.SDict`, :data:`sax.SDense`, :data:`sax.SCoo`, or
       :data:`sax.SType`. SAX's own validator does not enforce this at runtime,
       so we do it here to keep the auto-wrap pathway strict. Both PEP 563
       string annotations and evaluated TypeAlias objects are handled.

    Classes are rejected up-front so :class:`CircuitComponent` subclasses (and
    any user-authored classes) never match and fall through to the direct-use
    branch in :func:`_normalize_model`.
    """
    if inspect.isclass(obj):
        return False
    if try_into[sax.Model](obj) is None:
        return False
    try:
        ann = inspect.signature(obj).return_annotation
    except (TypeError, ValueError):
        return False
    if ann is inspect.Signature.empty:
        return False
    # PEP 563 / `from __future__ import annotations` — compare by last name.
    # JAX's `pjit` wrapper preserves the string form (e.g. ``'sax.SDict'``).
    if isinstance(ann, str):
        return ann.split(".")[-1] in _SAX_RETURN_NAMES
    # Evaluated form: compare identity against the SAX TypeAlias exports.
    # `get_type_hints` resolves aliases to their structural form and breaks
    # identity comparison, so we intentionally skip it here.
    return any(ann is t for t in _SAX_RETURN_TYPES)


def _normalize_model(obj: Any, *, name: str) -> type[CircuitComponent]:
    """Return a :class:`CircuitComponent` class for the given netlist model entry.

    * If ``obj`` is already a :class:`CircuitComponent` subclass, it is returned unchanged.
    * If ``obj`` is a SAX model function (see :func:`_is_sax_model`), it is wrapped
      via :func:`sax_component` and the resulting subclass is returned.
    * Otherwise, a :class:`TypeError` is raised with a clear message.

    Called by :func:`circulax.compiler.compile_netlist` to auto-wrap raw SAX
    model functions so they can be passed directly in the netlist ``models`` dict.
    """
    if inspect.isclass(obj) and issubclass(obj, CircuitComponent):
        return obj
    if _is_sax_model(obj):
        return sax_component(obj, name=name)
    raise TypeError(
        f"Model {name!r} must be a CircuitComponent subclass or a SAX model "
        f"function (callable with all-defaulted parameters and a "
        f"`-> sax.SDict | sax.SDense | sax.SCoo | sax.SType` return annotation). "
        f"Got {type(obj).__name__}: {obj!r}"
    )
