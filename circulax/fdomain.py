# Copyright 2026 Circulax authors
"""Source-level descriptions of stationary frequency-domain matrix laws."""

from collections.abc import Callable
from dataclasses import dataclass
from typing import ClassVar, Literal

import jax
import numpy as np


@dataclass(frozen=True)
class FdomainSource:
    """A matrix law and its coordinates, independent of circuit execution.

    ``evaluate(f, **parameters)`` returns one complex matrix. ``f`` is signed
    signal frequency in Hz, never an optical carrier. For Y, ``I = Y @ V``
    with currents into the device. For S, ``b = S @ a`` with incident ``a``
    and outgoing ``b``. Rows are outputs, columns inputs, both in ``ports``
    order. S uses a common real positive reference Z and power waves
    ``a = (V + Z*I)/(2*sqrt(Z))``, ``b = (V - Z*I)/(2*sqrt(Z))``.

    This descriptor does not convert representations, enforce real-signal
    symmetry, or define a circuit provider. Parameters remain those of the
    callable, including array-valued defaults.
    """

    evaluate: Callable[..., jax.Array]
    ports: tuple[str, ...]
    representation: Literal["S", "Y"]
    reference_impedance: float | None = None

    frequency_unit: ClassVar[str] = "Hz"
    frequency_semantics: ClassVar[str] = "signed_signal"
    matrix_convention: ClassVar[str] = "rows_output_columns_input"

    def __post_init__(self) -> None:
        """Reject ambiguous port layouts and scattering normalizations."""
        if (
            not isinstance(self.ports, tuple)
            or not self.ports
            or any(not isinstance(p, str) or not p for p in self.ports)
            or len(set(self.ports)) != len(self.ports)
        ):
            msg = "ports must be a nonempty tuple of distinct nonempty names"
            raise ValueError(msg)
        if self.representation not in ("S", "Y"):
            msg = "representation must be S or Y"
            raise ValueError(msg)
        if self.representation == "S":
            z = self.reference_impedance
            if z is None or not np.isrealobj(z) or not np.isfinite(z) or z <= 0:
                msg = "S sources require a finite positive real reference impedance"
                raise ValueError(msg)
        elif self.reference_impedance is not None:
            msg = "Y sources have no reference impedance"
            raise ValueError(msg)

    @property
    def normalization(self) -> str:
        """Return the declared wave or terminal normalization."""
        return "power_waves" if self.representation == "S" else "terminal_voltage_current"
