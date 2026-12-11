"""circulax: A differentiable, JAX based circuit simulator."""

from circulax._version import __version__
from circulax.circuit import Circuit, compile_circuit
from circulax.compiler import compile_netlist
from circulax.components.electronic import TransmissionLine
from circulax.fdomain import FdomainSource as FdomainSource
from circulax.netlist import (
    Netlist as Netlist,
)
from circulax.netlist import (
    SaxNetlist as SaxNetlist,
)
from circulax.netlist import (
    build_net_map,
    build_net_map_kfnetlist,
    flatten_recursive_netlist,
    netlist,
    prune_unreachable_instances,
    sax_to_kfnetlist,
)
from circulax.s_transforms import fdomain_component, fdomain_model, sax_component
from circulax.small_signal import QuadratureDrive as QuadratureDrive
from circulax.small_signal import SmallSignalModel as SmallSignalModel
from circulax.small_signal import SmallSignalResponse as SmallSignalResponse
from circulax.solvers import analyze_circuit, setup_ac_sweep, setup_harmonic_balance, setup_transient
from circulax.testbench import attach_testbench
from circulax.utils import apply_global_params, update_group_params, update_params_dict

# Optional Verilog-A / OSDI support — available when bosdi is installed.
# Install via: pip install circulax[verilog-a]
try:
    from bosdi.circulax import osdi_component  # noqa: F401
except ImportError:
    pass
