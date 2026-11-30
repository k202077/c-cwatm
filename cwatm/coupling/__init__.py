"""C-CWatM's coupling layer.

The model imports what it needs from here and nothing else of the layer; only
`coupler_yac` imports `yac` and only `coupler_oasis` imports `pyoasis`.

Structure (YAC "Coupling Interface Design"):

* `coupler_base`, `coupler`, `coupler_yac`, `coupler_oasis`: the coupler
  module, an abstract wrapper of the coupling library, selected at run time
* `coupling`: the basic module (init, setup, finalise; component and grid)
* `partner_land`: the partner-specific module for the land surface model
"""

from cwatm.coupling.coupler import IMPLEMENTATIONS as COUPLERS
from cwatm.coupling.coupling import Coupling, CouplingConfig, Partners
from cwatm.coupling.grid import RegularGrid
from cwatm.coupling.partner_land import LandConfig, LandForcing

__all__ = ["COUPLERS", "Coupling", "CouplingConfig", "Partners",
           "RegularGrid", "LandConfig", "LandForcing"]
