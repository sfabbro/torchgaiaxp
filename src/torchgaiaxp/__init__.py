"""torchgaiaxp: Gaia XP spectra in torch -- continuous, batched, on any device.

Calibrate, convert and generate synthetic photometry from Gaia DR3 or DR4.
Simulate DR4 coefficients from sampled energy flux and model DR4 transits with
instrument calibration libraries. TorchGaiaXP also provides Cholesky tools,
pseudo-wavelength conversions, and continuous-spectrum algebra.
"""

from ._assets import available_releases, register_release
from .api import calibrate, convert, generate, get_required_columns
from .archive import fetch_adql, fetch_source_ids
from .cholesky import chi2, inverse_covariance, inverse_square_root_covariance
from .continuous import Constant, Continuous, Evaluation, Function, Sampled
from .design import XPDesign
from .dispersion import pwl_range, pwl_to_wl, wl_range, wl_to_pwl
from .epoch import (
    CalibrationLibrary,
    EpochSpectra,
    EpochSpectrum,
    XPEpochSpectra,
    decode_transit_id,
    evaluate_aij,
    evaluate_design,
    load_calibration_libraries,
    load_epoch_spectra,
    load_epoch_spectra_from_avro,
)
from .photometry import (
    apply_colour_equation,
    apply_error_correction,
    load_additional_systems,
    remove_additional_systems,
    systems,
)
from .plotter import plot_spectra
from .simulator import simulate, simulate_spectra
from .spectrum import XPSpectra, pack_correlations, unpack_correlations

__version__ = "0.4.0"

__all__ = [
    "CalibrationLibrary",
    "Constant",
    "Continuous",
    "EpochSpectra",
    "EpochSpectrum",
    "Evaluation",
    "Function",
    "Sampled",
    "XPDesign",
    "XPEpochSpectra",
    "XPSpectra",
    "apply_colour_equation",
    "apply_error_correction",
    "available_releases",
    "calibrate",
    "chi2",
    "convert",
    "decode_transit_id",
    "evaluate_aij",
    "evaluate_design",
    "fetch_adql",
    "fetch_source_ids",
    "generate",
    "get_required_columns",
    "inverse_covariance",
    "inverse_square_root_covariance",
    "load_additional_systems",
    "load_calibration_libraries",
    "load_epoch_spectra",
    "load_epoch_spectra_from_avro",
    "pack_correlations",
    "plot_spectra",
    "pwl_range",
    "pwl_to_wl",
    "register_release",
    "remove_additional_systems",
    "simulate",
    "simulate_spectra",
    "systems",
    "unpack_correlations",
    "wl_range",
    "wl_to_pwl",
]
