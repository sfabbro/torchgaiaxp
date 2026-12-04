"""Compile the fixed DR4 model tables from GaiaXPy 3.0.0 for torch simulation.

Calibration assets originate from Gaia DPAC CU5/DPCI under the BSD 3-Clause
license. See LICENSE-GAIAXPY.
"""

from __future__ import annotations

import json
from pathlib import Path

import gaiaxpy
import numpy as np
from gaiaxpy.core.config_dispatcher import SimulatorDispatcher
from gaiaxpy.simulator.instrument.xp_engine import XpEngine
from gaiaxpy.simulator.model import InstrumentModel
from gaiaxpy.simulator.sample_density import SampleDensity
from gaiaxpy.simulator.util.basis_function_util import BasisFunctionUtil
from gaiaxpy.simulator.util.utils import read_yaml
from gaiaxpy.simulator.wavelength_density import WavelengthDensity


def main():
    config = SimulatorDispatcher().build("dr4")
    bases = read_yaml(config["ext_bases"], key="extlsf")
    basis = BasisFunctionUtil(config["basis_config"])
    arrays = {}
    for band, path in config["model"].items():
        model = InstrumentModel(path)
        pseudo, projection = basis.get_configuration(model.band, SampleDensity.HALFPIX)
        wavelength = getattr(WavelengthDensity, f"{model.band}_WAVE").get_wavelength()
        engine = XpEngine(model, bases, projection, (pseudo, wavelength))
        lsf, dispersion, response = zip(*model.iter_parameters())
        right_response = []
        for parameters in response:
            engine.right.set_parameters(parameters)
            right_response.append(engine.right.get_value() * (engine.PUPIL * engine.dw))
        lsf_bases = engine.left.scg
        arrays.update(
            {
                f"{band}/{key}": value
                for key, value in {
                    "wavelength": wavelength,
                    "pseudo": pseudo,
                    "projection": projection,
                    "correction": engine.correction,
                    "nominal_position": engine.left.df.nominal,
                    "reciprocal_offset": engine.left.df.wmap,
                    "dispersion_parameters": np.stack(dispersion),
                    "response": np.stack(right_response),
                    "right_basis": lsf_bases.right,
                    "left_basis": np.column_stack(
                        [
                            lsf_bases.left_coeffs,
                            lsf_bases.left_tail_pos_coeffs,
                            lsf_bases.left_tail_neg_coeffs,
                        ]
                    ),
                    "mean_lsf": lsf_bases.mean,
                    "lsf_parameters": np.stack(lsf),
                    "tail_boundaries": np.array([engine.left.f.t.alpha, engine.left.f.t.beta]),
                    "tail_constants": np.array(engine.left.f.t.gamma),
                }.items()
            }
        )
    dest = Path(__file__).resolve().parents[1] / "src" / "torchgaiaxp" / "_assets" / "dr4"
    dest.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(dest / "simulator.npz", **arrays)
    metadata = {
        "gaiaxpy_version": gaiaxpy.__version__,
        "basis_config": config["basis_config"].name,
        "lsf_config": config["ext_bases"].name,
        "models": {band: path.name for band, path in config["model"].items()},
    }
    (dest / "simulator.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
