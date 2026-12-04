# torchgaiaxp

TorchGaiaXP calibrates, converts, and generates synthetic photometry for Gaia
DR3 and DR4 BP/RP spectra in PyTorch. It also simulates DR4 coefficients from
sampled spectra and evaluates DR4 transit response matrices. Mean spectra,
epoch modeling, and simulation are verified against [GaiaXPy 3.0.0](https://github.com/gaia-dpci/GaiaXPy/releases/tag/3.0.0).

Runtime calibration uses the DPAC CU5/DPCI tables bundled under
`src/torchgaiaxp/_assets/<release>` (BSD-3, see `LICENSE-GAIAXPY`). Torch evaluates
the bases and simulator ensemble. FITS I/O uses `torchfits`. Remote inputs use
Gaia Archive TAP and DataLink.

CI covers CPython 3.11 through 3.15. Install the package with
`python -m pip install .` from this checkout. For CUDA, install the PyTorch
build for your NVIDIA driver before installing TorchGaiaXP. [PyTorch installation guide](https://pytorch.org/get-started/locally/)

For Apple Silicon, `device="mps"` selects float32 when the default would be
float64. With PyTorch 2.15, use macOS 15 or later for MPS. On macOS 14,
use `torch==2.14.1` for MPS or select `device="cpu"`.
[PyTorch MPS compatibility issue](https://github.com/pytorch/pytorch/issues/204594)

## Gaia DR4

```python
import numpy as np
import torchgaiaxp as tg

# Local DataLink file, DataFrame, ADQL query, or list of source IDs
mean = "MEAN_SPECTRUM_XP.parquet"
spectra, wavelength = tg.calibrate(mean, release="dr4")
internal, pseudo_wavelength = tg.convert(mean, release="dr4")
photometry = tg.generate(mean, "DR4_SDSS_Std", release="dr4", error_correction=True)

# Use explicit sampling for the smooth and value-added inverse bases.
smooth, wavelength = tg.calibrate(
    mean, np.linspace(340, 1010, 400), release="dr4", basis_type="smooth"
)
```

Download a published DR4 Parquet shard and use its local path for `mean`.
Pass `release="dr4"` when retrieving known
DR4 source IDs or running ADQL. With `save_file=True`, sampled outputs retain
the wavelength grid in FITS, ECSV and Parquet metadata, or in a companion
`*_sampling.csv` file for CSV output. [ESA DR4 sample shard](https://cdn.gea.esac.esa.int/Gaia/gdr4/Spectroscopy/XpContinuousMeanSpectrum/data/region=A320/sector_002/XpContinuousMeanSpectrum_A320_002_021.parquet)

For a self-contained simulation, supply a sampled energy-flux density in
W m⁻² nm⁻¹. The wavelengths are in nm and shared across sources.

```python
model_wavelength = np.linspace(330.0, 1100.0, 771)
energy_flux = 1e-17 * (500.0 / model_wavelength) ** 2
xp = tg.simulate_spectra(model_wavelength, energy_flux)
calibrated = xp.calibrate()
```

DR4 mean operations apply the released coefficient correction by default and
accept `input_correction=False` for already corrected archive-style arrays.
For repeated evaluations of the same coefficients, call `xp = xp.corrected()`
once to reuse the corrected tensors.
The default calibration grid has 685 points at 1 nm spacing. BP and RP use
51 and 55 coefficients. Tensor results zero-pad the shorter coefficient axis.
Call `systems("dr4")` for the released DR4 photometric systems.

To evaluate the response for DR4 transits, supply the PhotPipe auxiliary HDF5
calibration library for those observations and install the `epoch` extra with
`python -m pip install '.[epoch]'`. On Python 3.15, h5py 3.16 builds from source
and needs a C compiler, HDF5 development libraries, and `pkg-config`.
The same extra installs Astropy for reading epoch ECSV files.
[h5py installation guide](https://docs.h5py.org/en/stable/build.html)

Use the same epoch input with `load_epoch_spectra` to inspect flux, errors,
and flags by source. [GaiaXPy epoch workflow](https://github.com/gaia-dpci/GaiaXPy/blob/3.0.0/docs/xp_epoch_spectra_usage.rst)

```python
epoch_file = "EPOCH_SPECTRUM_XP.ecsv.gz"
epochs = tg.load_epoch_spectra(epoch_file)
libraries = tg.load_calibration_libraries("calibrations.h5")
try:
    response = tg.evaluate_aij(epoch_file, libraries)
    design = tg.evaluate_design(response)
finally:
    for library in libraries.values():
        library.close()
```

For an empirical coadd, load a local epoch Parquet table with
`XPEpochSpectra.from_parquet()` and call
`mean_flux(target_grid=torch.linspace(5, 55, 51))`. The coadd aligns transits
on a common pseudo-wavelength grid, excludes masked samples, and returns
source IDs, inverse-variance-weighted flux and uncertainty. Supply `target_grid`
when the native transit grids differ.

## Tensor workflows

```python
import torch
from torchgaiaxp import XPSpectra, Sampled
from torchgaiaxp.io import read_xp

device = "cuda" if torch.cuda.is_available() else "cpu"
dtype = torch.float32 if device == "cuda" else torch.float64
xp = XPSpectra.from_batch(read_xp("MEAN_SPECTRUM_XP.parquet"),
                          release="dr4", device=device, dtype=dtype)
wl = torch.linspace(380, 950, 200, device=device, dtype=dtype)

default = xp.calibrate()                         # flux and diagonal uncertainty
subset = xp[:8].calibrate(wl, with_correlation=True)  # dense covariance
internal = xp.convert()                          # separate BP and RP pseudo-wavelengths
photometry = xp.generate("DR4_SDSS_Std", error_correction=True)
passband = Sampled(wl, torch.exp(-0.5 * ((wl - 620) / 45) ** 2))
band_flux, band_error = xp.integrate(passband, wl)
```

If your coefficients are already tensors, pass them directly to
`XPSpectra(coefficients=coefficients, errors=errors, release="dr4")`.
Use shape `[B, 2, 55]` for DR4, with BP first and its last four entries
zero-padded. Put all fields on the same device and reuse the resulting object
across operations. Tensor results stay on that device. The top-level
`calibrate`, `convert`, and `generate` also preserve an `XPSpectra` input's dtype
unless you supply `dtype` or move float64 data to MPS. For a file or table input, use `return_tensors=True`
to skip pandas output creation.

`xp(wl)` evaluates flux on a shared grid `[G]` or per-source grids `[B, G]`.
`xp.shift(z) * passband` composes a redshifted spectrum and a filter without
resampling coefficients. Use `float64` when comparing precision-sensitive
errors or correlations. Chunk `XPSpectra` batches when requesting dense tensor
covariances on fine grids because each source adds a `[G, G]` matrix.

## DR3 numerical agreement with GaiaXPy 3.0

Tested against GaiaXPy 3.0.0 (`tests/test_against_gaiaxpy.py`, float64):

| Function | Agreement |
|---|---|
| `calibrate` (default and custom grids, truncation, missing bands) | flux 1e-9, errors 1e-6 |
| `calibrate` / `convert` sample correlations (`pack_correlations`) | 1e-5 |
| native absolute bases at any wavelength vs GaiaXPy's custom-grid design | 1e-12 of peak |
| `convert` (custom pseudo-wavelengths, truncation, missing bands) | 1e-9 / 1e-6 |
| `generate`, all 28 systems + legacy aliases: flux, flux error, mag | 1e-7 |
| standardised offsets, JKC_Std/SDSS_Std colour equations | 1e-7 |
| error correction (all G branches) | 1e-7 |
| `inverse_square_root_covariance`, `inverse_covariance`, `chi2` | 1e-8 |
| `pwl_to_wl`, `wl_to_pwl`, `pwl_range`, `wl_range` (tabulated domains) | 1e-12 |

On the DR3 parity fixtures, float32 agrees with float64 to about 1e-4 of the peak.

## Performance benchmark

With the development dependencies installed, run `python scripts/benchmark.py
1024 cpu --threads 2 --release dr4`. The script times the public DataFrame
entry points on matched synthetic spectra and reports warm median and min–max
wall times. It uses float64 by default and samples 64 positions for the
correlation cases to bound the dense covariance size. Use `--release dr3`
to benchmark DR3.

## Headless CUDA verification on CANFAR

Use a headless session with an allocated NVIDIA GPU. Stage a checkout snapshot
in your private CANFAR Vault location. From the checkout root, set
`TORCHGAIAXP_SOURCE` to the `vault:` URI of the snapshot and run the following.

```bash
git ls-files -z --cached --others --exclude-standard |
  tar --no-xattrs --null -czf /tmp/torchgaiaxp-source.tar.gz -T -
vcp /tmp/torchgaiaxp-source.tar.gz "$TORCHGAIAXP_SOURCE"
```

Pass `TORCHGAIAXP_SOURCE` to the headless session environment. Run this job body
on the worker to keep the environment and the unpacked code under `/scratch`.

```bash
set -euo pipefail
export PYTHONNOUSERSITE=1
unset PYTHONPATH
mkdir -p /scratch/src/torchgaiaxp
cd /scratch/src/torchgaiaxp
vcp "$TORCHGAIAXP_SOURCE" /scratch/torchgaiaxp-source.tar.gz
tar -xzf /scratch/torchgaiaxp-source.tar.gz
export UV_CACHE_DIR=/scratch/torchgaiaxp-uv-cache
uv venv --python python3 .venv
uv pip install --python .venv/bin/python --torch-backend=auto -e '.[dev]' 'gaiaxpy==3.0.0'
export PATH="$PWD/.venv/bin:$PATH"
bash scripts/check_cuda.sh
```

The runner requires CUDA before testing and runs the DR4 float32 benchmark.
Set `TORCHGAIAXP_DR4_PARQUET` to the absolute path of the ESA sample above to
include a CPU/CUDA check of real rounded catalogue correlations.

The December 2026 CANFAR audit run used an H100 NVL MIG 3g.47gb instance, Python
3.13, and PyTorch 2.15 with CUDA 13.2. It passed 223 tests, including the released
DR4 Parquet sample. For 1,024 synthetic DR4 sources, median times for the public
table APIs were 27–67 ms in CUDA float32 and 466–583 ms for GaiaXPy 3.0.0 in CPU
float64. Both paths include DataFrame input and output.

## Things worth knowing

- **Two DR3 designs in GaiaXPy.** `calibrate(sampling=None)` uses DPAC's
  packaged matrix; any explicit sampling evaluates the instrument model. On the
  default grid they differ by up to 0.3% of the BP peak. `XPDesign.default()`
  reproduces the former, `XPDesign.absolute(wl)` the latter.
- **Covariance.** With `with_correlation=True`, calibrate and convert preserve
  the published coefficient covariance, including rows where archive rounding
  makes Cholesky fail. `with_correlation="factor"` returns only a low-rank
  factor and reports NaNs when that factor cannot be constructed. Use the
  default `with_correlation=False` for exact diagonal errors with less memory.
- **Cholesky tools use `e / sigma`** (GaiaXPy convention); sampled errors use `e`.
- **`fit`** projects a spectrum onto the absolute bases by least squares.
  Use `simulate_spectra` to apply the DR4 instrument response and estimate
  covariance across the released model ensemble.
- **Continuous algebra** propagates uncertainty to first order: XP covariance as
  a low-rank factor (correlated across wavelength, and coherent when the same
  XP spectrum appears multiple times in an expression), tabulated errors as an
  independent diagonal.
- **Release registry and standalone Archive I/O.** Multi-release assets (`register_release`, `release`,
  `basis_type`), variable `n_bases` (and unequal per-band widths), provenance
  tracking (`solution_id`, `basis_function_id`, `n_parameters`), Parquet/FITS
  (`torchfits` primary)/VOTable (native XML `TABLEDATA`)/CSV/ECSV/Avro/ZIP/HDFS
  readers and writers. Install `torchgaiaxp[votable]` to read binary VOTables.
  Keep `<stem>_metadata.csv` alongside corrected mean spectra saved as CSV.
  The other supported mean-spectrum formats embed the correction state.
  Supply `release` when a catalogue solution ID is unfamiliar and coefficient
  widths do not identify the release.
  ESA Archive TAP/ADQL & DataLink downloads (`fetch_source_ids`,
  `fetch_adql`), custom XML/YAML filters (`load_additional_systems`),
  `get_required_columns`, `plot_spectra`, and the `XPEpochSpectra` container.
- **Devices.** Assets are cached per `(release, device, dtype)`. Tensor outputs
  stay on the input device by default. Passbands outside float32 range, including
  `DR3_Halpha_Custom_AB`, return float64 on CPU when the input is on MPS.
  Float32 polynomial standardisation uses float64 intermediates, computed on
  CPU for MPS inputs. Packaging CI requires an operational Metal device, and
  the CANFAR workflow above exercises CUDA.

## Bulk archive files

`scripts/bulk_to_parquet.py` converts the archive's `XpContinuousMeanSpectrum_*.csv.gz`
to Parquet once (resumable, parallel); `torchgaiaxp.io.read_xp` reads them back
(and directly reads Archive Parquet/VOParquet files via `read_archive_parquet`).

## Rebuilding the assets

Install the development dependencies with `pip install -e '.[dev]'`. Run
`python scripts/build_assets.py --help` for mean-spectrum assets and
`python scripts/build_simulator_assets.py` for the DR4 simulator tables.
