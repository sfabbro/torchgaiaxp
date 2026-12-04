"""Sampled spectrum plotting with Matplotlib."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch


def _to_numpy(x) -> np.ndarray:
    if isinstance(x, torch.Tensor):
        return x.detach().cpu().numpy()
    return np.asarray(x, dtype=np.float64)


def _normalise_plot_inputs(spectra, sampling):
    """Return the spectrum kind and entries with their own grids."""
    # Direct XPSpectra convenience: evaluate on provided or default sampling.
    if hasattr(spectra, "calibrate") and hasattr(spectra, "coefficients"):
        data = spectra.calibrate(sampling) if sampling is not None else spectra.calibrate()
        sampling = None
        spectra = data

    # Tensor dict returned by XPSpectra.calibrate() or XPSpectra.convert()
    if isinstance(spectra, dict):
        if "wavelength" in spectra:
            kind, key, bands = "absolute", "wavelength", (None,)
        elif "pseudo_wavelength" in spectra:
            kind, key, bands = "internal", "pseudo_wavelength", ("BP", "RP")
        else:
            raise ValueError("Unrecognised spectrum dict; expected 'wavelength' or 'pseudo_wavelength'")
        flux = _to_numpy(spectra["flux"])
        err = _to_numpy(spectra["flux_error"]) if spectra.get("flux_error") is not None else None
        grid = np.atleast_1d(_to_numpy(spectra[key]))
        if sampling is not None:
            requested = np.atleast_1d(_to_numpy(sampling).astype(grid.dtype, copy=False))
            if not np.array_equal(grid, requested, equal_nan=True):
                raise ValueError("sampling must match the grid of an already sampled spectrum")
        if kind == "absolute":
            if flux.ndim == 1:
                flux = flux[:, None, None]
                err = None if err is None else err[:, None, None]
            else:
                flux = flux[:, None]
                err = None if err is None else err[:, None]
        elif flux.ndim == 2:
            flux = flux[..., None]
            err = None if err is None else err[..., None]
        entries = []
        for i in range(len(flux)):
            row_grid = np.atleast_1d(grid[0 if len(grid) == 1 else i] if grid.ndim == 2 else grid)
            for k, band in enumerate(bands):
                error = None if err is None else np.atleast_1d(err[i, k])
                entries.append((f"source_{i}", row_grid, np.atleast_1d(flux[i, k]), error, band))
        return kind, entries

    # GaiaXPy-style DataFrame
    if sampling is None:
        raise ValueError("sampling must be provided when plotting a DataFrame of sampled spectra")
    grid = np.atleast_1d(_to_numpy(sampling))
    cols = set(spectra.columns)
    data_type = str(getattr(spectra, "attrs", {}).get("data_type", ""))
    is_internal = "xp" in cols or data_type == "XpSampledSpectrum"
    grid_indices = None
    if grid.ndim == 2 and len(grid) not in (1, len(spectra)):
        if not is_internal or "source_id" not in cols:
            raise ValueError("sampling must supply one grid per sampled spectrum")
        source_ids = dict.fromkeys(spectra["source_id"])
        if len(grid) != len(source_ids):
            raise ValueError("sampling must supply one grid per source or sampled spectrum")
        grid_indices = {sid: index for index, sid in enumerate(source_ids)}
    entries = []
    for i, (_, row) in enumerate(spectra.iterrows()):
        sid = row["source_id"] if "source_id" in cols else i
        label = str(sid)
        band = str(row["xp"]).upper() if is_internal and "xp" in cols else None
        raw_f = row["flux"]
        row_grid = grid
        if grid.ndim == 2:
            index = i if grid_indices is None else grid_indices[sid]
            row_grid = grid[0 if len(grid) == 1 else index]
        if raw_f is None or (isinstance(raw_f, (float, np.floating)) and np.isnan(raw_f)):
            f_arr = np.full_like(row_grid, np.nan)
        else:
            f_arr = np.atleast_1d(np.asarray(raw_f, dtype=np.float64))
        e_arr = None
        if "flux_error" in cols:
            raw_e = row["flux_error"]
            if not (isinstance(raw_e, (float, np.floating)) and np.isnan(raw_e)) and raw_e is not None:
                e_arr = np.atleast_1d(np.asarray(raw_e, dtype=np.float64))
        entries.append((label, row_grid, f_arr, e_arr, band))
    return ("internal" if is_internal else "absolute"), entries


def _plot_output_path(out_dir: Path, stem: str, ext: str, suffix: str = "") -> Path:
    base = out_dir / stem
    dot_ext = f".{ext}"
    if base.name.lower().endswith(dot_ext):
        out_file = base if not suffix else base.with_name(f"{base.name[:-len(dot_ext)]}{suffix}{dot_ext}")
    else:
        out_file = base.with_name(f"{base.name}{suffix}{dot_ext}")
    out_file.parent.mkdir(parents=True, exist_ok=True)
    return out_file


def plot_spectra(
    spectra,
    sampling=None,
    multi: bool = False,
    show_plot: bool = True,
    output_path: str | Path | None = None,
    output_file: str | None = None,
    format: str | None = None,
    legend: bool = True,
    use_tex: bool = False,
):
    """Display or save plots of sampled XP spectra (matches GaiaXPy ``plot_spectra``).

    Accepts a GaiaXPy-style ``pandas.DataFrame``, a ``calibrate()``/``convert()``
    tensor dictionary, or an :class:`~torchgaiaxp.XPSpectra` instance.
    """
    try:
        import matplotlib.pyplot as plt
    except ImportError as exc:
        raise ImportError(
            "matplotlib is required for plot_spectra: pip install 'matplotlib>=3.8'"
        ) from exc

    kind, entries = _normalise_plot_inputs(spectra, sampling)
    save_file = output_path is not None or (output_file is not None and output_file != "")
    ext = (format or "png").lstrip(".").lower()
    out_dir = Path("." if output_path is None else output_path)
    stem = output_file or ("XpSampledSpectrum" if kind == "internal" else "AbsoluteSampledSpectrum")

    xlabel = "Pseudo-wavelength" if kind == "internal" else "Wavelength [nm]"
    ylabel = "Flux [e-/s]" if kind == "internal" else r"Flux [W m$^{-2}$ nm$^{-1}$]"

    figs = []
    with plt.rc_context({"text.usetex": bool(use_tex)}):
        if multi:
            if kind == "internal":
                fig, axes = plt.subplots(2, 1, figsize=(8, 6), sharex=False)
                for ax, band in zip(axes, ("BP", "RP")):
                    for label, grid, flux, _err, b in entries:
                        if b == band and np.isfinite(flux).any():
                            ax.plot(grid, flux, label=label)
                    ax.set_ylabel(f"{band} {ylabel}")
                    ax.set_title(band)
                    if legend and ax.get_legend_handles_labels()[0]:
                        ax.legend(loc="best", fontsize="small")
                axes[-1].set_xlabel(xlabel)
            else:
                fig, ax = plt.subplots(figsize=(8, 4.5))
                for label, grid, flux, _err, _b in entries:
                    if np.isfinite(flux).any():
                        ax.plot(grid, flux, label=label)
                ax.set_xlabel(xlabel)
                ax.set_ylabel(ylabel)
                if legend and ax.get_legend_handles_labels()[0]:
                    ax.legend(loc="best", fontsize="small")
            fig.tight_layout()
            figs.append(fig)
            if save_file:
                fig.savefig(_plot_output_path(out_dir, stem, ext))
            if not show_plot:
                plt.close(fig)
        else:
            multi_figs = len(entries) > 1
            for idx, (label, grid, flux, err, band) in enumerate(entries):
                fig, ax = plt.subplots(figsize=(8, 4.5))
                ax.plot(grid, flux, label=label if band is None else f"{label} ({band})")
                if err is not None:
                    ax.fill_between(grid, flux - err, flux + err, alpha=0.25, label=r"$\pm 1\sigma$")
                ax.set_xlabel(xlabel)
                ax.set_ylabel(ylabel)
                ax.set_title(label if band is None else f"{label} ({band})")
                if legend and ax.get_legend_handles_labels()[0]:
                    ax.legend(loc="best", fontsize="small")
                fig.tight_layout()
                figs.append(fig)
                if save_file:
                    suffix = f"_{idx}" if multi_figs else ""
                    fig.savefig(_plot_output_path(out_dir, stem, ext, suffix=suffix))
                if not show_plot:
                    plt.close(fig)
        if show_plot:
            plt.show()
    return figs
