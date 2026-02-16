---
name: EEG spectrogram Rerun visualizer
overview: Add a standalone Rerun visualizer in `converters/` that accepts EEG signal arrays and sample rate, computes spectrograms via scipy, and logs them as images to the Rerun viewer (with optional raw time-series and blueprint).
todos: []
isProject: false
---

# EEG spectrogram Rerun visualizer

## Goal

Add a new standalone module that takes a series of EEG signals (numpy arrays + sample rate), computes spectrograms, and renders them in the Rerun viewer. No XDF or PhoOfflineEEGAnalysis dependency; minimal deps (scipy for spectrogram, existing rerun/numpy/pandas).

## Input contract

- **data**: `np.ndarray` — 1D `(n_samples,)` for single channel or 2D `(n_samples, n_channels)`.
- **sfreq**: `float` — sampling frequency in Hz (e.g. 128 for Emotiv).
- **channel_names**: optional list of str (length = n_channels); default `ch_0`, `ch_1`, ...
- **t0**: optional time offset in seconds for timeline (default 0.0).

Spectrogram parameters (exposed as kwargs): `nperseg`, `noverlap` (sensible defaults, e.g. 256 and 128 for 128 Hz, or 32/16 to match existing notebooks for faster time resolution).

## Processing pipeline

1. **Spectrogram**: For each channel, use `scipy.signal.spectrogram(signal, fs=sfreq, nperseg=..., noverlap=...)` → `f` (freqs), `t` (times), `Sxx` (power; shape `(n_freq, n_time)`). This matches usage in [PhoOfflineEEGAnalysis notebooks](PhoOfflineEEGAnalysis/examples_jupyter/find_and_overview_all_recordings.ipynb) (`scipy.signal.spectrogram` with `nperseg`/`noverlap`).
2. **To image**: Convert `Sxx` to a displayable 2D image:
  - Normalize (e.g. log10(Sxx + eps) then min-max to [0,1]) and scale to 0–255.
  - Output either grayscale `(n_freq, n_time)` uint8 or RGB via a colormap. Rerun accepts `rr.Image()` with (H, W) uint8 or (H, W, 3) uint8 ([Rerun Image docs](https://github.com/rerun-io/rerun)).
  - Prefer grayscale by default (no extra dependency); optional support for a simple colormap (e.g. small LUT or optional matplotlib `cm.get_cmap` if available) so the plan does not force-add matplotlib.
3. **Orientation**: Spectrogram `Sxx` is (n_freq, n_time). Log as image with height = n_freq, width = n_time (time on horizontal axis, frequency on vertical, matching common spectrogram plots).

## Rerun logging

- **Entity paths**: One image per channel, e.g. `eeg_spectrogram/{channel_name}` (sanitize names for entity paths, re-use pattern from [xdf_visualizer.py](phoRerunTesting/converters/xdf_visualizer.py) `_sanitize`).
- **Time**: Set timeline once (e.g. `rr.set_time("time_sec", duration=t0)`) and log each spectrogram image at that time so the full-recording spectrogram is associated with the start of the recording. Optionally also log raw EEG as Scalars over time (same pattern as xdf_visualizer: `send_columns` or per-sample `rr.log(..., rr.Scalars(...))`) so the timeline shows the raw signal and the spectrogram is the “overview” at t0.
- **Views**: Use `rr.Image(spectrogram_uint8)` (and `.compress(jpeg_quality=...)` if desired for large images). Blueprint: `rrb.Spatial2DView(origin="eeg_spectrogram")` or, for multiple channels, `rrb.Vertical([rrb.Spatial2DView(origin=f"eeg_spectrogram/{ch}") for ch in ...])` so each channel’s spectrogram is visible (stacked).

## File and API

- **New file**: [converters/eeg_spectrogram_visualizer.py](phoRerunTesting/converters/eeg_spectrogram_visualizer.py).
- **Public API**: Single entry point, e.g. `visualize_eeg_spectrogram(data, sfreq, *, channel_names=None, t0=0.0, nperseg=256, noverlap=128, log_scale=True, spawn=True, save_path=None, application_id="eeg_spectrogram_visualizer", default_blueprint=None, **rr_init_kwargs)`.
- **Docstring**: Describe args (data shape, sfreq, optional channel names, spectrogram params, Rerun options); note that input is raw arrays (caller can load from XDF elsewhere).
- **Exports**: Add to [converters/**init**.py](phoRerunTesting/converters/__init__.py): `from converters.eeg_spectrogram_visualizer import visualize_eeg_spectrogram` and include in `__all__`.

## Dependencies

- **scipy**: Required for `scipy.signal.spectrogram`. Add to [pyproject.toml](phoRerunTesting/pyproject.toml) under `dependencies` (e.g. `scipy>=1.11`). No new optional group unless we later add matplotlib for colormaps; grayscale is sufficient for the first version.

## Implementation details (concise)

- **Spectrogram**: `f, t, Sxx = scipy.signal.spectrogram(data[:, ch], fs=sfreq, nperseg=nperseg, noverlap=noverlap)`. Handle 1D `data` as single channel.
- **Normalization**: e.g. `Sxx_log = np.log10(Sxx + 1e-10)`; then `norm = (Sxx_log - Sxx_log.min()) / (Sxx_log.max() - Sxx_log.min() + 1e-10)`; `img = (norm * 255).astype(np.uint8)`. For (H,W) grayscale, Rerun’s `rr.Image(img)` works.
- **Time**: Use same timeline name as other converters (`time_sec`) and `rr.set_time("time_sec", duration=t0)` before logging spectrogram images.
- **Optional raw EEG**: If we add it, use `send_columns` with `TimeColumn` and `Scalars` like [xdf_visualizer.py](phoRerunTesting/converters/xdf_visualizer.py) so the timeline shows the raw traces; spectrograms stay at t0 as overview.
- **Blueprint**: Build default with `rerun.blueprint` (Vertical of Spatial2DViews for each channel), pass via `default_blueprint` in `rr.init` like [video_thumbnail_viewer.py](phoRerunTesting/converters/video_thumbnail_viewer.py).
- **Conventions**: Single-line function signatures and two blank lines between methods per project rules; minimal edits elsewhere.

## Out of scope (for later)

- Loading directly from XDF in this module (keep it array-based; callers can use pyxdf + this).
- Matplotlib dependency or fancy colormaps in v1 (grayscale is enough).
- Real-time or streaming spectrograms (single full-recording spectrogram per channel).

