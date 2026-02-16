"""
Standalone Rerun visualizer: compute spectrograms from EEG signal arrays and render them in the viewer.

Accepts raw numpy arrays (1D or 2D) and sample rate; no XDF or PhoOfflineEEGAnalysis dependency.
Callers can load data from XDF or other sources and pass arrays here.

Usage:
    from converters.eeg_spectrogram_visualizer import visualize_eeg_spectrogram
    import numpy as np
    data = np.random.randn(128 * 60, 14)  # 1 min, 14 channels at 128 Hz
    visualize_eeg_spectrogram(data, sfreq=128.0, channel_names=["AF3", "F7", ...], spawn=True)
"""

import re
from pathlib import Path
from typing import Any, List, Optional, Union

import numpy as np
import rerun as rr
from scipy.signal import spectrogram


def _sanitize(name: str) -> str:
    """Replace non-alphanumeric chars with underscore for Rerun entity paths."""
    return re.sub(r"[^a-zA-Z0-9_]", "_", name) or "channel"


def _set_time(timeline_name: str, t_sec: float) -> None:
    if hasattr(rr, "set_time"):
        rr.set_time(timeline_name, duration=t_sec)
    else:
        rr.set_time_seconds(timeline_name, t_sec)


def _spectrogram_to_image(Sxx: np.ndarray, log_scale: bool = True, eps: float = 1e-10) -> np.ndarray:
    """Convert power spectrogram (n_freq, n_time) to uint8 grayscale image."""
    if log_scale:
        Sxx = np.log10(Sxx.astype(np.float64) + eps)
    lo, hi = Sxx.min(), Sxx.max()
    span = hi - lo + eps
    norm = (Sxx - lo) / span
    norm = np.clip(norm, 0.0, 1.0)
    img = (norm * 255).astype(np.uint8)
    return img


def _build_blueprint(channel_entity_ids: List[str]) -> Any:
    """Build default blueprint: Vertical stack of Spatial2DViews, one per channel."""
    try:
        import rerun.blueprint as rrb
    except ImportError:
        return None
    if not channel_entity_ids:
        return rrb.Blueprint(rrb.Spatial2DView(origin="eeg_spectrogram", name="Spectrogram"))
    views = [rrb.Spatial2DView(origin=f"eeg_spectrogram/{eid}", name=eid) for eid in channel_entity_ids]
    return rrb.Blueprint(rrb.Vertical(*views))


def visualize_eeg_spectrogram(
    data: np.ndarray,
    sfreq: float,
    *,
    channel_names: Optional[List[str]] = None,
    t0: float = 0.0,
    nperseg: int = 256,
    noverlap: int = 128,
    log_scale: bool = True,
    log_raw_eeg: bool = False,
    spawn: bool = True,
    save_path: Optional[Union[Path, str]] = None,
    application_id: str = "eeg_spectrogram_visualizer",
    default_blueprint: Optional[Any] = None,
    **rr_init_kwargs: Any,
) -> Optional[Path]:
    """Compute spectrograms from EEG signals and stream them to the Rerun viewer.

    Input is raw arrays; caller can load from XDF or other sources. Data may be 1D (single
    channel) or 2D (n_samples, n_channels). Each channel is converted to a spectrogram
    image (time horizontal, frequency vertical) and logged under eeg_spectrogram/{channel}.

    Args:
        data: EEG data, shape (n_samples,) or (n_samples, n_channels). Float or int.
        sfreq: Sampling frequency in Hz (e.g. 128 for Emotiv).
        channel_names: Optional list of display names for each channel; length must match
            n_channels. Defaults to ch_0, ch_1, ...
        t0: Time offset in seconds for the timeline (default 0.0).
        nperseg: Length of each segment for spectrogram (samples). Default 256.
        noverlap: Number of overlapping samples between segments. Default 128.
        log_scale: If True, use log10(power + eps) before normalizing to image (default True).
        log_raw_eeg: If True, also log raw EEG traces as Scalars on the time_sec timeline.
        spawn: If True, spawn the Rerun viewer.
        save_path: If set, save the recording to this path (e.g. .rrd) after logging.
        application_id: Rerun application ID.
        default_blueprint: Optional blueprint; if None, a Vertical of Spatial2DViews per channel is used.
        **rr_init_kwargs: Extra kwargs passed to rr.init.

    Returns:
        save_path if save_path was set and save succeeded, else None.
    """
    data = np.asarray(data, dtype=float)
    if data.ndim == 1:
        data = data[:, np.newaxis]
    n_samples, n_channels = data.shape
    if n_samples == 0 or n_channels == 0:
        raise ValueError("data must have at least one sample and one channel")
    if channel_names is not None and len(channel_names) != n_channels:
        raise ValueError(f"channel_names length ({len(channel_names)}) must equal n_channels ({n_channels})")
    labels = channel_names if channel_names is not None else [f"ch_{c}" for c in range(n_channels)]
    channel_entity_ids = [_sanitize(lbl) or f"ch_{c}" for c, lbl in enumerate(labels)]

    init_kw: dict = dict(rr_init_kwargs)
    blueprint = default_blueprint if default_blueprint is not None else _build_blueprint(channel_entity_ids)
    if blueprint is not None:
        init_kw["default_blueprint"] = blueprint
    rr.init(application_id, spawn=spawn, **init_kw)

    if log_raw_eeg and hasattr(rr, "TimeColumn") and hasattr(rr, "send_columns") and hasattr(rr, "Scalars"):
        import pandas as pd
        time_sec = t0 + np.arange(n_samples, dtype=float) / sfreq
        channel_df = pd.DataFrame({labels[c]: data[:, c] for c in range(n_channels)})
        channel_df["t"] = time_sec
        times = rr.TimeColumn("time_sec", duration=channel_df["t"])
        rr.send_columns("eeg_spectrogram/raw", indexes=[times], columns=rr.Scalars.columns(scalars=channel_df[labels]))

    _set_time("time_sec", t0)
    for c in range(n_channels):
        f, t, Sxx = spectrogram(data[:, c], fs=sfreq, nperseg=nperseg, noverlap=noverlap)
        img = _spectrogram_to_image(Sxx, log_scale=log_scale)
        entity = f"eeg_spectrogram/{channel_entity_ids[c]}"
        rr.log(entity, rr.Image(img))

    if save_path is not None:
        out = Path(save_path).resolve()
        rr.save(str(out))
        return out
    return None
