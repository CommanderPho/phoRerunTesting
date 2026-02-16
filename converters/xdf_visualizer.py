"""
Load XDF files and stream them directly to the Rerun viewer. No .rrd save required.

Usage:
    from converters.xdf_visualizer import visualize_xdf
    visualize_xdf(Path("recording.xdf"), spawn=True)
    # Optional: save_path=Path("out.rrd") to also write a file at the end.
"""

from pathlib import Path
import re
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd
import pyxdf
import rerun as rr

from phopylslhelper.core.data_modalities import DataModalityType

# Stream name -> channel labels for known modalities (used for entity paths and series names).
MODALITY_CHANNELS: Dict[str, List[str]] = {
    "EEG": ["AF3", "F7", "F3", "FC5", "T7", "P7", "O1", "O2", "P8", "T8", "FC6", "F4", "F8", "AF4"],
    "MOTION": ["AccX", "AccY", "AccZ", "GyroX", "GyroY", "GyroZ"],
    "GENERIC": ["AF3", "F7", "F3", "FC5", "T7", "P7", "O1", "O2", "P8", "T8", "FC6", "F4", "F8", "AF4"],
    "LOG": ["msg"],
}


def _stream_name(stream: Dict[str, Any]) -> Optional[str]:
    name = stream.get("info", {}).get("name")
    if name is None:
        return None
    return name[0] if isinstance(name, (list, np.ndarray)) else str(name)


def _stream_timeseries(stream: Dict[str, Any]) -> Tuple[np.ndarray, np.ndarray, float]:
    """Return (time_series, time_stamps, t0) for a numeric stream. Raises if invalid."""
    ts = stream.get("time_series")
    if ts is None or (hasattr(ts, "__len__") and len(ts) == 0):
        raise ValueError("empty time_series")
    ts = np.asarray(ts)
    if ts.ndim == 1:
        ts = ts[:, np.newaxis]
    ts = np.asarray(ts, dtype=float)
    t = np.asarray(stream["time_stamps"], dtype=float)
    if len(t) != ts.shape[0]:
        t = t[: ts.shape[0]] if len(t) >= ts.shape[0] else np.pad(t, (0, ts.shape[0] - len(t)), constant_values=np.nan)
    t0 = float(np.nanmin(t))
    return ts, t, t0


def _log_motion_imu_style(time_series: np.ndarray, time_stamps: np.ndarray, t0: float, channel_labels: List[str], step: int) -> None:
    """Log motion channels to /gyroscope and /accelerometer using send_columns (IMU-style). Uses timeline 'time' (duration in seconds) so TimeSeriesView can display it."""
    n_samples, n_channels = time_series.shape
    if n_channels != len(channel_labels):
        return
    if step > 1:
        time_series = time_series[::step]
        time_stamps = time_stamps[::step]
    time_sec = (np.asarray(time_stamps, dtype=float) - t0)
    channel_df = pd.DataFrame({label: time_series[:, c] for c, label in enumerate(channel_labels)})
    channel_df["t"] = time_sec
    times = rr.TimeColumn("time", duration=channel_df["t"])
    gyro_labels = [s for s in channel_labels if s.lower().startswith("gyro")]
    accel_labels = [s for s in channel_labels if s.lower().startswith("acc")]
    if gyro_labels:
        rr.send_columns("/gyroscope", indexes=[times], columns=rr.Scalars.columns(scalars=channel_df[gyro_labels]))
    if accel_labels:
        rr.send_columns("/accelerometer", indexes=[times], columns=rr.Scalars.columns(scalars=channel_df[accel_labels]))


def _log_markers(stream: Dict[str, Any], base_path: str, time_stamps: np.ndarray, t0: float) -> None:
    """Log irregular marker/event stream as TextLog."""
    ts = stream.get("time_series")
    if ts is None or (hasattr(ts, "__len__") and len(ts) == 0):
        return
    ts = np.asarray(ts)
    if ts.ndim > 1:
        ts = ts.ravel()
    n = min(len(time_stamps), len(ts))
    entity = f"{base_path}/markers"
    for i in range(n):
        if hasattr(rr, "set_time"):
            rr.set_time("time_sec", duration=float(time_stamps[i] - t0))
        else:
            rr.set_time_seconds("time_sec", float(time_stamps[i] - t0))
        text = str(ts[i]) if np.isscalar(ts[i]) else str(ts[i].tolist() if hasattr(ts[i], "tolist") else ts[i])
        if hasattr(rr, "TextLog"):
            rr.log(entity, rr.TextLog(text))
        else:
            rr.log_text_entry(entity, text)


def _sanitize(name: str) -> str:
    return re.sub(r"[^a-zA-Z0-9_]", "_", name) or "stream"


def _stream_to_rerun(stream: Dict[str, Any], stream_names: Optional[List[str]], step: int) -> None:
    name = _stream_name(stream)
    if not name or (stream_names is not None and name not in stream_names):
        return
    try:
        time_series, time_stamps, t0 = _stream_timeseries(stream)
    except (ValueError, TypeError):
        time_stamps = np.asarray(stream.get("time_stamps", []), dtype=float)
        if len(time_stamps) == 0:
            return
        t0 = float(np.nanmin(time_stamps))
        _log_markers(stream, f"xdf/{_sanitize(name)}", time_stamps, t0)
        return
    n_samples, n_channels = time_series.shape
    modality_map = DataModalityType.get_stream_name_to_modality_dict()
    modality = modality_map.get(name)
    channel_labels = MODALITY_CHANNELS.get(modality.name, [f"ch_{c}" for c in range(n_channels)]) if modality else [f"ch_{c}" for c in range(n_channels)]
    if len(channel_labels) != n_channels:
        channel_labels = [f"ch_{c}" for c in range(n_channels)]
    if modality and modality.name == "MOTION":
        _log_motion_imu_style(time_series, time_stamps, t0, channel_labels, step)
    else:
        base_path = f"xdf/{_sanitize(name)}"
        time_sec = (time_stamps - t0).astype(float)
        if step > 1:
            time_series = time_series[::step]
            time_sec = time_sec[::step]
        if hasattr(rr, "TimeColumn") and hasattr(rr, "send_columns") and hasattr(rr, "Scalars"):
            channel_df = pd.DataFrame({label: time_series[:, c] for c, label in enumerate(channel_labels)})
            channel_df["t"] = time_sec
            times = rr.TimeColumn("time_sec", duration=channel_df["t"])
            rr.send_columns(base_path, indexes=[times], columns=rr.Scalars.columns(scalars=channel_df[channel_labels]))
        else:
            for i in range(time_series.shape[0]):
                if hasattr(rr, "set_time"):
                    rr.set_time("time_sec", duration=float(time_sec[i]))
                for c in range(n_channels):
                    rr.log(f"{base_path}/{channel_labels[c]}", rr.Scalars(float(time_series[i, c])))


def visualize_xdf(
    xdf_path: Union[Path, str],
    *,
    spawn: bool = True,
    save_path: Optional[Union[Path, str]] = None,
    stream_names: Optional[List[str]] = None,
    step: int = 1,
    application_id: str = "xdf_visualizer",
    default_blueprint: Optional[Any] = None,
    **rr_init_kwargs: Any,
) -> Optional[Path]:
    """Load an XDF file and stream it to the Rerun viewer. No save required.

    Args:
        xdf_path: Path to the .xdf file.
        spawn: If True, spawn the Rerun viewer and stream to it.
        save_path: If set, also save the recording to this .rrd path after streaming (optional).
        stream_names: If set, only include streams whose name is in this list (e.g. ['Epoc X', 'Epoc X Motion']).
        step: Log every Nth sample for numeric streams (1 = all).
        application_id: Rerun application ID.
        default_blueprint: Optional blueprint to pass to rr.init (e.g. default_blueprint=blueprint).
        **rr_init_kwargs: Extra kwargs passed to rr.init (e.g. default_blueprint).

    Returns:
        save_path if save_path was set and save succeeded, else None.
    """
    path = Path(xdf_path).resolve()
    if not path.exists():
        raise FileNotFoundError(f"XDF file not found: {path}")
    streams, header = pyxdf.load_xdf(str(path), synchronize_clocks=True, handle_clock_resets=True, dejitter_timestamps=False, verbose=False)
    init_kw: Dict[str, Any] = dict(rr_init_kwargs)
    if default_blueprint is not None:
        init_kw["default_blueprint"] = default_blueprint
    rr.init(application_id, spawn=spawn, **init_kw)
    for stream in streams:
        _stream_to_rerun(stream, stream_names, step)
    if save_path is not None:
        out = Path(save_path).resolve()
        rr.save(str(out))
        return out
    return None
