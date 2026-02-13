"""
Stream XDF-loaded data into a Rerun recording (viewer and/or .rrd file).

Accepts data from pyxdf.load_xdf() (streams, header) or a LabRecorderXDF instance.
"""

from pathlib import Path
import re
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd
import rerun as rr

from phopylslhelper.core.data_modalities import DataModalityType

modality_channels_dict = {'EEG': ['AF3', 'F7', 'F3', 'FC5', 'T7', 'P7', 'O1', 'O2', 'P8', 'T8', 'FC6', 'F4', 'F8', 'AF4'],
                        'MOTION': ['AccX', 'AccY', 'AccZ', 'GyroX', 'GyroY', 'GyroZ'],
                        'GENERIC': ['AF3', 'F7', 'F3', 'FC5', 'T7', 'P7', 'O1', 'O2', 'P8', 'T8', 'FC6', 'F4', 'F8', 'AF4'],
                        'LOG': ['msg'],
}

modality_sfreq_dict = {'EEG': 128, 'MOTION': 16,
                        'GENERIC': 128, 'LOG': -1,
}


# ## Default modality normalization modes:
# from pypho_timeline.rendering.helpers import ChannelNormalizationMode

# modality_channels_normalization_mode_dict = {
#     'EEG': {
#         ('AF3', 'F7', 'F3', 'FC5', 'T7', 'P7', 'O1', 'O2', 'P8', 'T8', 'FC6', 'F4', 'F8', 'AF4'): ChannelNormalizationMode.INDIVIDUAL,
#     },
#     'MOTION': {
#         ('AccX', 'AccY', 'AccZ'): ChannelNormalizationMode.GROUPMINMAXRANGE,
#         ('GyroX', 'GyroY', 'GyroZ'): ChannelNormalizationMode.GROUPMINMAXRANGE,
#     },
#     'GENERIC': {
#         ('AF3', 'F7', 'F3', 'FC5', 'T7', 'P7', 'O1', 'O2', 'P8', 'T8', 'FC6', 'F4', 'F8', 'AF4'): ChannelNormalizationMode.GROUPMINMAXRANGE,
#     },
#     'LOG': {
#         ('msg',): ChannelNormalizationMode.NONE,
#     },
# }





def _set_time_sec(t_sec: float) -> None:
    """Set current time for 'time_sec' timeline (compatible with rerun 0.6 and newer)."""
    if hasattr(rr, "set_time"):
        rr.set_time("time_sec", duration=t_sec)
    else:
        rr.set_time_seconds("time_sec", t_sec)


def _sanitize_entity_name(name: str) -> str:
    """Replace non-alphanumeric chars with underscore for Rerun entity paths."""
    return re.sub(r"[^a-zA-Z0-9_]", "_", name) or "stream"


def _channel_labels_from_stream(stream: Dict[str, Any], n_channels: int) -> List[str]:
    """Get channel labels from stream info desc or fall back to ch_0, ch_1, ..."""
    try:
        desc = stream.get("info", {}).get("desc", [{}])
        if desc and isinstance(desc[0], dict):
            d = desc[0]
            for key in ("channels", "channel", "channel_labels"):
                raw = d.get(key)
                if raw is None:
                    continue
                if isinstance(raw, (list, np.ndarray)):
                    labels = []
                    for item in raw:
                        if isinstance(item, (list, np.ndarray)) and len(item) > 0:
                            labels.append(str(item[0]))
                        else:
                            labels.append(str(item))
                    if len(labels) >= n_channels:
                        return [_sanitize_entity_name(l) or f"ch_{i}" for i, l in enumerate(labels[:n_channels])]
                    if len(labels) == n_channels:
                        return [_sanitize_entity_name(l) or f"ch_{i}" for i, l in enumerate(labels)]
    except Exception:
        pass
    return [f"ch_{c}" for c in range(n_channels)]


def stream_xdf_to_rerun(data: Union[Tuple[List[Dict], Dict], Any], *, save_path: Optional[Union[Path, str]] = None, spawn: bool = True, step: int = 1, stream_names: Optional[List[str]] = None) -> None:
    """Stream XDF-loaded data into a Rerun recording.

    Args:
        data: Either (streams, header) from pyxdf.load_xdf(), or an object with .xdf_streams (e.g. LabRecorderXDF).
        save_path: If set, save recording to this .rrd path.
        spawn: If True, spawn the Rerun viewer.
        step: Log every Nth sample for regular streams (1 = every sample).
        stream_names: If set, only include streams whose name is in this list.
    """
    if isinstance(data, tuple) and len(data) >= 1:
        streams = data[0]
    else:
        streams = getattr(data, "xdf_streams", None)
    if streams is None:
        raise TypeError("data must be (streams, header) or an object with .xdf_streams (e.g. LabRecorderXDF)")

    rr.init("xdf_to_rerun", spawn=spawn)
    if save_path is not None:
        rr.save(str(save_path))

    for stream in streams:
        name = stream.get("info", {}).get("name")
        if not name:
            continue
        name = name[0] if isinstance(name, (list, np.ndarray)) else str(name)
        if stream_names is not None and name not in stream_names:
            continue

        time_series = stream.get("time_series")
        if time_series is None or (hasattr(time_series, "__len__") and len(time_series) == 0):
            continue

        time_stamps = np.asarray(stream["time_stamps"], dtype=float)
        if len(time_stamps) == 0:
            continue
        t0 = float(np.nanmin(time_stamps))
        info = stream.get("info") or {}
        nominal_srate = info.get("nominal_srate", [0])
        fs = float(nominal_srate[0]) if nominal_srate else 0.0
        safe_name = _sanitize_entity_name(name)
        base_path = f"xdf/{safe_name}"

        if fs == 0:
            _stream_markers_to_rerun(stream, base_path, time_stamps, t0)
        else:
            _stream_numeric_to_rerun(stream, base_path, time_stamps, t0, step)


def _stream_numeric_to_rerun(stream: Dict[str, Any], base_path: str, time_stamps: np.ndarray, t0: float, step: int) -> None:
    """Log a regular (numeric) stream as Scalars per channel."""
    time_series = np.asarray(stream["time_series"])
    if time_series.ndim == 1:
        time_series = time_series[:, np.newaxis]
    n_samples, n_channels = time_series.shape
    try:
        time_series = np.asarray(time_series, dtype=float)
    except (ValueError, TypeError):
        return
    if len(time_stamps) != n_samples:
        time_stamps = time_stamps[:n_samples] if len(time_stamps) > n_samples else np.pad(time_stamps, (0, n_samples - len(time_stamps)), constant_values=np.nan)

    if known_channel_names is None:
        channel_labels = _channel_labels_from_stream(stream, n_channels)
    else:
        assert len(known_channel_names) == n_channels

    for i in range(0, n_samples, step):
        t_sec = float(time_stamps[i] - t0)
        _set_time_sec(t_sec)
        for c in range(n_channels):
            path = f"{base_path}/{channel_labels[c]}"
            rr.log(path, rr.Scalars(float(time_series[i, c])))


def _stream_markers_to_rerun(stream: Dict[str, Any], base_path: str, time_stamps: np.ndarray, t0: float, known_channel_names=None, **kwargs) -> None:
    """Log an irregular (marker/event) stream as TextLog at each timestamp."""
    time_series = stream.get("time_series")
    if time_series is None or (hasattr(time_series, "__len__") and len(time_series) == 0):
        return
    time_series = np.asarray(time_series)
    if time_series.ndim > 1:
        time_series = time_series.ravel()
    n = min(len(time_stamps), len(time_series))
    entity = f"{base_path}/markers"
    for i in range(n):
        _set_time_sec(float(time_stamps[i] - t0))
        text = str(time_series[i]) if np.isscalar(time_series[i]) else str(time_series[i].tolist() if hasattr(time_series[i], "tolist") else time_series[i])
        if hasattr(rr, "TextLog"):
            rr.log(entity, rr.TextLog(text))
        else:
            rr.log_text_entry(entity, text)


def _stream_numeric_to_rerun_imu_style(stream: Dict[str, Any], base_path: str, time_stamps: np.ndarray, t0: float, step: int, known_channel_names=None, **kwargs) -> None:
    """Log a regular (numeric) stream as one entity with multiple scalar columns via send_columns (IMU-style), or row-wise when columnar API is unavailable (e.g. rerun 0.6)."""
    time_series = np.asarray(stream["time_series"])
    if time_series.ndim == 1:
        time_series = time_series[:, np.newaxis]
    n_samples, n_channels = time_series.shape
    try:
        time_series = np.asarray(time_series, dtype=float)
    except (ValueError, TypeError):
        return
    if len(time_stamps) != n_samples:
        time_stamps = time_stamps[:n_samples] if len(time_stamps) > n_samples else np.pad(time_stamps, (0, n_samples - len(time_stamps)), constant_values=np.nan)
        
    assert known_channel_names is not None
    # channel_labels = _channel_labels_from_stream(stream, n_channels)
    channel_labels = known_channel_names
    assert len(channel_labels) == n_channels
    time_sec_rel = (time_stamps - t0).astype(float) ## Convert to releative for some reason?
    if step > 1:
        time_sec_rel = time_sec_rel[::step]
        time_series = time_series[::step]
        time_stamps = time_stamps[::step]
        n_samples = time_series.shape[0]
    if hasattr(rr, "TimeColumn") and hasattr(rr, "send_columns") and hasattr(rr, "Scalars"):
        
        channel_df = pd.DataFrame({label: time_series[:, c] for c, label in enumerate(channel_labels)})
        channel_df['t'] = time_stamps
        # channel_df['t_rel'] = time_sec_rel
        

        # # Extract gyroscope data (x, y, z axes) and log it to a single entity.
        # gyro = channel_df[["gyro.x", "gyro.y", "gyro.z"]]
        # rr.send_columns("/gyroscope", indexes=[times], columns=rr.Scalars.columns(scalars=gyro))

        data = channel_df[channel_labels] ## just the data columns

        times = rr.TimeColumn("timestamp", timestamp=channel_df['t'])
        # times = rr.TimeColumn("time_sec", duration=time_sec)
        rr.send_columns(base_path, indexes=[times], columns=rr.Scalars.columns(scalars=data))

    else:
        for i in range(n_samples):
            _set_time_sec(float(time_sec[i]))
            for c in range(n_channels):
                rr.log_scalar(f"{base_path}/{channel_labels[c]}", float(time_series[i, c]))


def stream_xdf_to_rerun_imu_style(data: Union[Tuple[List[Dict], Dict], Any], *, save_path: Optional[Union[Path, str]] = None, spawn: bool = True, step: int = 1, stream_names: Optional[List[str]] = None) -> None:
    """Stream XDF-loaded data into a Rerun recording using IMU-style columnar logging (one entity per stream, multiple scalar columns).

    Mirrors the Rerun IMU signals example: uses rr.send_columns and rr.Scalars.columns so the viewer shows one time-series panel per stream with multiple lines (channels).

    Args:
        data: Either (streams, header) from pyxdf.load_xdf(), or an object with .xdf_streams (e.g. LabRecorderXDF).
        save_path: If set, save recording to this .rrd path.
        spawn: If True, spawn the Rerun viewer.
        step: Downsample to every Nth sample before sending (1 = no downsampling).
        stream_names: If set, only include streams whose name is in this list.
    """
    if isinstance(data, tuple) and len(data) >= 1:
        streams = data[0]
    else:
        streams = getattr(data, "xdf_streams", None)
    if streams is None:
        raise TypeError("data must be (streams, header) or an object with .xdf_streams (e.g. LabRecorderXDF)")

    rr.init("xdf_imu_style", spawn=spawn)
    if save_path is not None:
        rr.save(str(save_path))

    for stream in streams:
        name = stream.get("info", {}).get("name")
        if not name:
            continue
        name = name[0] if isinstance(name, (list, np.ndarray)) else str(name)
        if stream_names is not None and name not in stream_names:
            continue

        time_series = stream.get("time_series")
        if time_series is None or (hasattr(time_series, "__len__") and len(time_series) == 0):
            continue

        time_stamps = np.asarray(stream["time_stamps"], dtype=float)
        if len(time_stamps) == 0:
            continue
        t0 = float(np.nanmin(time_stamps))
        info = stream.get("info") or {}
        nominal_srate = info.get("nominal_srate", [0])
        fs = float(nominal_srate[0]) if nominal_srate else 0.0
        safe_name = _sanitize_entity_name(name)
        base_path = f"xdf/{safe_name}"

        curr_data_modality_type: DataModalityType = DataModalityType.get_stream_name_to_modality_dict()[name]
        known_channel_names = modality_channels_dict.get(curr_data_modality_type.name, ['msg'])

        if fs == 0:
            _stream_markers_to_rerun(stream, base_path, time_stamps, t0, known_channel_names=known_channel_names)
        else:
            _stream_numeric_to_rerun_imu_style(stream, base_path, time_stamps, t0, step, known_channel_names=known_channel_names)
    ## END for stream in streams...


def main() -> None:
    import argparse
    import pyxdf
    parser = argparse.ArgumentParser(description="Stream XDF file data into a Rerun recording.")
    parser.add_argument("xdf_path", type=Path, help="Path to the XDF file")
    parser.add_argument("--save", "-o", type=Path, default=None, help="Save recording to this .rrd path (default: same stem as XDF)")
    parser.add_argument("--no-spawn", action="store_true", help="Do not spawn the Rerun viewer")
    parser.add_argument("--step", type=int, default=1, help="Log every Nth sample (default: 1)")
    args = parser.parse_args()
    path = args.xdf_path.resolve()
    if not path.exists():
        raise SystemExit(f"File not found: {path}")
    save_path = args.save
    if save_path is None:
        save_path = path.with_suffix(".rrd")
    streams, header = pyxdf.load_xdf(str(path), synchronize_clocks=True, handle_clock_resets=True, dejitter_timestamps=False, verbose=False)
    stream_xdf_to_rerun((streams, header), save_path=save_path, spawn=not args.no_spawn, step=args.step)


if __name__ == "__main__":
    main()

