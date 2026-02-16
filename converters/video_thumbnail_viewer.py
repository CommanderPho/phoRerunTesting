"""
Movie thumbnailing viewer using Rerun: display video file intervals on a timeline and scrub to view.

Accepts a pandas DataFrame of video metadata (path, start_time, end_time or duration). Logs each
video as an interval on the timeline, a thumbnail at interval start, and optionally full playback
frames over the interval so scrubbing shows the video. Requires opencv-python (install with
uv sync --all-extras or uv add 'phoreruntesting[video]') for thumbnail/frame extraction.

Usage:
    from converters.video_thumbnail_viewer import visualize_video_intervals
    # With standard names:
    df = pd.DataFrame({"path": ["a.mp4", "b.mp4"], "start_time": [0.0, 10.0], "end_time": [5.0, 20.0]})
    # Or with video_info columns: video_file_path, t_start, t_duration, label (optional)
    visualize_video_intervals(df, spawn=True, log_playback=True, playback_fps=10)
"""

from pathlib import Path
import re
import warnings
from typing import Any, Dict, List, Optional, Union

import numpy as np
import pandas as pd
import rerun as rr

try:
    import cv2
except ImportError:
    cv2 = None


def _sanitize_entity_name(name: str) -> str:
    """Replace non-alphanumeric chars with underscore for Rerun entity paths."""
    return re.sub(r"[^a-zA-Z0-9_]", "_", name) or "video"


def _normalize_video_df(df: pd.DataFrame) -> pd.DataFrame:
    """Validate and normalize video metadata DataFrame. Returns a copy with path, start_time, end_time, and optional name.
    Accepts columns: video_file_path or file_path or path; t_start or start_time; t_duration or duration or end_time; label for name."""
    if df is None or df.empty:
        raise ValueError("video_df must be a non-empty DataFrame")
    out = df.copy()
    if "path" not in out.columns:
        if "video_file_path" in out.columns:
            out = out.rename(columns={"video_file_path": "path"})
        elif "file_path" in out.columns:
            out = out.rename(columns={"file_path": "path"})
    if "path" not in out.columns:
        raise ValueError("DataFrame must have a 'path', 'video_file_path', or 'file_path' column")
    if "start_time" not in out.columns:
        if "t_start" in out.columns:
            ser = out["t_start"]
            numeric = pd.to_numeric(ser, errors="coerce")
            if numeric.notna().all():
                out["start_time"] = numeric.astype(float)
            else:
                ts = pd.to_datetime(ser)
                out["start_time"] = (ts - ts.min()).dt.total_seconds().astype(float)
        else:
            raise ValueError("DataFrame must have a 'start_time' or 't_start' column")
    if "end_time" not in out.columns:
        if "t_duration" in out.columns:
            dur = out["t_duration"]
            dur_numeric = pd.to_numeric(dur, errors="coerce")
            if dur_numeric.notna().all():
                out["end_time"] = out["start_time"] + dur_numeric.astype(float)
            else:
                out["end_time"] = out["start_time"] + pd.to_timedelta(dur).dt.total_seconds().astype(float)
        elif "duration" in out.columns:
            out["end_time"] = out["start_time"] + out["duration"].astype(float)
        else:
            raise ValueError("DataFrame must have 'end_time', 't_duration', or 'duration' column")
    out["path"] = out["path"].apply(lambda p: Path(p).resolve() if p else None)
    if "name" not in out.columns and "label" in out.columns:
        out["name"] = out["label"].astype(str)
    elif "name" not in out.columns:
        out["name"] = [f"video_{i}" for i in range(len(out))]
    else:
        out["name"] = out["name"].astype(str)
    return out


def _video_entity_id(row: pd.Series, index: int) -> str:
    """Return a safe entity path segment for this row."""
    return _sanitize_entity_name(str(row["name"])) or f"video_{index}"


def _set_time(timeline_name: str, t_sec: float) -> None:
    if hasattr(rr, "set_time"):
        rr.set_time(timeline_name, duration=t_sec)
    else:
        rr.set_time_seconds(timeline_name, t_sec)


def _decode_frame_at_time(video_path: Path, time_sec: float, max_width: Optional[int] = 640) -> Optional[np.ndarray]:
    """Decode one frame from video at given time (seconds). Returns RGB numpy array (H,W,3) or None."""
    if cv2 is None:
        return None
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return None
    fps = cap.get(cv2.CAP_PROP_FPS) or 1.0
    frame_idx = int(time_sec * fps)
    cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, frame_idx))
    ret, frame = cap.read()
    cap.release()
    if not ret or frame is None:
        return None
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    if max_width and rgb.shape[1] > max_width:
        scale = max_width / rgb.shape[1]
        new_w = max_width
        new_h = int(rgb.shape[0] * scale)
        rgb = cv2.resize(rgb, (new_w, new_h), interpolation=cv2.INTER_AREA)
    return rgb


def _decode_frames(video_path: Path, start_sec: float, end_sec: float, fps: float, max_width: Optional[int] = 640) -> List[tuple]:
    """Decode frames in [start_sec, end_sec] at given fps. Returns list of (t_sec, rgb_array)."""
    if cv2 is None:
        return []
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return []
    video_fps = cap.get(cv2.CAP_PROP_FPS) or 1.0
    duration_sec = end_sec - start_sec
    n_frames = max(1, int(duration_sec * fps))
    frame_times = [start_sec + i / fps for i in range(n_frames)]
    result = []
    for t in frame_times:
        frame_idx = int((t - start_sec) * video_fps)
        cap.set(cv2.CAP_PROP_POS_FRAMES, min(frame_idx, int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) - 1))
        ret, frame = cap.read()
        if not ret or frame is None:
            break
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        if max_width and rgb.shape[1] > max_width:
            scale = max_width / rgb.shape[1]
            new_h = int(rgb.shape[0] * scale)
            rgb = cv2.resize(rgb, (max_width, new_h), interpolation=cv2.INTER_AREA)
        result.append((t, rgb))
    cap.release()
    return result


def _log_interval_scalars(interval_path: str, start_time: float, end_time: float, timeline_name: str, epsilon: float = 1e-6) -> None:
    """Log presence scalar: 0 before start, 1 during interval, 0 after end."""
    _set_time(timeline_name, start_time - epsilon)
    rr.log(interval_path, rr.Scalars(0.0))
    _set_time(timeline_name, start_time)
    rr.log(interval_path, rr.Scalars(1.0))
    _set_time(timeline_name, end_time)
    rr.log(interval_path, rr.Scalars(1.0))
    _set_time(timeline_name, end_time + epsilon)
    rr.log(interval_path, rr.Scalars(0.0))


def _build_blueprint() -> Any:
    """Build default blueprint: TimeSeriesView for intervals + Spatial2DView for video."""
    try:
        import rerun.blueprint as rrb
    except ImportError:
        return None
    return rrb.Blueprint(
        rrb.Vertical(
            rrb.TimeSeriesView(origin="videos/intervals", name="Video intervals"),
            rrb.Spatial2DView(origin="videos", name="Video"),
            row_shares=[1, 2],
        ),
    )


def visualize_video_intervals(
    video_df: pd.DataFrame,
    *,
    timeline_name: str = "time_sec",
    spawn: bool = True,
    save_path: Optional[Union[Path, str]] = None,
    log_playback: bool = True,
    playback_fps: float = 10.0,
    thumbnail_max_width: Optional[int] = 640,
    playback_max_width: Optional[int] = 640,
    application_id: str = "video_thumbnail_viewer",
    default_blueprint: Optional[Any] = None,
    **rr_init_kwargs: Any,
) -> Optional[Path]:
    """Display video file intervals on a Rerun timeline with thumbnails and optional playback.

    Expects a DataFrame with columns: path or video_file_path or file_path; start_time or t_start;
    end_time or t_duration or duration. Optional: name or label for display. All times in seconds.
    Scrubbing the timeline to an interval shows that video (if log_playback=True). Requires
    opencv-python for decoding; install with: uv add 'phoreruntesting[video]' or uv sync --all-extras.

    Args:
        video_df: DataFrame of video metadata (path, start_time, end_time or duration).
        timeline_name: Rerun timeline name (e.g. time_sec).
        spawn: If True, spawn the Rerun viewer.
        save_path: If set, save recording to this .rrd path after logging.
        log_playback: If True, decode and log video frames over each interval (can be slow for many/long videos).
        playback_fps: Frames per second when logging playback (lower = faster, less smooth).
        thumbnail_max_width: Max width for thumbnail images (None = no resize).
        playback_max_width: Max width for playback frames (None = no resize).
        application_id: Rerun application ID.
        default_blueprint: Optional blueprint; if None, a default interval + video layout is used.
        **rr_init_kwargs: Extra kwargs passed to rr.init.

    Returns:
        save_path if save_path was set and save succeeded, else None.
    """
    if cv2 is None:
        raise ImportError("opencv-python is required for video decoding. Install with: uv add 'phoreruntesting[video]' or pip install opencv-python")
    df = _normalize_video_df(video_df)
    init_kw: Dict[str, Any] = dict(rr_init_kwargs)
    blueprint = default_blueprint if default_blueprint is not None else _build_blueprint()
    if blueprint is not None:
        init_kw["default_blueprint"] = blueprint
    rr.init(application_id, spawn=spawn, **init_kw)
    for i, (_, row) in enumerate(df.iterrows()):
        path = row["path"]
        if path is None or not Path(path).exists():
            warnings.warn(f"Video file not found or missing path, skipping: {path}", UserWarning, stacklevel=2)
            continue
        path = Path(path)
        start_time = float(row["start_time"])
        end_time = float(row["end_time"])
        entity_id = _video_entity_id(row, i)
        interval_path = f"videos/intervals/{entity_id}"
        _log_interval_scalars(interval_path, start_time, end_time, timeline_name)
        thumb_path = f"videos/thumbnails/{entity_id}"
        thumb_time = start_time
        frame_img = _decode_frame_at_time(path, 0.0, max_width=thumbnail_max_width)
        if frame_img is not None:
            _set_time(timeline_name, thumb_time)
            rr.log(thumb_path, rr.Image(frame_img).compress(jpeg_quality=75))
        else:
            warnings.warn(f"Could not decode thumbnail for {path}", UserWarning, stacklevel=2)
        if log_playback:
            playback_path = f"videos/playback/{entity_id}"
            for t_sec, rgb in _decode_frames(path, 0.0, end_time - start_time, playback_fps, max_width=playback_max_width):
                _set_time(timeline_name, start_time + t_sec)
                rr.log(playback_path, rr.Image(rgb).compress(jpeg_quality=75))
    if save_path is not None:
        out = Path(save_path).resolve()
        rr.save(str(out))
        return out
    return None
