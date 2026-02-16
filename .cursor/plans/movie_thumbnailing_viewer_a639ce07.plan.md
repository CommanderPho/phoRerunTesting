---
name: Movie thumbnailing viewer
overview: Add a new converter in `converters/` that takes a pandas DataFrame of video file metadata, logs video intervals on a Rerun timeline (as time-ranged presence and thumbnails), and logs each video's frames over its time range so scrubbing the timeline shows the corresponding video. Uses existing Rerun patterns (timeline, Images, blueprints) and optional opencv/av for decoding.
todos: []
isProject: false
---

# Movie thumbnailing viewer (Rerun)

## Goal

Implement a performant movie thumbnailing viewer in `converters/` that:

- Accepts a **DataFrame of video file metadata** (paths, start/end times).
- Displays each video as **intervals on the timeline** (visible as segments).
- Makes each video **viewable on the timeline** when the user scrubs to its time range (no custom “click” in Rerun; scrubbing is the interaction).

## Expected DataFrame contract

The viewer will assume a DataFrame with at least:

- **Path**: column name `path` or `file_path` (str or `Path`) — path to the video file.
- **Time range**: either `start_time` and `end_time` (seconds), or `start_time` and `duration` (seconds).

Optional: `name` / `label` for display, `thumbnail_path` to skip decoding one frame.

All times will be interpreted as a single continuous timeline (e.g. experiment time or session time).

## Architecture

```mermaid
flowchart LR
  subgraph input [Input]
    DF[DataFrame video metadata]
  end
  subgraph logging [Rerun logging]
    Intervals[Interval lanes Scalars]
    Thumbs[Thumbnail Images]
    Frames[Video frames per interval]
  end
  subgraph viewer [Rerun viewer]
    TimeSeries[TimeSeriesView intervals]
    ImageView[Spatial2DView video]
  end
  DF --> Intervals
  DF --> Thumbs
  DF --> Frames
  Intervals --> TimeSeries
  Thumbs --> ImageView
  Frames --> ImageView
```



- **Intervals on timeline**: Log one scalar series per video (entity path e.g. `videos/intervals/video_0`, `video_1`, …) with value `1` at interval start and end (and optionally a point just outside with value `0`) so the TimeSeriesView shows horizontal “presence” segments. Alternative: a single BarChart with `abscissa` = start times and `widths` = durations for a compact bar view; BarChart is not timeline-scrubbable, so Scalars are better for timeline sync.
- **Thumbnails**: For each row, decode one frame (e.g. first or middle) and log as `rr.Image(...).compress(jpeg_quality=75)` at the interval’s start time under an entity like `videos/thumbnails/video_0`, so the timeline has a visual anchor.
- **Video on timeline**: For each video, decode frames at a configurable playback FPS (e.g. 5–10) and log them to e.g. `videos/playback/video_0` with `rr.set_time(timeline, duration=start_time + frame_index * dt)`. Then when the user scrubs to that range, the Image view shows that video. Performance: limit FPS and use JPEG compression; optionally allow “thumbnails only” mode (no full playback logging) for many/long videos.

## Key files and patterns

- **New module**: `[converters/video_thumbnail_viewer.py](converters/video_thumbnail_viewer.py)` (or `movie_thumbnail_viewer.py`).
- **Reuse**: Same patterns as `[converters/xdf_visualizer.py](converters/xdf_visualizer.py)`: `rr.init(..., spawn=...)`, single timeline (e.g. `time_sec`), optional `save_path`, blueprint with `rrb.TimeSeriesView` and `rrb.Spatial2DView` (or `rrb.Horizontal`/`rrb.Vertical` to stack interval lane + video).
- **Rerun APIs**: `rr.set_time(timeline, duration=...)`, `rr.log(path, rr.Scalars(...))` for intervals, `rr.log(path, rr.Image(...).compress(jpeg_quality=75))` for thumbnails and frames (see [Context7 / rerun: log video frames](https://www.rerun.io/docs)).

## Implementation plan

1. **Add `converters/video_thumbnail_viewer.py**`
  - **DataFrame validation**: Normalize columns (`path`/`file_path`, `start_time`, `end_time` or `duration`), resolve paths, compute `start_time`/`end_time` if only duration given.
  - **Timeline intervals**: For each row, log Scalars at `start_time` and `end_time` with value 1 (and 0 at start-ε and end+ε if desired) under `videos/intervals/<name_or_idx>`, using a single timeline (e.g. `time_sec`).
  - **Thumbnails**: For each video, decode one frame (opencv `VideoCapture` or `av`) and log at `start_time` to `videos/thumbnails/<name_or_idx>`.
  - **Playback (optional)**: If enabled, decode video at reduced FPS and log frames to `videos/playback/<name_or_idx>` with times in `[start_time, end_time]`. Make this configurable (e.g. `log_playback=True`, `playback_fps=10`) and document performance impact.
  - **Blueprint**: Build layout with `rrb.TimeSeriesView(origin="videos/intervals", ...)` and `rrb.Spatial2DView` (or appropriate view for images) for `videos/thumbnails` and `videos/playback` so the same timeline drives both interval lane and video.
  - **Entry point**: e.g. `visualize_video_intervals(video_df, *, timeline_name="time_sec", spawn=True, save_path=None, log_playback=True, playback_fps=10, thumbnail_fps=1, application_id="video_thumbnail_viewer", **rr_init_kwargs)`.
2. **Dependencies**
  - Use the existing optional extra `**video**` (opencv-python) from `[pyproject.toml](pyproject.toml)` for decoding, or add `av` if you prefer. Document that the viewer requires one of these for thumbnail/frame extraction.
3. **Export**
  - In `[converters/__init__.py](converters/__init__.py)`, import and export the new function (e.g. `visualize_video_intervals`) and add it to `__all__`.
4. **Performance and robustness**
  - **Performance**: Thumbnail = one frame per file. Playback = cap FPS (e.g. 10), optionally cap resolution (e.g. max width 640), use `rr.Image(...).compress(jpeg_quality=75)`. For large datasets, support “thumbnails only” (no playback) and document it.
  - **Robustness**: Skip missing files with a warning; validate dataframe columns and types at entry; keep function and class signatures on a single line per project rules.

## “When clicked open that video”

Rerun does not support custom click handlers in the viewer. “Open for viewing” is implemented by **logging each video’s frames over its time range** so that **scrubbing the timeline** to that range shows that video in the Image view. Optionally, a short note in the docstring or README can mention that a separate UI (e.g. notebook widget or list of intervals) could be used to “jump” the timeline to a selected interval for the same effect as “click to open.”

## Optional follow-ups (out of scope for initial plan)

- Lazy loading: only log playback for the “selected” interval (would require an external selector and re-logging).
- BarChart as an alternative interval visualization (static, not timeline-synced).
- Support for `thumbnail_path` column to avoid decoding when a pre-generated thumbnail file exists.

