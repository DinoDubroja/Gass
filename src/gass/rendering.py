"""Rendering and export utilities for simulation frames."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import animation
from matplotlib.patches import Circle
from matplotlib.patches import Rectangle


def _create_canvas(
    width: float,
    height: float,
    facecolor: str = "#f8fafc",
    show_axes: bool = True,
    top_margin_ratio: float = 0.02,
):
    total_height = height * (1.0 + top_margin_ratio)
    ratio = total_height / width
    fig, ax = plt.subplots(figsize=(7.0, 7.0 * ratio))
    fig.patch.set_facecolor(facecolor)
    ax.set_facecolor(facecolor)
    ax.set_xlim(0.0, width)
    ax.set_ylim(0.0, total_height)
    ax.set_aspect("equal", adjustable="box")
    if show_axes:
        ax.set_title("2D Hard-Sphere Gas", pad=10)
        ax.set_xlabel("x")
        ax.set_ylabel("y")
    else:
        ax.axis("off")
    return fig, ax


def _validate_temperature_position(temperature_position: str) -> None:
    if temperature_position not in {"above_box", "inside_box"}:
        raise ValueError(
            "temperature_position must be either 'above_box' or 'inside_box'"
        )


def _validate_series_length(
    series: np.ndarray | None,
    n_frames: int,
    name: str,
) -> None:
    if series is not None and len(series) != n_frames:
        raise ValueError(f"{name} length must match number of frames")


def _overlay_label(
    frame_idx: int,
    frame_temperatures: np.ndarray | None,
    frame_times: np.ndarray | None,
    frame_width_ratio: np.ndarray | None,
) -> str:
    parts: list[str] = []
    if frame_times is not None:
        parts.append(f"t={frame_times[frame_idx]:.3f} s")
    if frame_temperatures is not None:
        parts.append(f"T={frame_temperatures[frame_idx]:.4f}")
    if frame_width_ratio is not None:
        parts.append(f"W/W0={frame_width_ratio[frame_idx]:.4f}")
    return " | ".join(parts)


def _add_graphical_box(
    ax,
    current_width: float,
    height: float,
    show_box: bool,
) -> Rectangle | None:
    if not show_box:
        return None
    box_patch = Rectangle(
        (0.0, 0.0),
        current_width,
        height,
        fill=False,
        edgecolor="#0f172a",
        linewidth=1.8,
    )
    ax.add_patch(box_patch)
    return box_patch


def _build_animation(
    frame_positions: np.ndarray,
    width: float,
    height: float,
    radius: float,
    frame_temperatures: np.ndarray | None = None,
    frame_times: np.ndarray | None = None,
    frame_piston_x: np.ndarray | None = None,
    frame_width_ratio: np.ndarray | None = None,
    show_axes: bool = True,
    show_box: bool = True,
    show_piston: bool = False,
    annotate_width_ratio: bool = False,
    temperature_position: str = "above_box",
    temperature_top_margin_ratio: float = 0.18,
):
    if frame_positions.ndim != 3 or frame_positions.shape[2] != 2:
        raise ValueError("frame_positions must have shape (n_frames, n_particles, 2)")
    n_frames = frame_positions.shape[0]
    _validate_series_length(frame_temperatures, n_frames, "frame_temperatures")
    _validate_series_length(frame_times, n_frames, "frame_times")
    _validate_series_length(frame_piston_x, n_frames, "frame_piston_x")
    _validate_series_length(frame_width_ratio, n_frames, "frame_width_ratio")
    _validate_temperature_position(temperature_position)
    if annotate_width_ratio and frame_width_ratio is None:
        raise ValueError(
            "frame_width_ratio must be provided when annotate_width_ratio=True"
        )
    if show_piston and frame_piston_x is None:
        raise ValueError("frame_piston_x must be provided when show_piston=True")

    reserve_top = 0.02
    has_overlay = (frame_temperatures is not None) or annotate_width_ratio
    if has_overlay and temperature_position == "above_box":
        reserve_top = temperature_top_margin_ratio

    fig, ax = _create_canvas(
        width=width,
        height=height,
        show_axes=show_axes,
        top_margin_ratio=reserve_top,
    )

    box_patch = _add_graphical_box(
        ax=ax,
        current_width=(
            float(frame_piston_x[0]) if frame_piston_x is not None else width
        ),
        height=height,
        show_box=show_box,
    )

    piston_line = None
    if show_piston:
        x0 = float(frame_piston_x[0])
        line_list = ax.plot(
            [x0, x0],
            [0.0, height],
            color="#dc2626",
            linewidth=2.0,
        )
        piston_line = line_list[0]

    circles: list[Circle] = []
    initial_positions = frame_positions[0]
    for x, y in initial_positions:
        patch = Circle((float(x), float(y)), radius=radius, facecolor="#2563eb", edgecolor="#0f172a", lw=0.6)
        ax.add_patch(patch)
        circles.append(patch)

    overlay_text = None
    if has_overlay:
        label = _overlay_label(
            frame_idx=0,
            frame_temperatures=frame_temperatures,
            frame_times=frame_times,
            frame_width_ratio=(
                frame_width_ratio if annotate_width_ratio else None
            ),
        )
        if temperature_position == "above_box":
            overlay_text = ax.text(
                0.5 * width,
                height + 0.5 * reserve_top * height,
                label,
                transform=ax.transData,
                va="center",
                ha="center",
                fontsize=11,
                color="#0f172a",
                clip_on=False,
            )
        else:
            overlay_text = ax.text(
                0.02,
                0.98,
                label,
                transform=ax.transAxes,
                va="top",
                ha="left",
                fontsize=10,
                color="#0f172a",
                bbox={
                    "facecolor": "white",
                    "alpha": 0.8,
                    "edgecolor": "none",
                    "pad": 3.0,
                },
            )

    def update(frame_idx: int):
        frame = frame_positions[frame_idx]
        for circle, (x, y) in zip(circles, frame):
            circle.center = (float(x), float(y))
        artists = list(circles)
        if box_patch is not None and frame_piston_x is not None:
            box_patch.set_width(float(frame_piston_x[frame_idx]))
            artists.append(box_patch)
        if piston_line is not None:
            x = float(frame_piston_x[frame_idx])
            piston_line.set_xdata([x, x])
            artists.append(piston_line)
        if overlay_text is not None:
            overlay_text.set_text(
                _overlay_label(
                    frame_idx=frame_idx,
                    frame_temperatures=frame_temperatures,
                    frame_times=frame_times,
                    frame_width_ratio=(
                        frame_width_ratio if annotate_width_ratio else None
                    ),
                )
            )
            artists.append(overlay_text)
        return artists

    anim = animation.FuncAnimation(
        fig,
        update,
        frames=n_frames,
        interval=10,
        blit=True,
    )
    return fig, anim


def export_frames(
    frame_positions: np.ndarray,
    width: float,
    height: float,
    radius: float,
    output_dir: str | Path,
    dpi: int = 120,
    prefix: str = "frame",
    frame_temperatures: np.ndarray | None = None,
    frame_times: np.ndarray | None = None,
    frame_piston_x: np.ndarray | None = None,
    frame_width_ratio: np.ndarray | None = None,
    show_axes: bool = True,
    show_box: bool = True,
    show_piston: bool = False,
    annotate_width_ratio: bool = False,
    temperature_position: str = "above_box",
    temperature_top_margin_ratio: float = 0.18,
) -> Path:
    """Export one PNG per frame and return output directory."""
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    n_frames = frame_positions.shape[0]
    _validate_series_length(frame_temperatures, n_frames, "frame_temperatures")
    _validate_series_length(frame_times, n_frames, "frame_times")
    _validate_series_length(frame_piston_x, n_frames, "frame_piston_x")
    _validate_series_length(frame_width_ratio, n_frames, "frame_width_ratio")
    _validate_temperature_position(temperature_position)
    if annotate_width_ratio and frame_width_ratio is None:
        raise ValueError(
            "frame_width_ratio must be provided when annotate_width_ratio=True"
        )
    if show_piston and frame_piston_x is None:
        raise ValueError("frame_piston_x must be provided when show_piston=True")

    reserve_top = 0.02
    has_overlay = (frame_temperatures is not None) or annotate_width_ratio
    if has_overlay and temperature_position == "above_box":
        reserve_top = temperature_top_margin_ratio

    fig, ax = _create_canvas(
        width=width,
        height=height,
        show_axes=show_axes,
        top_margin_ratio=reserve_top,
    )
    box_patch = _add_graphical_box(
        ax=ax,
        current_width=(
            float(frame_piston_x[0]) if frame_piston_x is not None else width
        ),
        height=height,
        show_box=show_box,
    )

    piston_line = None
    if show_piston:
        x0 = float(frame_piston_x[0])
        line_list = ax.plot(
            [x0, x0],
            [0.0, height],
            color="#dc2626",
            linewidth=2.0,
        )
        piston_line = line_list[0]
    circles: list[Circle] = []
    for x, y in frame_positions[0]:
        patch = Circle((float(x), float(y)), radius=radius, facecolor="#2563eb", edgecolor="#0f172a", lw=0.6)
        ax.add_patch(patch)
        circles.append(patch)

    overlay_text = None
    if has_overlay:
        label = _overlay_label(
            frame_idx=0,
            frame_temperatures=frame_temperatures,
            frame_times=frame_times,
            frame_width_ratio=(
                frame_width_ratio if annotate_width_ratio else None
            ),
        )
        if temperature_position == "above_box":
            overlay_text = ax.text(
                0.5 * width,
                height + 0.5 * reserve_top * height,
                label,
                transform=ax.transData,
                va="center",
                ha="center",
                fontsize=11,
                color="#0f172a",
                clip_on=False,
            )
        else:
            overlay_text = ax.text(
                0.02,
                0.98,
                label,
                transform=ax.transAxes,
                va="top",
                ha="left",
                fontsize=10,
                color="#0f172a",
                bbox={
                    "facecolor": "white",
                    "alpha": 0.8,
                    "edgecolor": "none",
                    "pad": 3.0,
                },
            )

    for frame_idx, frame in enumerate(frame_positions):
        for circle, (x, y) in zip(circles, frame):
            circle.center = (float(x), float(y))
        if box_patch is not None and frame_piston_x is not None:
            box_patch.set_width(float(frame_piston_x[frame_idx]))
        if piston_line is not None:
            x = float(frame_piston_x[frame_idx])
            piston_line.set_xdata([x, x])
        if overlay_text is not None:
            overlay_text.set_text(
                _overlay_label(
                    frame_idx=frame_idx,
                    frame_temperatures=frame_temperatures,
                    frame_times=frame_times,
                    frame_width_ratio=(
                        frame_width_ratio if annotate_width_ratio else None
                    ),
                )
            )
        filename = output_path / f"{prefix}_{frame_idx:05d}.png"
        fig.savefig(filename, dpi=dpi, bbox_inches="tight")

    plt.close(fig)
    return output_path


def export_gif(
    frame_positions: np.ndarray,
    width: float,
    height: float,
    radius: float,
    output_path: str | Path,
    fps: int = 30,
    dpi: int = 120,
    frame_temperatures: np.ndarray | None = None,
    frame_times: np.ndarray | None = None,
    frame_piston_x: np.ndarray | None = None,
    frame_width_ratio: np.ndarray | None = None,
    show_axes: bool = True,
    show_box: bool = True,
    show_piston: bool = False,
    annotate_width_ratio: bool = False,
    temperature_position: str = "above_box",
    temperature_top_margin_ratio: float = 0.18,
) -> Path:
    """Export animation as GIF using Pillow writer."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    fig, anim = _build_animation(
        frame_positions=frame_positions,
        width=width,
        height=height,
        radius=radius,
        frame_temperatures=frame_temperatures,
        frame_times=frame_times,
        frame_piston_x=frame_piston_x,
        frame_width_ratio=frame_width_ratio,
        show_axes=show_axes,
        show_box=show_box,
        show_piston=show_piston,
        annotate_width_ratio=annotate_width_ratio,
        temperature_position=temperature_position,
        temperature_top_margin_ratio=temperature_top_margin_ratio,
    )
    writer = animation.PillowWriter(fps=fps)
    anim.save(out, writer=writer, dpi=dpi)
    plt.close(fig)
    return out


def export_mp4(
    frame_positions: np.ndarray,
    width: float,
    height: float,
    radius: float,
    output_path: str | Path,
    fps: int = 30,
    dpi: int = 120,
    frame_temperatures: np.ndarray | None = None,
    frame_times: np.ndarray | None = None,
    frame_piston_x: np.ndarray | None = None,
    frame_width_ratio: np.ndarray | None = None,
    show_axes: bool = True,
    show_box: bool = True,
    show_piston: bool = False,
    annotate_width_ratio: bool = False,
    temperature_position: str = "above_box",
    temperature_top_margin_ratio: float = 0.18,
) -> Path:
    """Export animation as MP4 using ffmpeg."""
    if not animation.writers.is_available("ffmpeg"):
        raise RuntimeError(
            "ffmpeg is not available on this system. "
            "Install ffmpeg to enable MP4 export."
        )

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    fig, anim = _build_animation(
        frame_positions=frame_positions,
        width=width,
        height=height,
        radius=radius,
        frame_temperatures=frame_temperatures,
        frame_times=frame_times,
        frame_piston_x=frame_piston_x,
        frame_width_ratio=frame_width_ratio,
        show_axes=show_axes,
        show_box=show_box,
        show_piston=show_piston,
        annotate_width_ratio=annotate_width_ratio,
        temperature_position=temperature_position,
        temperature_top_margin_ratio=temperature_top_margin_ratio,
    )
    writer = animation.FFMpegWriter(fps=fps, codec="libx264", bitrate=2000)
    anim.save(out, writer=writer, dpi=dpi)
    plt.close(fig)
    return out
