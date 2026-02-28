from pathlib import Path

import numpy as np
import pytest

from gass.rendering import export_frames


def test_export_frames_supports_hidden_axes_and_box(tmp_path: Path) -> None:
    frame_positions = np.array(
        [
            [[1.0, 1.0], [2.0, 2.0]],
            [[1.2, 1.1], [1.9, 2.1]],
        ],
        dtype=float,
    )
    out_dir = export_frames(
        frame_positions=frame_positions,
        width=3.0,
        height=3.0,
        radius=0.1,
        output_dir=tmp_path / "frames",
        frame_temperatures=np.array([1.0, 1.1], dtype=float),
        frame_times=np.array([0.0, 0.1], dtype=float),
        show_axes=False,
        show_box=False,
        temperature_position="above_box",
    )
    assert (out_dir / "frame_00000.png").exists()
    assert (out_dir / "frame_00001.png").exists()


def test_export_frames_rejects_invalid_temperature_position(tmp_path: Path) -> None:
    frame_positions = np.array([[[1.0, 1.0]]], dtype=float)
    with pytest.raises(ValueError):
        export_frames(
            frame_positions=frame_positions,
            width=2.0,
            height=2.0,
            radius=0.1,
            output_dir=tmp_path / "frames",
            frame_temperatures=np.array([1.0], dtype=float),
            temperature_position="top",
        )


def test_export_frames_supports_piston_boundary_and_width_ratio(tmp_path: Path) -> None:
    frame_positions = np.array(
        [
            [[0.8, 1.0], [2.0, 1.8]],
            [[1.0, 1.1], [1.8, 1.9]],
        ],
        dtype=float,
    )
    out_dir = export_frames(
        frame_positions=frame_positions,
        width=3.0,
        height=3.0,
        radius=0.1,
        output_dir=tmp_path / "piston_frames",
        frame_temperatures=np.array([1.0, 1.2], dtype=float),
        frame_times=np.array([0.0, 0.1], dtype=float),
        frame_piston_x=np.array([3.0, 2.7], dtype=float),
        frame_width_ratio=np.array([1.0, 0.9], dtype=float),
        show_axes=False,
        show_box=True,
        show_piston=True,
        annotate_width_ratio=True,
        temperature_position="above_box",
    )
    assert (out_dir / "frame_00000.png").exists()
    assert (out_dir / "frame_00001.png").exists()


def test_export_frames_rejects_mismatched_piston_series_length(tmp_path: Path) -> None:
    frame_positions = np.array(
        [
            [[1.0, 1.0]],
            [[1.1, 1.0]],
        ],
        dtype=float,
    )
    with pytest.raises(ValueError):
        export_frames(
            frame_positions=frame_positions,
            width=2.0,
            height=2.0,
            radius=0.1,
            output_dir=tmp_path / "frames",
            frame_piston_x=np.array([2.0], dtype=float),
            show_piston=True,
        )
