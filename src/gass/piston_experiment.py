"""High-level piston compression experiment API."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .piston import create_random_piston_simulation
from .rendering import export_frames, export_gif, export_mp4


@dataclass(frozen=True)
class PistonExperimentConfig:
    """Configuration for piston compression experiment.

    Field reference:
    - width, height: Initial box size.
    - n_particles: Number of particles in simulation.
    - radius: Particle radius.
    - dt: Simulation time step.
    - n_steps: Number of total simulation steps.
    - record_every: Save one frame every N steps.
    - initial_speed: Initial particle speed magnitude.
    - seed: Random seed for reproducibility.
    - fps: Export frame rate for GIF/MP4.
    - boltzmann_constant: `k_B` used in global temperature formula.
    - dimensions: Dimensions used in temperature formula.
    - piston_speed: Inward piston speed (positive scalar).
    - target_width_ratio: Compression stop ratio in `(0, 1)` relative to initial width.
    - ambient_temperature: Ambient boundary temperature for thermal coupling.
    - wall_thermalization: Wall energy-exchange strength in [0, 1].
    - thermal_boltzmann_constant: `k_B` used by thermal boundary model.
    - annotate_temperature_on_exports: Show/hide temperature text.
    - annotate_width_ratio_on_exports: Show/hide width ratio text (`W/W0`).
    - show_axes_on_exports: Show/hide axes.
    - show_box_on_exports: Show/hide simulation boundary box.
    - show_piston_on_exports: Show/hide highlighted moving piston line.
    - temperature_position: `"above_box"` or `"inside_box"`.
    - temperature_top_margin_ratio: Top margin ratio when text is above box.
    """

    width: float = 10.0
    height: float = 10.0
    n_particles: int = 40
    radius: float = 0.16
    dt: float = 0.005
    n_steps: int = 800
    record_every: int = 1
    initial_speed: float = 1.6
    seed: int | None = 42
    fps: int = 30
    boltzmann_constant: float = 1.0
    dimensions: int = 2
    piston_speed: float = 0.7
    target_width_ratio: float = 0.6
    ambient_temperature: float = 1.0
    wall_thermalization: float = 0.0
    thermal_boltzmann_constant: float = 1.0
    annotate_temperature_on_exports: bool = True
    annotate_width_ratio_on_exports: bool = True
    show_axes_on_exports: bool = True
    show_box_on_exports: bool = True
    show_piston_on_exports: bool = True
    temperature_position: str = "above_box"
    temperature_top_margin_ratio: float = 0.18


@dataclass(frozen=True)
class PistonExperimentOutputs:
    """Artifacts and measurements produced by a piston experiment run."""

    frames_dir: Path
    gif_path: Path
    mp4_path: Path | None
    piston_csv_path: Path | None
    frame_positions: np.ndarray
    frame_temperatures: np.ndarray
    frame_times: np.ndarray
    frame_piston_x: np.ndarray
    frame_width: np.ndarray
    frame_width_ratio: np.ndarray


def _export_piston_csv(
    frame_times: np.ndarray,
    frame_temperatures: np.ndarray,
    frame_piston_x: np.ndarray,
    frame_width: np.ndarray,
    frame_width_ratio: np.ndarray,
    output_path: Path,
) -> Path:
    stacked = np.column_stack(
        [
            frame_times,
            frame_temperatures,
            frame_piston_x,
            frame_width,
            frame_width_ratio,
        ]
    )
    np.savetxt(
        output_path,
        stacked,
        delimiter=",",
        header="time_s,global_temperature,piston_x,current_width,width_ratio",
        comments="",
    )
    return output_path


def run_piston_experiment(
    config: PistonExperimentConfig,
    output_dir: str | Path,
    save_frames: bool = True,
    save_gif: bool = True,
    save_mp4: bool = True,
    save_piston_csv: bool = True,
) -> PistonExperimentOutputs:
    """Run piston compression simulation and export selected artifacts."""
    output_root = Path(output_dir)
    output_root.mkdir(parents=True, exist_ok=True)

    simulation = create_random_piston_simulation(
        n_particles=config.n_particles,
        width=config.width,
        height=config.height,
        radius=config.radius,
        dt=config.dt,
        initial_speed=config.initial_speed,
        piston_speed=config.piston_speed,
        target_width_ratio=config.target_width_ratio,
        seed=config.seed,
        ambient_temperature=config.ambient_temperature,
        wall_thermalization=config.wall_thermalization,
        thermal_boltzmann_constant=config.thermal_boltzmann_constant,
    )
    trace = simulation.run_trace(
        n_steps=config.n_steps,
        record_every=config.record_every,
        boltzmann_constant=config.boltzmann_constant,
        dimensions=config.dimensions,
    )

    frames_dir = output_root / "frames"
    gif_path = output_root / "piston_compression.gif"
    mp4_path = output_root / "piston_compression.mp4"
    piston_csv_path = output_root / "piston_timeseries.csv"

    frame_temperatures = (
        trace.frame_temperatures if config.annotate_temperature_on_exports else None
    )
    frame_width_ratio = (
        trace.frame_width_ratio if config.annotate_width_ratio_on_exports else None
    )
    frame_times_for_overlay = (
        trace.frame_times
        if (frame_temperatures is not None or frame_width_ratio is not None)
        else None
    )

    if save_frames:
        export_frames(
            frame_positions=trace.frame_positions,
            width=config.width,
            height=config.height,
            radius=config.radius,
            output_dir=frames_dir,
            frame_temperatures=frame_temperatures,
            frame_times=frame_times_for_overlay,
            frame_piston_x=trace.frame_piston_x,
            frame_width_ratio=frame_width_ratio,
            show_axes=config.show_axes_on_exports,
            show_box=config.show_box_on_exports,
            show_piston=config.show_piston_on_exports,
            annotate_width_ratio=config.annotate_width_ratio_on_exports,
            temperature_position=config.temperature_position,
            temperature_top_margin_ratio=config.temperature_top_margin_ratio,
        )

    if save_gif:
        export_gif(
            frame_positions=trace.frame_positions,
            width=config.width,
            height=config.height,
            radius=config.radius,
            output_path=gif_path,
            fps=config.fps,
            frame_temperatures=frame_temperatures,
            frame_times=frame_times_for_overlay,
            frame_piston_x=trace.frame_piston_x,
            frame_width_ratio=frame_width_ratio,
            show_axes=config.show_axes_on_exports,
            show_box=config.show_box_on_exports,
            show_piston=config.show_piston_on_exports,
            annotate_width_ratio=config.annotate_width_ratio_on_exports,
            temperature_position=config.temperature_position,
            temperature_top_margin_ratio=config.temperature_top_margin_ratio,
        )

    final_mp4_path: Path | None = None
    if save_mp4:
        try:
            export_mp4(
                frame_positions=trace.frame_positions,
                width=config.width,
                height=config.height,
                radius=config.radius,
                output_path=mp4_path,
                fps=config.fps,
                frame_temperatures=frame_temperatures,
                frame_times=frame_times_for_overlay,
                frame_piston_x=trace.frame_piston_x,
                frame_width_ratio=frame_width_ratio,
                show_axes=config.show_axes_on_exports,
                show_box=config.show_box_on_exports,
                show_piston=config.show_piston_on_exports,
                annotate_width_ratio=config.annotate_width_ratio_on_exports,
                temperature_position=config.temperature_position,
                temperature_top_margin_ratio=config.temperature_top_margin_ratio,
            )
            final_mp4_path = mp4_path
        except RuntimeError:
            final_mp4_path = None

    final_csv_path: Path | None = None
    if save_piston_csv:
        final_csv_path = _export_piston_csv(
            frame_times=trace.frame_times,
            frame_temperatures=trace.frame_temperatures,
            frame_piston_x=trace.frame_piston_x,
            frame_width=trace.frame_width,
            frame_width_ratio=trace.frame_width_ratio,
            output_path=piston_csv_path,
        )

    return PistonExperimentOutputs(
        frames_dir=frames_dir,
        gif_path=gif_path,
        mp4_path=final_mp4_path,
        piston_csv_path=final_csv_path,
        frame_positions=trace.frame_positions,
        frame_temperatures=trace.frame_temperatures,
        frame_times=trace.frame_times,
        frame_piston_x=trace.frame_piston_x,
        frame_width=trace.frame_width,
        frame_width_ratio=trace.frame_width_ratio,
    )
