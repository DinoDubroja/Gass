"""Experiment orchestration API for box simulation experiments."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .rendering import export_frames, export_gif, export_mp4
from .simulation import create_random_simulation


@dataclass(frozen=True)
class ExperimentConfig:
    """Configuration for one simulation run and export job.

    Field reference:
    - width, height: Box size in simulation length units.
    - n_particles: Number of particles in the box.
    - radius: Particle radius (all particles are equal-size in this phase).
    - dt: Simulation time step per integration update.
    - n_steps: Number of simulation steps to run.
    - record_every: Save one frame every N steps (1 means every step).
    - initial_speed: Initial speed magnitude used for random velocity sampling.
    - seed: RNG seed for reproducible initial state (`None` = random seed).
    - fps: Playback/export frame rate for GIF/MP4.
    - boltzmann_constant: `k_B` used in `T = m*<v^2>/(d*k_B)`.
    - dimensions: Effective dimensions used in temperature equation (2 by default).
    - annotate_temperature_on_exports: Draw temperature label on exported visuals.
    - ambient_temperature: Ambient boundary temperature used for thermal wall coupling.
    - wall_thermalization: Boundary coupling strength in [0, 1] (0 = elastic).
    - thermal_boltzmann_constant: `k_B` used by thermal boundary sampling.
    - temperature_position: `"above_box"` or `"inside_box"`.
    - temperature_top_margin_ratio: Extra top space ratio used for `"above_box"` text.
    - show_axes_on_exports: Show/hide axis lines, ticks, labels.
    - show_box_on_exports: Show/hide graphical boundary rectangle.
    """

    width: float = 10.0  # Physical box width.
    height: float = 10.0  # Physical box height.
    n_particles: int = 40  # Number of simulated particles.
    radius: float = 0.16  # Radius of each hard-sphere particle.
    dt: float = 0.005  # Time increment per simulation step.
    n_steps: int = 600  # Total number of simulation steps.
    record_every: int = 1  # Record one frame every N steps.
    initial_speed: float = 1.6  # Initial speed magnitude for sampled velocities.
    seed: int | None = 42  # Random seed for reproducible initialization.
    fps: int = 30  # Export frame rate for GIF/MP4.
    boltzmann_constant: float = 1.0  # k_B used in the temperature formula.
    dimensions: int = 2  # Dimensionality used in temperature formula.
    annotate_temperature_on_exports: bool = True  # Show temperature text in outputs.
    ambient_temperature: float = 1.0  # Constant ambient boundary temperature.
    wall_thermalization: float = 0.0  # Wall energy-exchange strength [0,1].
    thermal_boltzmann_constant: float = 1.0  # k_B used by thermal wall model.
    temperature_position: str = "above_box"  # "above_box" or "inside_box".
    temperature_top_margin_ratio: float = 0.18  # Extra top space for above-box text.
    show_axes_on_exports: bool = True  # Show/hide axis ticks, labels, and frame.
    show_box_on_exports: bool = True  # Show/hide dedicated box rectangle.


@dataclass(frozen=True)
class ExperimentOutputs:
    """Output artifacts and recorded measurements from one run.

    Field reference:
    - frames_dir: Directory containing exported PNG sequence.
    - gif_path: Path to GIF output.
    - mp4_path: Path to MP4 output (`None` if ffmpeg is unavailable).
    - frame_positions: Recorded particle positions with shape `(n_frames, n_particles, 2)`.
    - frame_temperatures: Global temperature per recorded frame.
    - frame_times: Simulation time value for each recorded frame.
    - temperature_csv_path: Path to `time,temperature` CSV (`None` if export disabled).
    """

    frames_dir: Path
    gif_path: Path
    mp4_path: Path | None
    frame_positions: np.ndarray
    frame_temperatures: np.ndarray
    frame_times: np.ndarray
    temperature_csv_path: Path | None


def _export_temperature_csv(
    frame_times: np.ndarray,
    frame_temperatures: np.ndarray,
    output_path: Path,
) -> Path:
    stacked = np.column_stack([frame_times, frame_temperatures])
    np.savetxt(
        output_path,
        stacked,
        delimiter=",",
        header="time_s,global_temperature",
        comments="",
    )
    return output_path


def run_experiment(
    config: ExperimentConfig,
    output_dir: str | Path,
    save_frames: bool = True,
    save_gif: bool = True,
    save_mp4: bool = True,
    save_temperature_csv: bool = True,
) -> ExperimentOutputs:
    """Run simulation and export selected artifacts.

    Args:
        config: Full experiment configuration.
        output_dir: Root output directory for files produced by this run.
        save_frames: If True, export individual PNG frames.
        save_gif: If True, export GIF animation.
        save_mp4: If True, export MP4 animation (requires ffmpeg).
        save_temperature_csv: If True, export temperature time-series CSV.
    """
    output_root = Path(output_dir)
    output_root.mkdir(parents=True, exist_ok=True)

    simulation = create_random_simulation(
        n_particles=config.n_particles,
        width=config.width,
        height=config.height,
        radius=config.radius,
        dt=config.dt,
        initial_speed=config.initial_speed,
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
    frame_positions = trace.frame_positions
    frame_temperatures = trace.frame_temperatures
    frame_times = trace.frame_times
    if config.temperature_position not in {"above_box", "inside_box"}:
        raise ValueError(
            "temperature_position must be either 'above_box' or 'inside_box'"
        )

    frames_dir = output_root / "frames"
    gif_path = output_root / "box_simulation.gif"
    mp4_path = output_root / "box_simulation.mp4"
    temperature_csv_path = output_root / "temperature_timeseries.csv"

    if save_frames:
        export_frames(
            frame_positions=frame_positions,
            width=config.width,
            height=config.height,
            radius=config.radius,
            output_dir=frames_dir,
            frame_temperatures=(
                frame_temperatures if config.annotate_temperature_on_exports else None
            ),
            frame_times=frame_times if config.annotate_temperature_on_exports else None,
            show_axes=config.show_axes_on_exports,
            show_box=config.show_box_on_exports,
            temperature_position=config.temperature_position,
            temperature_top_margin_ratio=config.temperature_top_margin_ratio,
        )

    if save_gif:
        export_gif(
            frame_positions=frame_positions,
            width=config.width,
            height=config.height,
            radius=config.radius,
            output_path=gif_path,
            fps=config.fps,
            frame_temperatures=(
                frame_temperatures if config.annotate_temperature_on_exports else None
            ),
            frame_times=frame_times if config.annotate_temperature_on_exports else None,
            show_axes=config.show_axes_on_exports,
            show_box=config.show_box_on_exports,
            temperature_position=config.temperature_position,
            temperature_top_margin_ratio=config.temperature_top_margin_ratio,
        )

    final_mp4_path: Path | None = None
    if save_mp4:
        try:
            export_mp4(
                frame_positions=frame_positions,
                width=config.width,
                height=config.height,
                radius=config.radius,
                output_path=mp4_path,
                fps=config.fps,
                frame_temperatures=(
                    frame_temperatures
                    if config.annotate_temperature_on_exports
                    else None
                ),
                frame_times=(
                    frame_times if config.annotate_temperature_on_exports else None
                ),
                show_axes=config.show_axes_on_exports,
                show_box=config.show_box_on_exports,
                temperature_position=config.temperature_position,
                temperature_top_margin_ratio=config.temperature_top_margin_ratio,
            )
            final_mp4_path = mp4_path
        except RuntimeError:
            final_mp4_path = None

    final_temperature_csv_path: Path | None = None
    if save_temperature_csv:
        final_temperature_csv_path = _export_temperature_csv(
            frame_times=frame_times,
            frame_temperatures=frame_temperatures,
            output_path=temperature_csv_path,
        )

    return ExperimentOutputs(
        frames_dir=frames_dir,
        gif_path=gif_path,
        mp4_path=final_mp4_path,
        frame_positions=frame_positions,
        frame_temperatures=frame_temperatures,
        frame_times=frame_times,
        temperature_csv_path=final_temperature_csv_path,
    )
