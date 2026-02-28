"""Run a simple 2D hard-sphere box experiment and export outputs.

This script supports running directly from a source checkout (without
`pip install -e .`) by adding `<repo>/src` to `sys.path`.
"""

from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from gass.experiment import ExperimentConfig, run_experiment


def main() -> None:
    config = ExperimentConfig(
        width=10.0,
        height=10.0,
        n_particles=100,
        radius=0.1,
        dt=0.005,
        n_steps=500,
        record_every=1,
        initial_speed=1.6,
        seed=7,
        fps=30,
        boltzmann_constant=1.0,
        dimensions=2,
        annotate_temperature_on_exports=True,
    )

    outputs = run_experiment(
        config=config,
        output_dir=Path("outputs/demo_box"),
        save_frames=False,  # Set to True to save individual frames as PNGs
        save_gif=True,
        save_mp4=True,
        save_temperature_csv=True,
    )

    print(f"Frames directory: {outputs.frames_dir}")
    print(f"GIF path: {outputs.gif_path}")
    if outputs.mp4_path is None:
        print("MP4 path: not created (ffmpeg unavailable)")
    else:
        print(f"MP4 path: {outputs.mp4_path}")
    if outputs.temperature_csv_path is None:
        print("Temperature CSV: not created")
    else:
        print(f"Temperature CSV: {outputs.temperature_csv_path}")
    print(
        "Temperature (global): "
        f"first={outputs.frame_temperatures[0]:.5f}, "
        f"last={outputs.frame_temperatures[-1]:.5f}"
    )


if __name__ == "__main__":
    main()
