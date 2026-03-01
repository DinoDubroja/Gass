"""Demonstrate boundary-driven cooling toward ambient temperature."""

from pathlib import Path
import sys

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from gass.experiment import ExperimentConfig, run_experiment


def _window_means(values: np.ndarray, fraction: float = 0.2) -> tuple[float, float]:
    n = len(values)
    window = max(1, int(n * fraction))
    return float(np.mean(values[:window])), float(np.mean(values[-window:]))


def main() -> None:
    config = ExperimentConfig(
        width=10.0,
        height=10.0,
        n_particles=55,
        radius=0.15,
        dt=0.005,
        n_steps=900,
        record_every=1,
        initial_speed=2.3,
        seed=17,
        fps=30,
        boltzmann_constant=1.0,
        dimensions=2,
        annotate_temperature_on_exports=True,
        ambient_temperature=0.8,
        wall_thermalization=0.75,
        thermal_boltzmann_constant=1.0,
        temperature_position="above_box",
        temperature_top_margin_ratio=0.20,
        show_axes_on_exports=False,
        show_box_on_exports=True,
    )

    outputs = run_experiment(
        config=config,
        output_dir=Path("outputs/demo_cooling_cycle"),
        save_frames=False,
        save_gif=True,
        save_mp4=True,
        save_temperature_csv=True,
    )

    early_mean_t, late_mean_t = _window_means(outputs.frame_temperatures, fraction=0.2)
    delta_t = late_mean_t - early_mean_t
    percent_change = 100.0 * delta_t / early_mean_t if early_mean_t != 0.0 else float("inf")

    print(f"GIF path: {outputs.gif_path}")
    if outputs.mp4_path is None:
        print("MP4 path: not created (ffmpeg unavailable)")
    else:
        print(f"MP4 path: {outputs.mp4_path}")
    if outputs.temperature_csv_path is not None:
        print(f"Temperature CSV: {outputs.temperature_csv_path}")

    print(
        "Cooling check (early-window mean vs late-window mean): "
        f"ambient={config.ambient_temperature:.4f}, "
        f"early={early_mean_t:.6f}, late={late_mean_t:.6f}, "
        f"delta={delta_t:.6f}, percent={percent_change:.2f}%"
    )


if __name__ == "__main__":
    main()
