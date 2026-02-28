"""Run piston compression experiment and print temperature-rise summary."""

from pathlib import Path
import sys

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from gass.piston_experiment import PistonExperimentConfig, run_piston_experiment


def _window_means(values: np.ndarray, fraction: float = 0.2) -> tuple[float, float]:
    n = len(values)
    window = max(1, int(n * fraction))
    early_mean = float(np.mean(values[:window]))
    late_mean = float(np.mean(values[-window:]))
    return early_mean, late_mean


def main() -> None:
    config = PistonExperimentConfig(
        width=10.0,
        height=10.0,
        n_particles=300,
        radius=0.08,
        dt=0.004,
        n_steps=1400,
        record_every=2,
        initial_speed=10.0,
        seed=13,
        fps=30,
        piston_speed=0.9,
        target_width_ratio=0.6,
        annotate_temperature_on_exports=True,
        annotate_width_ratio_on_exports=True,
        show_axes_on_exports=False,
        show_box_on_exports=True,
        show_piston_on_exports=True,
        temperature_position="above_box",
        temperature_top_margin_ratio=0.22,
    )

    outputs = run_piston_experiment(
        config=config,
        output_dir=Path("outputs/demo_piston"),
        save_frames=False,
        save_gif=True,
        save_mp4=True,
        save_piston_csv=True,
    )

    early_mean_t, late_mean_t = _window_means(outputs.frame_temperatures, fraction=0.2)
    delta_t = late_mean_t - early_mean_t
    percent_rise = 100.0 * delta_t / early_mean_t if early_mean_t != 0.0 else float("inf")

    print(f"GIF path: {outputs.gif_path}")
    if outputs.mp4_path is None:
        print("MP4 path: not created (ffmpeg unavailable)")
    else:
        print(f"MP4 path: {outputs.mp4_path}")
    if outputs.piston_csv_path is not None:
        print(f"Piston CSV: {outputs.piston_csv_path}")

    print(
        "Temperature rise check (early-window mean vs late-window mean): "
        f"early={early_mean_t:.6f}, late={late_mean_t:.6f}, "
        f"delta={delta_t:.6f}, percent={percent_rise:.2f}%"
    )


if __name__ == "__main__":
    main()
