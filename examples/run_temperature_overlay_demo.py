"""Demonstrate temperature overlay and visual style options."""

from dataclasses import replace
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from gass.experiment import ExperimentConfig, run_experiment


def _print_measurement_summary(label: str, outputs) -> None:
    print(f"\n[{label}]")
    print(f"GIF: {outputs.gif_path}")
    if outputs.mp4_path is None:
        print("MP4: not created (ffmpeg unavailable)")
    else:
        print(f"MP4: {outputs.mp4_path}")
    if outputs.temperature_csv_path is not None:
        print(f"Temperature CSV: {outputs.temperature_csv_path}")
    print(
        "Temperature summary: "
        f"min={outputs.frame_temperatures.min():.5f}, "
        f"max={outputs.frame_temperatures.max():.5f}, "
        f"mean={outputs.frame_temperatures.mean():.5f}"
    )


def main() -> None:
    base_config = ExperimentConfig(
        width=10.0,
        height=10.0,
        n_particles=50,
        radius=0.15,
        dt=0.005,
        n_steps=400,
        record_every=1,
        initial_speed=10,
        seed=11,
        fps=30,
        annotate_temperature_on_exports=True,
        temperature_position="above_box",
        temperature_top_margin_ratio=0.20,
        show_axes_on_exports=False,
    )

    with_box_outputs = run_experiment(
        config=replace(base_config, show_box_on_exports=True),
        output_dir=Path("outputs/demo_temperature_overlay/with_graphical_box"),
        save_frames=False,
        save_gif=True,
        save_mp4=True,
        save_temperature_csv=True,
    )
    _print_measurement_summary("No axes + graphical box", with_box_outputs)

    no_box_outputs = run_experiment(
        config=replace(base_config, show_box_on_exports=False),
        output_dir=Path("outputs/demo_temperature_overlay/no_axes_no_box"),
        save_frames=False,
        save_gif=True,
        save_mp4=True,
        save_temperature_csv=True,
    )
    _print_measurement_summary("No axes + no box", no_box_outputs)


if __name__ == "__main__":
    main()
