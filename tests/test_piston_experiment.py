from pathlib import Path

import numpy as np

from gass.piston_experiment import PistonExperimentConfig, run_piston_experiment


def test_run_piston_experiment_exports_expected_csv(tmp_path: Path) -> None:
    config = PistonExperimentConfig(
        n_particles=10,
        n_steps=60,
        record_every=3,
        seed=8,
        piston_speed=0.6,
        target_width_ratio=0.7,
    )
    outputs = run_piston_experiment(
        config=config,
        output_dir=tmp_path / "piston_exp",
        save_frames=False,
        save_gif=False,
        save_mp4=False,
        save_piston_csv=True,
    )

    assert outputs.piston_csv_path is not None
    assert outputs.piston_csv_path.exists()

    header = outputs.piston_csv_path.read_text(encoding="utf-8").splitlines()[0]
    assert header == "time_s,global_temperature,piston_x,current_width,width_ratio"

    n_frames = outputs.frame_positions.shape[0]
    assert outputs.frame_temperatures.shape == (n_frames,)
    assert outputs.frame_times.shape == (n_frames,)
    assert outputs.frame_piston_x.shape == (n_frames,)
    assert outputs.frame_width.shape == (n_frames,)
    assert outputs.frame_width_ratio.shape == (n_frames,)

    # Compression is monotonic, then holds at target ratio.
    assert np.all(np.diff(outputs.frame_width_ratio) <= 1e-12)
    assert outputs.frame_width_ratio[-1] <= config.target_width_ratio + 1e-12
