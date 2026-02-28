from pathlib import Path

from gass.experiment import ExperimentConfig, run_experiment


def test_run_experiment_exports_temperature_csv(tmp_path: Path) -> None:
    config = ExperimentConfig(
        n_particles=8,
        n_steps=12,
        record_every=3,
        seed=5,
    )
    outputs = run_experiment(
        config=config,
        output_dir=tmp_path / "exp",
        save_frames=False,
        save_gif=False,
        save_mp4=False,
        save_temperature_csv=True,
    )

    assert outputs.frame_positions.shape[0] == 5
    assert outputs.frame_temperatures.shape == (5,)
    assert outputs.frame_times.shape == (5,)
    assert outputs.temperature_csv_path is not None
    assert outputs.temperature_csv_path.exists()
