# Gass

Numerical simulations of kinetic theory of gases.

## Project scope (current phase)

This repository now contains **Phase 3**:

- 2D hard-sphere particles in a rectangular box
- elastic particle-particle collisions
- elastic wall collisions
- frame-by-frame rendering
- animation export to both GIF and MP4
- global temperature measurement for each recorded frame
- optional temperature/time overlay on exported frames and animations
- temperature time-series CSV export
- piston compression experiment with moving right boundary
- piston time-series CSV export (`time, temperature, piston_x, width, width_ratio`)

## Roadmap

1. Phase 1: 2D box simulation and animation export.
2. Phase 2: global temperature per frame.
3. Phase 3 (current): moving boundary (compression) and temperature rise analysis.
4. Phase 4: local and global macroscopic measurements API.

## Folder structure

```text
Gass/
  src/gass/
    __init__.py
    experiment.py
    piston.py
    piston_experiment.py
    rendering.py
    simulation.py
  examples/
    run_box_demo.py
    run_cooling_cycle_demo.py
    run_piston_experiment_demo.py
    run_temperature_overlay_demo.py
  tests/
    test_experiment.py
    test_piston.py
    test_piston_experiment.py
    test_rendering.py
    test_simulation.py
  pyproject.toml
  README.md
```

## Quick start

1. Install dependencies:

```bash
pip install -e .[dev]
```

2. Run the demo experiment:

```bash
python examples/run_box_demo.py
```

3. Run the temperature-visualization demo:

```bash
python examples/run_temperature_overlay_demo.py
```

4. Run the piston compression demo:

```bash
python examples/run_piston_experiment_demo.py
```

5. Run the cooling-cycle demo (boundary heat transfer):

```bash
python examples/run_cooling_cycle_demo.py
```

Outputs will be created in `outputs/demo_box/`:

- PNG frame sequence (`frames/`)
- `box_simulation.gif`
- `box_simulation.mp4` (if `ffmpeg` is available)
- `temperature_timeseries.csv`

The temperature demo creates:

- `outputs/demo_temperature_overlay/with_graphical_box`
- `outputs/demo_temperature_overlay/no_axes_no_box`

The piston demo creates:

- `outputs/demo_piston/piston_compression.gif`
- `outputs/demo_piston/piston_compression.mp4` (if `ffmpeg` is available)
- `outputs/demo_piston/piston_timeseries.csv`

The cooling demo creates:

- `outputs/demo_cooling_cycle/box_simulation.gif`
- `outputs/demo_cooling_cycle/box_simulation.mp4` (if `ffmpeg` is available)
- `outputs/demo_cooling_cycle/temperature_timeseries.csv`

## Collaboration procedure

Repository standard from now on:

- Commit after every non-minor step (feature slice, API extension, physics change, or meaningful doc/test update).
- Do not split work into tiny noise commits; prefer readable, cohesive commits.
- After each commit, report to collaborator:
  - commit hash
  - commit title/message
  - short summary of what was included

## How the physics model works

Particles are modeled as hard disks in 2D.

- Each time step, every particle moves by:
  - new position = old position + velocity * dt
- If a particle hits a wall:
  - the normal velocity component flips sign (perfectly elastic reflection)
- If two particles overlap:
  - they are separated to remove overlap
  - their normal velocity components are exchanged (elastic collision for equal masses)

Because this is time-stepped (not event-driven), `dt` should be small enough to avoid particles tunneling through each other.

## Global temperature in this model

For 2D kinetic theory, we use:

- `T = m * <v^2> / (d * k_B)`
- In this project, default units are `m=1`, `d=2`, `k_B=1`
- So practically: temperature is proportional to average squared speed

Physical interpretation:

- Faster particles -> higher global temperature.
- In this closed, elastic box (no energy added/removed), global temperature should stay approximately constant over time.
- In later compression experiments, boundary work will inject energy and raise temperature.

## Boundary heat transfer model

Cooling/heating through walls is modeled as thermal coupling to ambient:

- Outside the boundary is treated as a reservoir at constant `ambient_temperature`.
- On wall collisions, velocity is first elastically reflected.
- Then thermal mixing is applied with `wall_thermalization` in `[0, 1]`:
  - `0.0`: purely elastic wall (no heat transfer)
  - `1.0`: fully thermalized wall collision
  - between `0` and `1`: partial coupling

This lets the gas cool down (if ambient is lower) or warm up (if ambient is higher).

## Piston compression model

Phase 3 uses a moving right boundary (piston):

- piston moves left at constant speed
- piston stops at target compression ratio `W/W0`
- after stop, piston holds position while simulation continues

Right-wall collision with moving piston uses wall-frame reflection:

- `vx_new = 2*u_wall - vx_old`
- where `u_wall` is piston wall velocity (negative during compression)

This transfers work from the piston into particle kinetic energy, so global temperature rises.

## Visual options for exports

You can now control visualization independently from physics:

- `show_axes_on_exports=True/False`: show or hide axis ticks/labels.
- `show_box_on_exports=True/False`: show or hide a separate graphical simulation box.
- `annotate_temperature_on_exports=True/False`: show or hide temperature label.
- `temperature_position="above_box"` or `"inside_box"`: choose label location.
- `temperature_top_margin_ratio`: controls extra top space when using `"above_box"`.

## ExperimentConfig reference

- `width`: simulation box width.
- `height`: simulation box height.
- `n_particles`: number of particles.
- `radius`: radius of each particle.
- `dt`: simulation time step size.
- `n_steps`: number of simulation steps.
- `record_every`: store a frame every N steps.
- `initial_speed`: initial speed magnitude used for velocity sampling.
- `seed`: random seed for reproducibility (`None` means random).
- `fps`: export frame rate for GIF/MP4.
- `boltzmann_constant`: `k_B` used in temperature calculation.
- `dimensions`: dimension count used in temperature formula (default 2).
- `annotate_temperature_on_exports`: show/hide temperature label in visuals.
- `ambient_temperature`: boundary ambient temperature for heat transfer.
- `wall_thermalization`: wall coupling strength in `[0, 1]`.
- `thermal_boltzmann_constant`: `k_B` used in thermal wall sampling.
- `temperature_position`: `"above_box"` or `"inside_box"`.
- `temperature_top_margin_ratio`: amount of vertical margin for above-box text.
- `show_axes_on_exports`: show/hide axes, ticks, labels.
- `show_box_on_exports`: show/hide graphical box rectangle.

## PistonExperimentConfig reference

- `width`: initial box width before compression.
- `height`: box height.
- `n_particles`: number of particles.
- `radius`: radius of each particle.
- `dt`: simulation time step.
- `n_steps`: total simulation steps.
- `record_every`: store one frame every N steps.
- `initial_speed`: initial particle speed magnitude.
- `seed`: random seed for reproducibility (`None` means random).
- `fps`: export frame rate for GIF/MP4.
- `boltzmann_constant`: `k_B` used in temperature calculation.
- `dimensions`: dimension count in temperature formula (default 2).
- `piston_speed`: inward piston speed (positive scalar).
- `target_width_ratio`: stop ratio `W/W0` in `(0, 1)`.
- `ambient_temperature`: boundary ambient temperature for heat transfer.
- `wall_thermalization`: wall coupling strength in `[0, 1]`.
- `thermal_boltzmann_constant`: `k_B` used in thermal wall sampling.
- `annotate_temperature_on_exports`: show/hide temperature label.
- `annotate_width_ratio_on_exports`: show/hide width ratio label (`W/W0`).
- `show_axes_on_exports`: show/hide axes, ticks, labels.
- `show_box_on_exports`: show/hide graphical box rectangle.
- `show_piston_on_exports`: show/hide highlighted piston boundary line.
- `temperature_position`: `"above_box"` or `"inside_box"`.
- `temperature_top_margin_ratio`: top margin used for above-box overlays.

## Practical performance notes

- Computation cost grows approximately with `N^2` due to all pair checks.
- Keep `dt` small for stability, but not too small or simulation becomes slow.
- Start with:
  - `n_particles=50`
  - `dt=0.005`
  - `n_steps=600`
- Increase particle count gradually and watch runtime.

## API overview

Core classes/functions:

- `gass.simulation.HardSphereSimulation`
- `gass.simulation.SimulationTrace`
- `gass.simulation.create_random_simulation`
- `gass.simulation.temperature_from_velocities`
- `gass.experiment.ExperimentConfig`
- `gass.experiment.run_experiment`
- `gass.piston.PistonSimulation`
- `gass.piston.PistonSimulationTrace`
- `gass.piston.create_random_piston_simulation`
- `gass.piston_experiment.PistonExperimentConfig`
- `gass.piston_experiment.PistonExperimentOutputs`
- `gass.piston_experiment.run_piston_experiment`
- `gass.rendering.export_frames`
- `gass.rendering.export_gif`
- `gass.rendering.export_mp4`

## Naming and conventions

- `snake_case` for functions and variables.
- `PascalCase` for classes and dataclasses.
- Type hints are used for readability and tooling support.
- Modules are separated by responsibility:
  - simulation physics
  - rendering/export
  - experiment orchestration

## Notes for beginners

- `@dataclass`: auto-generates class boilerplate (`__init__`, representation).
- `numpy.ndarray`: efficient numeric arrays for positions/velocities.
- Type hints like `np.ndarray` and `Path | str` improve readability and editor support.
- Frozen dataclasses (`@dataclass(frozen=True)`) are used for output/config containers so values are not accidentally changed after creation.

These conventions make the project easier to grow when temperature measurements and moving boundaries are added.
