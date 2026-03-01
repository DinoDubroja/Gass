import numpy as np

from gass.simulation import (
    HardSphereSimulation,
    create_random_simulation,
    temperature_from_velocities,
)


def test_wall_collision_reflects_velocity() -> None:
    sim = HardSphereSimulation(
        width=2.0,
        height=2.0,
        radius=0.1,
        dt=0.1,
        positions=np.array([[0.12, 1.0]], dtype=float),
        velocities=np.array([[-1.0, 0.0]], dtype=float),
    )
    sim.step()

    assert sim.positions[0, 0] == sim.radius
    assert sim.velocities[0, 0] > 0.0


def test_particle_head_on_collision_swaps_velocities() -> None:
    sim = HardSphereSimulation(
        width=2.0,
        height=2.0,
        radius=0.1,
        dt=0.01,
        positions=np.array([[0.90, 1.0], [1.10, 1.0]], dtype=float),
        velocities=np.array([[1.0, 0.0], [-1.0, 0.0]], dtype=float),
    )
    sim.step()

    assert np.isclose(sim.velocities[0, 0], -1.0, atol=1e-12)
    assert np.isclose(sim.velocities[1, 0], 1.0, atol=1e-12)


def test_particles_stay_inside_box() -> None:
    sim = create_random_simulation(
        n_particles=20,
        width=5.0,
        height=4.0,
        radius=0.1,
        dt=0.005,
        initial_speed=1.2,
        seed=123,
    )
    frames = sim.run(n_steps=250, record_every=25)

    assert np.all(frames[:, :, 0] >= sim.radius - 1e-12)
    assert np.all(frames[:, :, 0] <= sim.width - sim.radius + 1e-12)
    assert np.all(frames[:, :, 1] >= sim.radius - 1e-12)
    assert np.all(frames[:, :, 1] <= sim.height - sim.radius + 1e-12)


def test_temperature_from_velocities_matches_formula() -> None:
    velocities = np.array([[3.0, 4.0], [0.0, 2.0]], dtype=float)
    # <v^2> = (25 + 4) / 2 = 14.5
    # T = m * <v^2> / (d * k_B) = 2 * 14.5 / (2 * 1) = 14.5
    measured = temperature_from_velocities(
        velocities=velocities,
        mass=2.0,
        dimensions=2,
        boltzmann_constant=1.0,
    )
    assert np.isclose(measured, 14.5, atol=1e-12)


def test_run_trace_records_temperatures_for_each_saved_frame() -> None:
    sim = HardSphereSimulation(
        width=4.0,
        height=4.0,
        radius=0.1,
        dt=0.1,
        positions=np.array([[1.0, 1.0]], dtype=float),
        velocities=np.array([[1.5, -0.5]], dtype=float),
        mass=1.0,
    )
    trace = sim.run_trace(n_steps=8, record_every=2)

    assert trace.frame_positions.shape == (5, 1, 2)
    assert trace.frame_temperatures.shape == (5,)
    assert trace.frame_times.shape == (5,)
    # Single particle with elastic wall reflections keeps speed magnitude constant.
    assert np.allclose(trace.frame_temperatures, trace.frame_temperatures[0], atol=1e-12)


def test_thermal_walls_cool_toward_lower_ambient_temperature() -> None:
    sim = create_random_simulation(
        n_particles=60,
        width=4.0,
        height=4.0,
        radius=0.08,
        dt=0.01,
        initial_speed=2.4,
        seed=5,
        ambient_temperature=0.6,
        wall_thermalization=0.9,
        thermal_boltzmann_constant=1.0,
    )
    trace = sim.run_trace(n_steps=500, record_every=20)

    early_mean = float(np.mean(trace.frame_temperatures[:5]))
    late_mean = float(np.mean(trace.frame_temperatures[-5:]))
    assert late_mean < early_mean


def test_thermal_walls_heat_toward_higher_ambient_temperature() -> None:
    sim = create_random_simulation(
        n_particles=60,
        width=4.0,
        height=4.0,
        radius=0.08,
        dt=0.01,
        initial_speed=0.7,
        seed=12,
        ambient_temperature=2.5,
        wall_thermalization=0.9,
        thermal_boltzmann_constant=1.0,
    )
    trace = sim.run_trace(n_steps=500, record_every=20)

    early_mean = float(np.mean(trace.frame_temperatures[:5]))
    late_mean = float(np.mean(trace.frame_temperatures[-5:]))
    assert late_mean > early_mean
