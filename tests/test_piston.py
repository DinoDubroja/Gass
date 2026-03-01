import numpy as np
import pytest

from gass.piston import PistonSimulation, create_random_piston_simulation


def test_moving_wall_collision_uses_wall_frame_reflection() -> None:
    sim = PistonSimulation(
        initial_width=2.0,
        height=2.0,
        radius=0.1,
        dt=0.1,
        positions=np.array([[1.90, 1.0]], dtype=float),
        velocities=np.array([[1.0, 0.0]], dtype=float),
        piston_speed=0.5,
        target_width_ratio=0.8,
    )
    sim.step()

    # Wall velocity is -0.5; elastic reflection in wall frame gives:
    # vx_new = 2*u_wall - vx_old = 2*(-0.5) - 1.0 = -2.0
    assert np.isclose(sim.velocities[0, 0], -2.0, atol=1e-12)


def test_piston_position_monotonic_and_holds_at_target() -> None:
    sim = PistonSimulation(
        initial_width=4.0,
        height=2.0,
        radius=0.1,
        dt=0.1,
        positions=np.array([[1.0, 1.0]], dtype=float),
        velocities=np.array([[0.0, 0.0]], dtype=float),
        piston_speed=0.5,
        target_width_ratio=0.75,
    )
    trace = sim.run_trace(n_steps=35, record_every=1)

    target = 4.0 * 0.75
    dx = np.diff(trace.frame_piston_x)
    assert np.all(dx <= 1e-12)
    assert np.all(trace.frame_piston_x >= target - 1e-12)
    assert np.isclose(trace.frame_piston_x[-1], target, atol=1e-12)

    hit_idx = int(np.where(np.isclose(trace.frame_piston_x, target, atol=1e-12))[0][0])
    assert np.allclose(trace.frame_piston_x[hit_idx:], target, atol=1e-12)


def test_invalid_target_width_ratio_raises() -> None:
    with pytest.raises(ValueError):
        PistonSimulation(
            initial_width=4.0,
            height=3.0,
            radius=0.1,
            dt=0.01,
            positions=np.array([[1.0, 1.0]], dtype=float),
            velocities=np.array([[0.0, 0.0]], dtype=float),
            piston_speed=0.5,
            target_width_ratio=1.2,
        )


def test_random_piston_simulation_trace_shapes() -> None:
    sim = create_random_piston_simulation(
        n_particles=12,
        width=6.0,
        height=4.0,
        radius=0.1,
        dt=0.01,
        initial_speed=1.1,
        piston_speed=0.4,
        target_width_ratio=0.7,
        seed=21,
    )
    trace = sim.run_trace(n_steps=40, record_every=4)

    assert trace.frame_positions.shape == (11, 12, 2)
    assert trace.frame_temperatures.shape == (11,)
    assert trace.frame_times.shape == (11,)
    assert trace.frame_piston_x.shape == (11,)
    assert trace.frame_width.shape == (11,)
    assert trace.frame_width_ratio.shape == (11,)


def test_invalid_wall_thermalization_raises() -> None:
    with pytest.raises(ValueError):
        PistonSimulation(
            initial_width=4.0,
            height=3.0,
            radius=0.1,
            dt=0.01,
            positions=np.array([[1.0, 1.0]], dtype=float),
            velocities=np.array([[0.0, 0.0]], dtype=float),
            piston_speed=0.5,
            target_width_ratio=0.8,
            wall_thermalization=1.5,
        )
