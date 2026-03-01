"""Piston compression simulation for 2D hard-sphere gas."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np

from .simulation import (
    _validate_thermal_parameters,
    temperature_from_velocities,
    thermal_wall_reflection,
)


@dataclass(frozen=True)
class PistonSimulationTrace:
    """Recorded piston simulation data at sampled frames."""

    frame_positions: np.ndarray
    frame_temperatures: np.ndarray
    frame_times: np.ndarray
    frame_piston_x: np.ndarray
    frame_width: np.ndarray
    frame_width_ratio: np.ndarray


@dataclass
class PistonSimulation:
    """2D hard-sphere simulation with a moving right boundary (piston)."""

    initial_width: float
    height: float
    radius: float
    dt: float
    positions: np.ndarray
    velocities: np.ndarray
    piston_speed: float
    target_width_ratio: float
    mass: float = 1.0
    ambient_temperature: float = 1.0
    wall_thermalization: float = 0.0
    thermal_boltzmann_constant: float = 1.0
    rng_seed: Optional[int] = None
    piston_x: float = field(init=False)
    target_piston_x: float = field(init=False)
    _rng: np.random.Generator = field(init=False, repr=False)

    def __post_init__(self) -> None:
        self.positions = np.asarray(self.positions, dtype=float)
        self.velocities = np.asarray(self.velocities, dtype=float)

        if self.positions.ndim != 2 or self.positions.shape[1] != 2:
            raise ValueError("positions must have shape (n_particles, 2)")
        if self.velocities.shape != self.positions.shape:
            raise ValueError("velocities must match positions shape")
        if self.radius <= 0:
            raise ValueError("radius must be positive")
        if self.dt <= 0:
            raise ValueError("dt must be positive")
        if self.mass <= 0:
            raise ValueError("mass must be positive")
        if self.initial_width <= 2 * self.radius or self.height <= 2 * self.radius:
            raise ValueError("box is too small for the given radius")
        if self.piston_speed <= 0:
            raise ValueError("piston_speed must be positive")
        if not (0.0 < self.target_width_ratio < 1.0):
            raise ValueError("target_width_ratio must satisfy 0 < ratio < 1")

        self.piston_x = self.initial_width
        self.target_piston_x = self.initial_width * self.target_width_ratio
        if self.target_piston_x <= 2 * self.radius:
            raise ValueError(
                "target compressed width is too small for the particle radius"
            )
        _validate_thermal_parameters(
            ambient_temperature=self.ambient_temperature,
            wall_thermalization=self.wall_thermalization,
            thermal_boltzmann_constant=self.thermal_boltzmann_constant,
        )
        self._rng = np.random.default_rng(self.rng_seed)

    @property
    def n_particles(self) -> int:
        return self.positions.shape[0]

    @property
    def current_width(self) -> float:
        return self.piston_x

    @property
    def current_width_ratio(self) -> float:
        return self.piston_x / self.initial_width

    def step(self) -> None:
        """Advance simulation by one step with piston movement."""
        right_wall_velocity = self._advance_piston()
        self.positions += self.velocities * self.dt
        self._resolve_wall_collisions(right_wall_velocity=right_wall_velocity)
        self._resolve_particle_collisions()
        # Extra clamp keeps particles valid if overlap correction nudges them outward.
        self._resolve_wall_collisions(right_wall_velocity=right_wall_velocity)

    def run_trace(
        self,
        n_steps: int,
        record_every: int = 1,
        boltzmann_constant: float = 1.0,
        dimensions: int = 2,
    ) -> PistonSimulationTrace:
        """Run simulation and record positions/temperature/piston geometry."""
        if n_steps < 0:
            raise ValueError("n_steps must be >= 0")
        if record_every <= 0:
            raise ValueError("record_every must be >= 1")

        frames = [self.positions.copy()]
        temperatures = [
            self.temperature(
                boltzmann_constant=boltzmann_constant,
                dimensions=dimensions,
            )
        ]
        times = [0.0]
        piston_x = [self.piston_x]
        widths = [self.current_width]
        width_ratio = [self.current_width_ratio]

        for step_idx in range(1, n_steps + 1):
            self.step()
            if step_idx % record_every == 0:
                frames.append(self.positions.copy())
                temperatures.append(
                    self.temperature(
                        boltzmann_constant=boltzmann_constant,
                        dimensions=dimensions,
                    )
                )
                times.append(step_idx * self.dt)
                piston_x.append(self.piston_x)
                widths.append(self.current_width)
                width_ratio.append(self.current_width_ratio)

        return PistonSimulationTrace(
            frame_positions=np.stack(frames, axis=0),
            frame_temperatures=np.asarray(temperatures, dtype=float),
            frame_times=np.asarray(times, dtype=float),
            frame_piston_x=np.asarray(piston_x, dtype=float),
            frame_width=np.asarray(widths, dtype=float),
            frame_width_ratio=np.asarray(width_ratio, dtype=float),
        )

    def temperature(
        self,
        boltzmann_constant: float = 1.0,
        dimensions: int = 2,
    ) -> float:
        return temperature_from_velocities(
            velocities=self.velocities,
            mass=self.mass,
            dimensions=dimensions,
            boltzmann_constant=boltzmann_constant,
        )

    def _advance_piston(self) -> float:
        """Advance piston and return current wall velocity."""
        previous_x = self.piston_x
        if self.piston_x > self.target_piston_x:
            next_x = max(self.target_piston_x, self.piston_x - self.piston_speed * self.dt)
            self.piston_x = next_x
        return (self.piston_x - previous_x) / self.dt

    def _resolve_wall_collisions(self, right_wall_velocity: float) -> None:
        r = self.radius

        left_hits = self.positions[:, 0] < r
        self.positions[left_hits, 0] = r
        thermal_wall_reflection(
            velocities=self.velocities,
            hit_mask=left_hits,
            axis=0,
            inward_sign=1.0,
            wall_velocity_component=0.0,
            wall_thermalization=self.wall_thermalization,
            ambient_temperature=self.ambient_temperature,
            mass=self.mass,
            thermal_boltzmann_constant=self.thermal_boltzmann_constant,
            rng=self._rng,
        )

        right_limit = self.piston_x - r
        right_hits = self.positions[:, 0] > right_limit
        self.positions[right_hits, 0] = right_limit
        thermal_wall_reflection(
            velocities=self.velocities,
            hit_mask=right_hits,
            axis=0,
            inward_sign=-1.0,
            wall_velocity_component=right_wall_velocity,
            wall_thermalization=self.wall_thermalization,
            ambient_temperature=self.ambient_temperature,
            mass=self.mass,
            thermal_boltzmann_constant=self.thermal_boltzmann_constant,
            rng=self._rng,
        )

        bottom_hits = self.positions[:, 1] < r
        self.positions[bottom_hits, 1] = r
        thermal_wall_reflection(
            velocities=self.velocities,
            hit_mask=bottom_hits,
            axis=1,
            inward_sign=1.0,
            wall_velocity_component=0.0,
            wall_thermalization=self.wall_thermalization,
            ambient_temperature=self.ambient_temperature,
            mass=self.mass,
            thermal_boltzmann_constant=self.thermal_boltzmann_constant,
            rng=self._rng,
        )

        top_limit = self.height - r
        top_hits = self.positions[:, 1] > top_limit
        self.positions[top_hits, 1] = top_limit
        thermal_wall_reflection(
            velocities=self.velocities,
            hit_mask=top_hits,
            axis=1,
            inward_sign=-1.0,
            wall_velocity_component=0.0,
            wall_thermalization=self.wall_thermalization,
            ambient_temperature=self.ambient_temperature,
            mass=self.mass,
            thermal_boltzmann_constant=self.thermal_boltzmann_constant,
            rng=self._rng,
        )

    def _resolve_particle_collisions(self) -> None:
        min_dist = 2.0 * self.radius
        min_dist_sq = min_dist * min_dist
        n = self.n_particles

        for i in range(n - 1):
            for j in range(i + 1, n):
                delta = self.positions[j] - self.positions[i]
                dist_sq = float(np.dot(delta, delta))

                if dist_sq >= min_dist_sq:
                    continue

                dist = float(np.sqrt(dist_sq))
                if dist == 0.0:
                    normal = np.array([1.0, 0.0], dtype=float)
                else:
                    normal = delta / dist

                overlap = min_dist - dist
                correction = 0.5 * overlap * normal
                self.positions[i] -= correction
                self.positions[j] += correction

                rel_vel = self.velocities[j] - self.velocities[i]
                closing_speed = float(np.dot(rel_vel, normal))
                if closing_speed < 0.0:
                    self.velocities[i] += closing_speed * normal
                    self.velocities[j] -= closing_speed * normal


def _sample_non_overlapping_positions(
    n_particles: int,
    width: float,
    height: float,
    radius: float,
    rng: np.random.Generator,
    max_attempts_per_particle: int = 50_000,
) -> np.ndarray:
    if n_particles <= 0:
        raise ValueError("n_particles must be >= 1")

    positions = np.empty((n_particles, 2), dtype=float)
    min_dist_sq = (2.0 * radius) ** 2

    for idx in range(n_particles):
        placed = False
        for _ in range(max_attempts_per_particle):
            candidate = np.array(
                [
                    rng.uniform(radius, width - radius),
                    rng.uniform(radius, height - radius),
                ],
                dtype=float,
            )
            if idx == 0:
                positions[idx] = candidate
                placed = True
                break

            diffs = positions[:idx] - candidate
            dist_sq = np.sum(diffs * diffs, axis=1)
            if np.all(dist_sq >= min_dist_sq):
                positions[idx] = candidate
                placed = True
                break

        if not placed:
            raise RuntimeError(
                "Could not place all particles without overlap. "
                "Try fewer particles or smaller radius."
            )

    return positions


def _sample_initial_velocities(
    n_particles: int,
    speed: float,
    rng: np.random.Generator,
) -> np.ndarray:
    angles = rng.uniform(0.0, 2.0 * np.pi, size=n_particles)
    unit_vectors = np.stack([np.cos(angles), np.sin(angles)], axis=1)
    return speed * unit_vectors


def create_random_piston_simulation(
    n_particles: int,
    width: float,
    height: float,
    radius: float,
    dt: float,
    initial_speed: float,
    piston_speed: float,
    target_width_ratio: float,
    seed: Optional[int] = None,
    ambient_temperature: float = 1.0,
    wall_thermalization: float = 0.0,
    thermal_boltzmann_constant: float = 1.0,
) -> PistonSimulation:
    """Create piston simulation with random non-overlapping initial state."""
    rng = np.random.default_rng(seed)
    positions = _sample_non_overlapping_positions(
        n_particles=n_particles,
        width=width,
        height=height,
        radius=radius,
        rng=rng,
    )
    velocities = _sample_initial_velocities(
        n_particles=n_particles,
        speed=initial_speed,
        rng=rng,
    )
    return PistonSimulation(
        initial_width=width,
        height=height,
        radius=radius,
        dt=dt,
        positions=positions,
        velocities=velocities,
        piston_speed=piston_speed,
        target_width_ratio=target_width_ratio,
        ambient_temperature=ambient_temperature,
        wall_thermalization=wall_thermalization,
        thermal_boltzmann_constant=thermal_boltzmann_constant,
        rng_seed=seed,
    )
