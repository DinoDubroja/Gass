"""Core physics engine for 2D hard-sphere gas simulation."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np


@dataclass(frozen=True)
class SimulationTrace:
    """Recorded simulation data at sampled frames."""

    frame_positions: np.ndarray
    frame_temperatures: np.ndarray
    frame_times: np.ndarray


def _validate_thermal_parameters(
    ambient_temperature: float,
    wall_thermalization: float,
    thermal_boltzmann_constant: float,
) -> None:
    if ambient_temperature <= 0.0:
        raise ValueError("ambient_temperature must be positive")
    if not (0.0 <= wall_thermalization <= 1.0):
        raise ValueError("wall_thermalization must satisfy 0 <= value <= 1")
    if thermal_boltzmann_constant <= 0.0:
        raise ValueError("thermal_boltzmann_constant must be positive")


def temperature_from_velocities(
    velocities: np.ndarray,
    mass: float = 1.0,
    dimensions: int = 2,
    boltzmann_constant: float = 1.0,
) -> float:
    """Compute global temperature from velocity vectors.

    Uses kinetic-theory relation:
    d/2 * k_B * T = 1/2 * m * <v^2>
    -> T = m * <v^2> / (d * k_B)
    """
    if dimensions <= 0:
        raise ValueError("dimensions must be >= 1")
    if boltzmann_constant <= 0:
        raise ValueError("boltzmann_constant must be positive")

    speed_sq = np.sum(velocities * velocities, axis=1)
    mean_speed_sq = float(np.mean(speed_sq))
    return mass * mean_speed_sq / (dimensions * boltzmann_constant)


def thermal_wall_reflection(
    velocities: np.ndarray,
    hit_mask: np.ndarray,
    axis: int,
    inward_sign: float,
    wall_velocity_component: float,
    wall_thermalization: float,
    ambient_temperature: float,
    mass: float,
    thermal_boltzmann_constant: float,
    rng: np.random.Generator,
) -> None:
    """Apply elastic reflection and optional thermalization for wall hits."""
    if not np.any(hit_mask):
        return

    hit_velocities = velocities[hit_mask].copy()
    hit_velocities[:, axis] = 2.0 * wall_velocity_component - hit_velocities[:, axis]

    if wall_thermalization > 0.0:
        sigma = float(np.sqrt(thermal_boltzmann_constant * ambient_temperature / mass))
        thermalized = rng.normal(loc=0.0, scale=sigma, size=hit_velocities.shape)

        if axis == 0:
            rel = rng.normal(
                loc=0.0,
                scale=sigma,
                size=hit_velocities.shape[0],
            )
            thermalized[:, 0] = wall_velocity_component + inward_sign * np.abs(rel)
        else:
            rel = rng.normal(
                loc=0.0,
                scale=sigma,
                size=hit_velocities.shape[0],
            )
            thermalized[:, 1] = wall_velocity_component + inward_sign * np.abs(rel)

        hit_velocities = (
            (1.0 - wall_thermalization) * hit_velocities
            + wall_thermalization * thermalized
        )

    velocities[hit_mask] = hit_velocities


@dataclass
class HardSphereSimulation:
    """2D hard-sphere simulation in a rectangular box.

    This phase assumes equal mass and equal radius for all particles.
    """

    width: float
    height: float
    radius: float
    dt: float
    positions: np.ndarray
    velocities: np.ndarray
    mass: float = 1.0
    ambient_temperature: float = 1.0
    wall_thermalization: float = 0.0
    thermal_boltzmann_constant: float = 1.0
    rng_seed: Optional[int] = None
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
        if self.width <= 2 * self.radius or self.height <= 2 * self.radius:
            raise ValueError("box is too small for the given radius")
        _validate_thermal_parameters(
            ambient_temperature=self.ambient_temperature,
            wall_thermalization=self.wall_thermalization,
            thermal_boltzmann_constant=self.thermal_boltzmann_constant,
        )
        self._rng = np.random.default_rng(self.rng_seed)

    @property
    def n_particles(self) -> int:
        return self.positions.shape[0]

    def step(self) -> None:
        """Advance simulation by one time step."""
        self.positions += self.velocities * self.dt
        self._resolve_wall_collisions()
        self._resolve_particle_collisions()

    def run(self, n_steps: int, record_every: int = 1) -> np.ndarray:
        """Run simulation and return recorded positions.

        Returns array with shape (n_frames, n_particles, 2).
        Includes initial frame at index 0.
        """
        trace = self.run_trace(n_steps=n_steps, record_every=record_every)
        return trace.frame_positions

    def run_trace(
        self,
        n_steps: int,
        record_every: int = 1,
        boltzmann_constant: float = 1.0,
        dimensions: int = 2,
    ) -> SimulationTrace:
        """Run simulation and return positions plus global temperature per frame."""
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

        return SimulationTrace(
            frame_positions=np.stack(frames, axis=0),
            frame_temperatures=np.asarray(temperatures, dtype=float),
            frame_times=np.asarray(times, dtype=float),
        )

    def kinetic_energy(self) -> float:
        """Total kinetic energy for all particles."""
        speed_sq = np.sum(self.velocities * self.velocities, axis=1)
        return 0.5 * self.mass * float(np.sum(speed_sq))

    def temperature(
        self,
        boltzmann_constant: float = 1.0,
        dimensions: int = 2,
    ) -> float:
        """Global temperature estimate from current particle velocities."""
        return temperature_from_velocities(
            velocities=self.velocities,
            mass=self.mass,
            dimensions=dimensions,
            boltzmann_constant=boltzmann_constant,
        )

    def _resolve_wall_collisions(self) -> None:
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

        right_limit = self.width - r
        right_hits = self.positions[:, 0] > right_limit
        self.positions[right_hits, 0] = right_limit
        thermal_wall_reflection(
            velocities=self.velocities,
            hit_mask=right_hits,
            axis=0,
            inward_sign=-1.0,
            wall_velocity_component=0.0,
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
                    # Rare degenerate case: choose a fixed axis for deterministic behavior.
                    normal = np.array([1.0, 0.0], dtype=float)
                else:
                    normal = delta / dist

                overlap = min_dist - dist
                correction = 0.5 * overlap * normal
                self.positions[i] -= correction
                self.positions[j] += correction

                rel_vel = self.velocities[j] - self.velocities[i]
                closing_speed = float(np.dot(rel_vel, normal))

                # Only resolve if particles are moving toward each other.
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
    """Sample non-overlapping particle centers using rejection sampling."""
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


def create_random_simulation(
    n_particles: int,
    width: float,
    height: float,
    radius: float,
    dt: float,
    initial_speed: float,
    seed: Optional[int] = None,
    ambient_temperature: float = 1.0,
    wall_thermalization: float = 0.0,
    thermal_boltzmann_constant: float = 1.0,
) -> HardSphereSimulation:
    """Create a simulation with random non-overlapping initial conditions."""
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
    return HardSphereSimulation(
        width=width,
        height=height,
        radius=radius,
        dt=dt,
        positions=positions,
        velocities=velocities,
        ambient_temperature=ambient_temperature,
        wall_thermalization=wall_thermalization,
        thermal_boltzmann_constant=thermal_boltzmann_constant,
        rng_seed=seed,
    )
