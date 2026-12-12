"""
Generate connected mazes and simulate a first-person game.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import math
import random

import numpy as np

from .game_settings import get_difficulty
from .hud import DEFAULT_STATUS_TEXT, MAZE_CLEARED_MESSAGE, RESULT_CONTROLS


SNIPE_SCALE_FACTOR         = 0.9
GHOST_SCALE_FACTOR         = 1.0

ARROW_WIDTH                = 0.38 * SNIPE_SCALE_FACTOR
ARROW_SIDE_OFFSET          = 0.57 * SNIPE_SCALE_FACTOR
ARROW_FORWARD_OFFSET       = 0.02 * SNIPE_SCALE_FACTOR
ARROW_SECTOR_RADIANS       = math.pi / 4
ARROW_HYSTERESIS_RADIANS   = math.radians(5)

PLAYER_RADIUS              = 0.18
ENEMY_RADIUS               = 0.27 * SNIPE_SCALE_FACTOR
GENERATOR_RADIUS           = 0.35
GHOST_RADIUS               = 0.20 * GHOST_SCALE_FACTOR
GHOST_SPEED_MULTIPLIER     = 1.5
GHOST_PURSUIT_DISTANCE     = 6
GHOST_BOB_AMPLITUDE        = 0.025
GHOST_BOB_PERIOD_SECONDS   = 1.2
MAX_PROJECTILES            = 48
SHOT_INTERVAL_SECONDS      = 0.25
SPRITE_FRAME_SECONDS       = 65535 * 11 / 13125000 # original Snipes animation interval
GENERATOR_FRAME_COUNT      = 16
SHOT_VISUAL_SPEED          = 10.0
SHOT_VISUAL_START_DISTANCE = 0.35
EXPLOSION_FRAME_SECONDS    = 0.06
EXPLOSION_FRAME_COUNT      = 6
EXPLOSION_DURATION_SECONDS = EXPLOSION_FRAME_SECONDS * EXPLOSION_FRAME_COUNT
NEIGHBOURS                 = ((1, 0), (-1, 0), (0, 1), (0, -1))


@dataclass(frozen=True)
class RayHit:
    distance: float
    side: int
    texture: float


def generate_maze(width: int, height: int, rng: random.Random) -> np.ndarray:
    """
    Generate a connected maze with a closed outer boundary.
    """
    if width < 7 or height < 7 or width % 2 == 0 or height % 2 == 0:
        raise ValueError("Maze dimensions must be odd integers of at least seven.")
    walls = np.ones((height, width), dtype=bool)
    walls[1, 1] = False
    stack = [(1, 1)]
    while stack:
        x, y = stack[-1]
        choices = [(dx, dy) for dx, dy in NEIGHBOURS
                   if 0 < x + 2 * dx < width - 1 and 0 < y + 2 * dy < height - 1
                   and walls[y + 2 * dy, x + 2 * dx]]
        if not choices:
            stack.pop()
            continue
        dx, dy = rng.choice(choices)
        walls[y + dy, x + dx] = False
        walls[y + 2 * dy, x + 2 * dx] = False
        stack.append((x + 2 * dx, y + 2 * dy))
    # Add loops so pursuit and escape do not depend on a single corridor.
    for y in range(1, height - 1):
        for x in range(1, width - 1):
            passage = (not walls[y, x - 1] and not walls[y, x + 1]) or (
                not walls[y - 1, x] and not walls[y + 1, x])
            if walls[y, x] and passage and rng.random() < 0.18:
                walls[y, x] = False
    return walls


def cast_ray(walls: np.ndarray, x: float, y: float, dx: float, dy: float) -> RayHit:
    """
    Return the first wall intersection along a non-zero ray using grid traversal.
    Distance is the ray parameter, so non-unit camera rays retain forward depth.
    """
    if dx == 0 and dy == 0:
        raise ValueError("A ray must have a non-zero direction.")
    height, width = walls.shape
    tile_x, tile_y = math.floor(x), math.floor(y)
    if not (0 <= tile_x < width and 0 <= tile_y < height) or walls[tile_y, tile_x]:
        return RayHit(0.0, 0, 0.0)
    delta_x = abs(1 / dx) if dx else math.inf
    delta_y = abs(1 / dy) if dy else math.inf
    step_x, step_y = (1 if dx >= 0 else -1), (1 if dy >= 0 else -1)
    next_x = ((tile_x + 1 - x) if dx >= 0 else (x - tile_x)) * delta_x
    next_y = ((tile_y + 1 - y) if dy >= 0 else (y - tile_y)) * delta_y
    for _ in range(width + height + 2):
        if next_x < next_y:
            distance = next_x
            next_x += delta_x
            tile_x += step_x
            side = 0
        else:
            distance = next_y
            next_y += delta_y
            tile_y += step_y
            side = 1
        if not (0 <= tile_x < width and 0 <= tile_y < height) or walls[tile_y, tile_x]:
            offset = y + distance * dy if side == 0 else x + distance * dx
            return RayHit(distance, side, offset % 1)
    raise RuntimeError("Ray traversal did not reach the maze boundary.")


def ray_circle_distance(x: float, y: float, dx: float, dy: float,
                        target_x: float, target_y: float, radius: float) -> float:
    """
    Return the first non-negative hit distance for a unit ray, or infinity.
    """
    offset_x, offset_y = target_x - x, target_y - y
    along = offset_x * dx + offset_y * dy
    perpendicular_squared = offset_x ** 2 + offset_y ** 2 - along ** 2
    if perpendicular_squared > radius ** 2:
        return math.inf
    half_chord = math.sqrt(max(0, radius ** 2 - perpendicular_squared))
    if along + half_chord < 0:
        return math.inf
    return max(0.0, along - half_chord)


def _arrow_direction(movement_direction: tuple[float, float], camera_angle: float,
                     previous_direction: int | None = None) -> int:
    """
    Select a screen direction, retaining the previous sector near its boundary.
    Travel away from the camera points up while travel towards the camera points
    down.
    """
    dx, dy = movement_direction
    cosine, sine = math.cos(camera_angle), math.sin(camera_angle)
    forward = dx * cosine + dy * sine
    right = -dx * sine + dy * cosine
    angle = math.atan2(forward, right)
    if previous_direction is not None:
        difference = math.remainder(angle - previous_direction * ARROW_SECTOR_RADIANS, math.tau)
        if abs(difference) <= ARROW_SECTOR_RADIANS / 2 + ARROW_HYSTERESIS_RADIANS:
            return previous_direction
    return math.floor(angle / ARROW_SECTOR_RADIANS + 0.5) % 8


@dataclass
class Enemy:
    x: float
    y: float
    cooldown_seconds: float = 2.5
    target: tuple[float, float] | None = None
    movement_direction: tuple[float, float] | None = None
    arrow_sector: int | None = None


@dataclass
class Ghost:
    x: float
    y: float
    target: tuple[float, float] | None = None
    previous_cell: tuple[int, int] | None = None
    elapsed_seconds: float = 0.0

    @property
    def centre_height(self) -> float:
        """
        Return a gently floating sprite height without moving the collision centre.
        """
        return 0.40 + GHOST_BOB_AMPLITUDE * math.sin(math.tau * self.elapsed_seconds / GHOST_BOB_PERIOD_SECONDS)


@dataclass
class Generator:
    x: float
    y: float
    health: int = 3
    cooldown_seconds: float = 7.0
    animation_offset: int = 0


@dataclass
class Explosion:
    x: float
    y: float
    is_generator: bool = False
    elapsed_seconds: float = 0.0
    is_ghost: bool = False
    centre_height: float | None = None

    @property
    def duration_seconds(self) -> float:
        """
        Return a shorter four-stage lifetime for a destroyed ghost.
        """
        return (4 if self.is_ghost else EXPLOSION_FRAME_COUNT) * EXPLOSION_FRAME_SECONDS

    @property
    def frame_index(self) -> int:
        """
        Return the current animation stage, bounded to the final frame.
        """
        return min(EXPLOSION_FRAME_COUNT - 1,
                   (2 if self.is_ghost else 0) + int(self.elapsed_seconds / EXPLOSION_FRAME_SECONDS))


@dataclass
class Projectile:
    x: float
    y: float
    dx: float
    dy: float
    lifetime_seconds: float = 5.0


@dataclass
class ShotVisual:
    """
    Track a bolt along a player shot.
    """

    x: float
    y: float
    dx: float
    dy: float
    remaining_distance: float
    elapsed_seconds: float = 0.0


class Game:
    """
    World state independent of interfaces
    """

    def __init__(self, seed: int = 1, width: int = 21, height: int = 17, difficulty: str = "normal",
                 ghosts_enabled: bool | None = None):
        self.difficulty = get_difficulty(difficulty)
        self.ghosts_enabled = self.difficulty.ghosts_enabled if ghosts_enabled is None else ghosts_enabled
        self.generators_destroyed = 0
        self.snipes_destroyed = 0
        self.ghosts_destroyed = 0
        self.seed = seed
        self.rng = random.Random(seed)
        self.walls = generate_maze(width, height, self.rng)
        self.x, self.y = 1.5, 1.5
        self.angle = 0.0 if not self.walls[1, 2] else math.pi / 2
        self.health = 100
        self.score = 0
        self.state = "playing"
        self.time_seconds = 0.0
        self.shot_cooldown_seconds = 0.0
        self.hurt_seconds = 0.0
        self.flash_seconds = 0.0
        self.message = DEFAULT_STATUS_TEXT
        self.message_seconds = 5.0
        self.events: deque[str] = deque(maxlen=64)
        self.projectiles: list[Projectile] = []
        self.shot_visuals: list[ShotVisual] = []
        self.enemies: list[Enemy] = []
        self.ghosts: list[Ghost] = []
        self.generators: list[Generator] = []
        self.explosions: list[Explosion] = []
        self._navigation_seconds = 0.0
        self.distances = self._distance_field()
        floors = [(int(x), int(y)) for y, x in np.argwhere(~self.walls)
                  if self.distances[y, x] >= 6]
        self.rng.shuffle(floors)
        for _ in range(min(self.difficulty.generator_count, len(floors))):
            x, y = max(floors, key=lambda cell: min(
                [abs(cell[0] - 1) + abs(cell[1] - 1)] +
                [abs(cell[0] + 0.5 - item.x) + abs(cell[1] + 0.5 - item.y) for item in self.generators]))
            self.generators.append(Generator(x + 0.5, y + 0.5, cooldown_seconds=(
                self.rng.uniform(5, 8) * self.difficulty.spawning_interval_multiplier)))
            floors.remove((x, y))
        nearby = sorted(floors, key=lambda cell: self.distances[cell[1], cell[0]])
        for x, y in nearby[:self.difficulty.initial_enemy_count]:
            self.enemies.append(Enemy(x + 0.5, y + 0.5, self.rng.uniform(2, 4) * self.difficulty.firing_interval_multiplier))
        # Visual phases must not consume the random sequence used by gameplay.
        animation_rng = random.Random(f"generator animation:{seed}")
        for generator in self.generators:
            generator.animation_offset = animation_rng.randrange(GENERATOR_FRAME_COUNT)

    def can_stand(self, x: float, y: float, radius: float = PLAYER_RADIUS) -> bool:
        """
        Check wall clearance using a small axis-aligned collision box.
        """
        height, width = self.walls.shape
        for sample_x in (x - radius, x + radius):
            for sample_y in (y - radius, y + radius):
                tile_x, tile_y = math.floor(sample_x), math.floor(sample_y)
                if not (0 <= tile_x < width and 0 <= tile_y < height) or self.walls[tile_y, tile_x]:
                    return False
        return True

    def _move(self, x: float, y: float, dx: float, dy: float,
              radius: float = PLAYER_RADIUS) -> tuple[float, float]:
        steps = max(1, math.ceil(max(abs(dx), abs(dy)) / 0.1))
        for _ in range(steps):
            if self.can_stand(x + dx / steps, y, radius):
                x += dx / steps
            if self.can_stand(x, y + dy / steps, radius):
                y += dy / steps
        return x, y

    def move(self, forward: float, sideways: float = 0) -> None:
        """
        Move relative to the view, sliding along walls.
        """
        if self.state != "playing":
            return
        cosine, sine = math.cos(self.angle), math.sin(self.angle)
        self.x, self.y = self._move(self.x, self.y, forward * cosine - sideways * sine,
                                    forward * sine + sideways * cosine)

    def turn(self, radians: float) -> None:
        """
        Rotate the view while a game is active.
        """
        if self.state == "playing":
            self.angle = (self.angle + radians) % math.tau

    def _distance_field(self) -> np.ndarray:
        distances = np.full(self.walls.shape, -1, dtype=np.int32)
        start = (int(self.x), int(self.y))
        distances[start[1], start[0]] = 0
        queue = deque([start])
        height, width = self.walls.shape
        while queue:
            x, y = queue.popleft()
            for dx, dy in NEIGHBOURS:
                nx, ny = x + dx, y + dy
                if 0 <= nx < width and 0 <= ny < height and not self.walls[ny, nx] and distances[ny, nx] < 0:
                    distances[ny, nx] = distances[y, x] + 1
                    queue.append((nx, ny))
        return distances

    def _announce(self, message: str, sound: str) -> None:
        self.message, self.message_seconds = message, 2.0
        self.events.append(sound)

    def snipe_arrow_pose(self, enemy: Enemy) -> tuple[float, float, int] | None:
        """
        Return the shared visible arrow position and sector for rendering and aiming.
        """
        if enemy.movement_direction is None:
            return None
        direction = _arrow_direction(enemy.movement_direction, self.angle, enemy.arrow_sector)
        enemy.arrow_sector = direction
        side = -1 if direction in (3, 4, 5) else 1
        cosine, sine = math.cos(self.angle), math.sin(self.angle)
        return (enemy.x - side * ARROW_SIDE_OFFSET * sine - ARROW_FORWARD_OFFSET * cosine,
                enemy.y + side * ARROW_SIDE_OFFSET * cosine - ARROW_FORWARD_OFFSET * sine, direction)

    def fire(self) -> bool:
        """
        Fire at the nearest target under the crosshair, stopping at walls.
        """
        if self.state != "playing" or self.shot_cooldown_seconds > 0:
            return False
        self.shot_cooldown_seconds = SHOT_INTERVAL_SECONDS
        self.flash_seconds = 0.10
        self.events.append("shot")
        dx, dy = math.cos(self.angle), math.sin(self.angle)
        closest = cast_ray(self.walls, self.x, self.y, dx, dy).distance
        target = None
        arrow_target = None
        for item in [*self.enemies, *self.generators, *self.ghosts]:
            radius = GHOST_RADIUS if isinstance(item, Ghost) else (
                ENEMY_RADIUS if isinstance(item, Enemy) else GENERATOR_RADIUS)
            distance = ray_circle_distance(self.x, self.y, dx, dy, item.x, item.y, radius)
            if distance < closest:
                closest, target = distance, item
        if self.ghosts_enabled:
            for enemy in self.enemies:
                pose = self.snipe_arrow_pose(enemy)
                if pose is None:
                    continue
                offset_x, offset_y = pose[0] - self.x, pose[1] - self.y
                distance = offset_x * dx + offset_y * dy
                sideways = -offset_x * dy + offset_y * dx
                # Arrows are camera-facing panels, so use their projected width.
                if 0.04 < distance < closest and abs(sideways) <= ARROW_WIDTH / 2:
                    closest, target, arrow_target = distance, enemy, enemy
        if closest > 0:
            # Start ahead of the camera without crossing a nearby impact point.
            start_distance = min(SHOT_VISUAL_START_DISTANCE, closest / 2)
            self.shot_visuals.append(ShotVisual(
                self.x + dx * start_distance, self.y + dy * start_distance,
                dx, dy, closest - start_distance))
            self.shot_visuals = self.shot_visuals[-MAX_PROJECTILES:]
        if arrow_target is not None:
            self.enemies.remove(arrow_target)
            self.snipes_destroyed += 1
            self.ghosts.append(Ghost(arrow_target.x, arrow_target.y))
            self.score += 100
            self._announce("Arrow destroyed! Ghost released!", "hit")
        elif isinstance(target, Ghost):
            self.ghosts.remove(target)
            self.ghosts_destroyed += 1
            self.explosions.append(Explosion(target.x, target.y, is_ghost=True,
                                             centre_height=target.centre_height))
            self.score += 50
            self._announce("Ghost destroyed!", "ghost")
        elif isinstance(target, Enemy):
            self.enemies.remove(target)
            self.snipes_destroyed += 1
            self.explosions.append(Explosion(target.x, target.y))
            self.score += 100
            self._announce("Snipe destroyed!", "explode")
        elif isinstance(target, Generator):
            target.health -= 1
            if target.health == 0:
                self.generators.remove(target)
                self.generators_destroyed += 1
                self.explosions.append(Explosion(target.x, target.y, is_generator=True))
                self.score += 500
                self._announce("Generator destroyed!", "generator")
            else:
                self._announce(f"Generator hit: {target.health} shots remaining", "hit")
        self._check_win()
        return True

    def _check_win(self) -> None:
        if self.state == "playing" and not self.enemies and not self.generators and not self.ghosts:
            self.state = "won"
            self.projectiles.clear()
            if not self.explosions:
                self._announce(MAZE_CLEARED_MESSAGE, "win")

    def _damage(self, amount: int) -> None:
        if self.hurt_seconds > 0 or self.state != "playing":
            return
        self.health = max(0, self.health - amount)
        self.hurt_seconds = 0.65
        self._announce("Hit! Keep moving!", "hurt")
        if self.health == 0:
            self.state = "lost"
            self._announce(RESULT_CONTROLS, "lose")

    def _update_enemies(self, seconds: float) -> None:
        for enemy in self.enemies:
            distance = math.hypot(enemy.x - self.x, enemy.y - self.y)
            if distance < 0.5:
                self._damage(self.difficulty.contact_damage)
            if enemy.target is None or math.hypot(enemy.x - enemy.target[0], enemy.y - enemy.target[1]) < 0.02:
                tile_x, tile_y = int(enemy.x), int(enemy.y)
                candidates = [(tile_x + dx, tile_y + dy) for dx, dy in NEIGHBOURS
                              if self.distances[tile_y + dy, tile_x + dx] >= 0]
                if candidates:
                    nx, ny = min(candidates, key=lambda cell: self.distances[cell[1], cell[0]])
                    enemy.target = (nx + 0.5, ny + 0.5)
            if enemy.target is not None and distance > 0.45:
                dx, dy = enemy.target[0] - enemy.x, enemy.target[1] - enemy.y
                length = math.hypot(dx, dy)
                if length > 0:
                    step = min(length, seconds * self.difficulty.enemy_speed)
                    previous_x, previous_y = enemy.x, enemy.y
                    enemy.x, enemy.y = self._move(enemy.x, enemy.y, dx / length * step, dy / length * step)
                    moved_x, moved_y = enemy.x - previous_x, enemy.y - previous_y
                    moved_distance = math.hypot(moved_x, moved_y)
                    # Show travel, including wall sliding, and retain it when stopped.
                    if moved_distance > 1e-8:
                        enemy.movement_direction = (moved_x / moved_distance, moved_y / moved_distance)
            enemy.cooldown_seconds -= seconds
            if enemy.cooldown_seconds <= 0 and 0.7 < distance < 9 and len(self.projectiles) < MAX_PROJECTILES:
                angle = math.atan2(self.y - enemy.y, self.x - enemy.x)
                if cast_ray(self.walls, enemy.x, enemy.y, math.cos(angle), math.sin(angle)).distance > distance:
                    angle += self.rng.uniform(-0.06, 0.06)
                    self.projectiles.append(Projectile(enemy.x, enemy.y, math.cos(angle), math.sin(angle)))
                    self.events.append("enemy_shot")
                    enemy.cooldown_seconds = self.rng.uniform(2.4, 3.8) * self.difficulty.firing_interval_multiplier

    def _update_generators(self, seconds: float) -> None:
        for generator in self.generators:
            generator.cooldown_seconds -= seconds
            if generator.cooldown_seconds > 0 or len(self.enemies) + len(self.ghosts) >= self.difficulty.enemy_limit:
                continue
            generator.cooldown_seconds = self.rng.uniform(6, 10) * self.difficulty.spawning_interval_multiplier
            offsets = list(NEIGHBOURS)
            self.rng.shuffle(offsets)
            for dx, dy in offsets:
                x, y = generator.x + dx, generator.y + dy
                if self.can_stand(x, y) and math.hypot(x - self.x, y - self.y) > 1.5 and all(
                        math.hypot(x - enemy.x, y - enemy.y) > 0.6 for enemy in [*self.enemies, *self.ghosts]):
                    self.enemies.append(Enemy(x, y, cooldown_seconds=2.5 * self.difficulty.firing_interval_multiplier))
                    break

    def _update_ghosts(self, seconds: float) -> None:
        remaining = []
        for ghost in self.ghosts:
            ghost.elapsed_seconds += seconds
            cell = (int(ghost.x), int(ghost.y))
            if ghost.target is None or math.hypot(ghost.x - ghost.target[0], ghost.y - ghost.target[1]) < 0.02:
                candidates = [(cell[0] + dx, cell[1] + dy) for dx, dy in NEIGHBOURS
                              if self.distances[cell[1] + dy, cell[0] + dx] >= 0]
                if candidates:
                    if 0 <= self.distances[cell[1], cell[0]] <= GHOST_PURSUIT_DISTANCE:
                        chosen = min(candidates, key=lambda point: self.distances[point[1], point[0]])
                    else:
                        choices = [point for point in candidates if point != ghost.previous_cell] or candidates
                        chosen = self.rng.choice(choices)
                    ghost.previous_cell = cell
                    ghost.target = (chosen[0] + 0.5, chosen[1] + 0.5)
            distance = math.hypot(ghost.x - self.x, ghost.y - self.y)
            if self.distances[cell[1], cell[0]] == 0:
                ghost.target = (self.x, self.y)
            if ghost.target is not None and distance > PLAYER_RADIUS + GHOST_RADIUS:
                dx, dy = ghost.target[0] - ghost.x, ghost.target[1] - ghost.y
                length = math.hypot(dx, dy)
                if length > 0:
                    step = min(length, seconds * self.difficulty.enemy_speed * GHOST_SPEED_MULTIPLIER)
                    ghost.x, ghost.y = self._move(ghost.x, ghost.y, dx / length * step, dy / length * step,
                                                radius=GHOST_RADIUS)
            distance = math.hypot(ghost.x - self.x, ghost.y - self.y)
            if (seconds > 0 and distance <= PLAYER_RADIUS + GHOST_RADIUS
                    and self.hurt_seconds <= 0 and self.state == "playing"):
                dx, dy = self.x - ghost.x, self.y - ghost.y
                # Adjacent points separated by a wall do not count as a bite.
                if distance == 0 or cast_ray(self.walls, ghost.x, ghost.y, dx / distance, dy / distance).distance > distance:
                    self._damage(self.difficulty.contact_damage)
                    self.ghosts_destroyed += 1
                    self.explosions.append(Explosion(ghost.x, ghost.y, is_ghost=True,
                                                     centre_height=ghost.centre_height))
                    self.events.append("ghost")
                    continue
            remaining.append(ghost)
        self.ghosts = remaining

    def _update_projectiles(self, seconds: float) -> None:
        remaining = []
        for projectile in self.projectiles:
            distance = seconds * self.difficulty.projectile_speed
            projectile.lifetime_seconds -= seconds
            wall_distance = cast_ray(self.walls, projectile.x, projectile.y, projectile.dx, projectile.dy).distance
            player_distance = ray_circle_distance(projectile.x, projectile.y, projectile.dx, projectile.dy,
                                                  self.x, self.y, PLAYER_RADIUS + 0.08)
            if player_distance <= distance and player_distance < wall_distance:
                self._damage(self.difficulty.projectile_damage)
            elif distance < wall_distance and projectile.lifetime_seconds > 0:
                projectile.x += projectile.dx * distance
                projectile.y += projectile.dy * distance
                remaining.append(projectile)
        self.projectiles = remaining

    def _update_explosions(self, seconds: float) -> None:
        for explosion in self.explosions:
            explosion.elapsed_seconds += seconds
        self.explosions = [explosion for explosion in self.explosions
                           if explosion.elapsed_seconds < explosion.duration_seconds]

    def _update_shot_visuals(self, seconds: float) -> None:
        distance = SHOT_VISUAL_SPEED * seconds
        for visual in self.shot_visuals:
            visual.elapsed_seconds += seconds
            visual.remaining_distance -= distance
            visual.x += visual.dx * distance
            visual.y += visual.dy * distance
        # The recorded nearest impact bounds each bolt even after its target is destroyed.
        self.shot_visuals = [visual for visual in self.shot_visuals if visual.remaining_distance > 0]

    def update(self, seconds: float) -> None:
        """
        Advance simulation steps and finish visual effects after victory.
        """
        if not math.isfinite(seconds) or not 0 <= seconds <= 0.1:
            raise ValueError("Simulation steps must be finite and between 0 and 0.1 seconds.")
        if self.state == "won" and self.explosions:
            self._update_explosions(seconds)
            self._update_shot_visuals(seconds)
            self.flash_seconds = max(0.0, self.flash_seconds - seconds)
            self.hurt_seconds = max(0.0, self.hurt_seconds - seconds)
            if not self.explosions:
                self.shot_visuals.clear()
                self._announce(MAZE_CLEARED_MESSAGE, "win")
            return
        if self.state != "playing":
            return
        self._update_explosions(seconds)
        self._update_shot_visuals(seconds)
        self.time_seconds += seconds
        for name in ("shot_cooldown_seconds", "hurt_seconds", "flash_seconds", "message_seconds"):
            setattr(self, name, max(0.0, getattr(self, name) - seconds))
        self._navigation_seconds -= seconds
        if self._navigation_seconds <= 0:
            self.distances = self._distance_field()
            self._navigation_seconds = 0.3
        self._update_enemies(seconds)
        self._update_ghosts(seconds)
        self._update_generators(seconds)
        self._update_projectiles(seconds)
        self._check_win()
