"""
Navigate mazes and engage targets for unattended play.
"""

from collections import deque
import math

from .world import (ENEMY_RADIUS, GENERATOR_RADIUS, GHOST_RADIUS, NEIGHBOURS, PLAYER_RADIUS,
                    Enemy, Game, Generator, Ghost, cast_ray, ray_circle_distance)


RESTART_DELAY_SECONDS       = 3.0
WAYPOINT_TOLERANCE          = 0.02
MOVEMENT_ANGLE_LIMIT        = math.radians(20)
THREAT_DISTANCE             = 3.0
STRAFE_LOOKAHEAD_SECONDS    = 0.5
STRAFE_CLEARANCE_MARGIN     = 0.05
STRAFE_TRACKING_FACTOR      = 0.7
PROJECTILE_AVOIDANCE_RADIUS = PLAYER_RADIUS + 0.08 + STRAFE_CLEARANCE_MARGIN

Target = Enemy | Generator | Ghost
Cell = tuple[int, int]


class DemoController:
    """
    Apply ordinary player actions and request restarts after completed games. Navigation may inspect the maze, but shots require a clear line of sight. Decisions do not consume the game random sequence. A replacement game resets
    navigation and timing automatically.
    """

    def __init__(self, move_speed: float, turn_speed: float):
        if not all(math.isfinite(value) and value > 0 for value in (move_speed, turn_speed)):
            raise ValueError("Demo movement and turning speeds must be finite and positive.")
        self.move_speed = move_speed
        self.turn_speed = turn_speed
        self._game: Game | None = None
        self._target: Target | None = None
        self._destination: Cell | None = None
        self._route: deque[Cell] = deque()
        self._finished_seconds = 0.0
        self._strafe_direction = 1

    def advance(self, game: Game, seconds: float) -> bool:
        """
        Apply one simulation step and return whether a new maze is due. Call
        only while play is unpaused, after updating the world. Steps must be finite and between zero and 0.1 seconds, as for `Game.update`.
        """
        if not math.isfinite(seconds) or not 0 <= seconds <= 0.1:
            raise ValueError("Demo steps must be finite and between 0 and 0.1 seconds.")
        if game is not self._game:
            self._game = game
            self._target = None
            self._destination = None
            self._route.clear()
            self._finished_seconds = 0.0
            self._strafe_direction = 1
        if seconds == 0:
            return False
        if game.state != "playing":
            # Allow the final explosions to finish before holding the result.
            if not game.explosions or game.state == "lost":
                self._finished_seconds += seconds
            return self._finished_seconds >= RESTART_DELAY_SECONDS

        targets = [*game.enemies, *game.ghosts, *game.generators]
        visible = [target for target in targets if self._visible(game, target)]
        threats = [target for target in visible if not isinstance(target, Generator)
                   and math.hypot(target.x - game.x, target.y - game.y) < THREAT_DISTANCE]
        candidates = threats or visible
        # Retain an aim until the target disappears or a nearby threat intervenes.
        if not any(target is self._target for target in candidates):
            self._target = min(candidates, key=lambda target: math.hypot(
                target.x - game.x, target.y - game.y), default=None)
        if self._target is not None:
            self._engage(game, self._target, seconds)
        else:
            self._navigate(game, targets, seconds)
        return False

    @staticmethod
    def _visible(game: Game, target: Target) -> bool:
        """
        Check whether a target centre can be seen without crossing a wall.
        """
        dx, dy = target.x - game.x, target.y - game.y
        distance = math.hypot(dx, dy)
        return distance == 0 or cast_ray(game.walls, game.x, game.y,
                                         dx / distance, dy / distance).distance > distance

    def _turn_towards(self, game: Game, x: float, y: float, seconds: float) -> float:
        """
        Turn at player speed and return the remaining signed angle.
        """
        difference = (math.atan2(y - game.y, x - game.x) - game.angle + math.pi) % math.tau - math.pi
        limit = self.turn_speed * seconds
        rotation = max(-limit, min(limit, difference))
        game.turn(rotation)
        return difference - rotation

    def _engage(self, game: Game, target: Target, seconds: float) -> None:
        """
        Strafe, aim smoothly and fire only when the crosshair intersects the target.
        """
        self._strafe(game, target, seconds)
        self._turn_towards(game, target.x, target.y, seconds)
        dx, dy = math.cos(game.angle), math.sin(game.angle)
        radius = GENERATOR_RADIUS if isinstance(target, Generator) else (
            GHOST_RADIUS if isinstance(target, Ghost) else ENEMY_RADIUS)
        distance = ray_circle_distance(game.x, game.y, dx, dy, target.x, target.y, radius)
        if distance < cast_ray(game.walls, game.x, game.y, dx, dy).distance:
            game.fire()

    @staticmethod
    def _projectile_clearance(game: Game, sideways_speed: float) -> float:
        """
        Estimate the nearest projectile approach during a short sideways move.
        """
        velocity_x = -math.sin(game.angle) * sideways_speed
        velocity_y = math.cos(game.angle) * sideways_speed
        clearance = math.inf
        for projectile in game.projectiles:
            speed = game.difficulty.projectile_speed
            wall_distance = cast_ray(game.walls, projectile.x, projectile.y,
                                     projectile.dx, projectile.dy).distance
            horizon = min(STRAFE_LOOKAHEAD_SECONDS, projectile.lifetime_seconds, wall_distance / speed)
            dx, dy = projectile.x - game.x, projectile.y - game.y
            relative_x = projectile.dx * speed - velocity_x
            relative_y = projectile.dy * speed - velocity_y
            relative_speed_squared = relative_x ** 2 + relative_y ** 2
            closest_seconds = (max(0, min(horizon, -(dx * relative_x + dy * relative_y)
                                         / relative_speed_squared)) if relative_speed_squared else 0)
            clearance = min(clearance, math.hypot(dx + relative_x * closest_seconds,
                                                 dy + relative_y * closest_seconds))
        return clearance

    def _strafe(self, game: Game, target: Target, seconds: float) -> None:
        """
        Circle mobile targets or dodge shots without crossing walls or losing aim.
        """
        dx, dy = target.x - game.x, target.y - game.y
        angle = (math.atan2(dy, dx) - game.angle + math.pi) % math.tau - math.pi
        if abs(angle) > MOVEMENT_ANGLE_LIMIT:
            return
        stationary_clearance = self._projectile_clearance(game, 0)
        threatened = stationary_clearance < PROJECTILE_AVOIDANCE_RADIUS
        if isinstance(target, Generator) and not threatened:
            return
        # Keep nearby targets within the ordinary turning rate while circling.
        speed = min(self.move_speed, math.hypot(dx, dy) * self.turn_speed * STRAFE_TRACKING_FACTOR)
        distance = speed * seconds
        if distance == 0:
            return
        candidates = []
        for direction in (self._strafe_direction, -self._strafe_direction):
            offset_x = -math.sin(game.angle) * distance * direction
            offset_y = math.cos(game.angle) * distance * direction
            # Check the whole segment so larger simulation steps cannot cut corners.
            sample_count = max(1, math.ceil(distance / STRAFE_CLEARANCE_MARGIN))
            if not all(game.can_stand(game.x + offset_x * index / sample_count,
                                      game.y + offset_y * index / sample_count)
                       for index in range(1, sample_count + 1)):
                continue
            x, y = game.x + offset_x, game.y + offset_y
            target_distance = math.hypot(target.x - x, target.y - y)
            if target_distance and cast_ray(game.walls, x, y, (target.x - x) / target_distance,
                                            (target.y - y) / target_distance).distance <= target_distance:
                continue
            clearance = self._projectile_clearance(game, direction * speed)
            candidates.append((direction, clearance))
        if not candidates:
            return
        direction, clearance = candidates[0]
        # Keep the current direction unless another route gives appreciably more room.
        for alternative, alternative_clearance in candidates[1:]:
            if alternative_clearance > clearance + STRAFE_CLEARANCE_MARGIN:
                direction, clearance = alternative, alternative_clearance
        if clearance < min(stationary_clearance, PROJECTILE_AVOIDANCE_RADIUS):
            return
        self._strafe_direction = direction
        game.move(0, direction * distance)
        # Combat may move across a junction; resume navigation from the new cell.
        self._route.clear()

    def _plan_route(self, game: Game, destinations: set[Cell]) -> None:
        """
        Find a shortest corridor route to the nearest reachable destination.
        """
        start = (int(game.x), int(game.y))
        parents: dict[Cell, Cell | None] = {start: None}
        queue = deque([start])
        height, width = game.walls.shape
        self._route.clear()
        self._destination = None
        while queue:
            cell = queue.popleft()
            if cell in destinations:
                self._destination = cell
                while cell is not None:
                    self._route.appendleft(cell)
                    cell = parents[cell]
                return
            for dx, dy in NEIGHBOURS:
                neighbour = (cell[0] + dx, cell[1] + dy)
                x, y = neighbour
                if (0 <= x < width and 0 <= y < height and not game.walls[y, x]
                        and neighbour not in parents):
                    parents[neighbour] = cell
                    queue.append(neighbour)

    def _navigate(self, game: Game, targets: list[Target], seconds: float) -> None:
        """
        Follow cell centres towards generators, then remaining mobile targets.
        """
        destinations = {(int(target.x), int(target.y)) for target in (game.generators or targets)}
        if not self._route or self._destination not in destinations:
            self._plan_route(game, destinations)
        while self._route:
            x, y = self._route[0]
            dx, dy = x + 0.5 - game.x, y + 0.5 - game.y
            distance = math.hypot(dx, dy)
            if distance > WAYPOINT_TOLERANCE:
                break
            self._route.popleft()
        if not self._route:
            return
        remaining_angle = self._turn_towards(game, x + 0.5, y + 0.5, seconds)
        if abs(remaining_angle) > MOVEMENT_ANGLE_LIMIT:
            return
        # Keep the route centred through corners, even while the view is turning.
        step = min(distance, self.move_speed * seconds)
        cosine, sine = math.cos(game.angle), math.sin(game.angle)
        game.move((dx * cosine + dy * sine) / distance * step,
                  (-dx * sine + dy * cosine) / distance * step)
