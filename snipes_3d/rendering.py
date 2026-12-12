"""
Ray-cast maze walls and depth-tested sprites into the yutu Braille framebuffer.
"""

from __future__ import annotations

import math

import numpy as np

from yutu.terminal import BrailleFramebuffer

from .hud import (PALETTE_BLACK, PALETTE_BRIGHT_BLUE, PALETTE_BRIGHT_CYAN,
                 PALETTE_BRIGHT_GREEN, PALETTE_BRIGHT_MAGENTA, PALETTE_BRIGHT_RED,
                 PALETTE_BROWN, PALETTE_DARK_GREY, PALETTE_GREEN, PALETTE_MAGENTA,
                 PALETTE_RED, PALETTE_WHITE, PALETTE_YELLOW)
from .world import (ARROW_WIDTH, GHOST_SCALE_FACTOR, SNIPE_SCALE_FACTOR,
                   SPRITE_FRAME_SECONDS, Enemy, Game, cast_ray)


FIELD_OF_VIEW_RADIANS          = math.radians(68)
WALL_COLOUR                    = np.array([70, 125, 255])
SNIPE_COLOUR                   = PALETTE_GREEN
GHOST_COLOUR                   = PALETTE_MAGENTA
GENERATOR_BLACK_PIXELS_VISIBLE = False
# Width, height and centre height in maze cells, shared by bodies and explosions.
SNIPE_DIMENSIONS               = (0.65 * SNIPE_SCALE_FACTOR, 0.70 * SNIPE_SCALE_FACTOR, 0.40)
GENERATOR_DIMENSIONS           = (0.75, 0.85, 0.425)
GHOST_DIMENSIONS               = (0.45 * GHOST_SCALE_FACTOR, 0.50 * GHOST_SCALE_FACTOR, 0.40)
PROJECTILE_DIMENSIONS          = (0.12, 0.12, 0.5)
PROJECTILE_TAIL_LENGTH         = 0.18
PROJECTILE_TAIL_WIDTH          = 0.04
PROJECTILE_TAIL_STEPS          = 6
DITHER                         = np.array([[0, 8, 2, 10], [12, 4, 14, 6], [3, 11, 1, 9], [15, 7, 13, 5]])


def make_sprite(rows: tuple[str, ...], palette: dict[str, tuple[int, int, int]]) -> np.ndarray:
    """
    Convert pixel artwork into an RGBA sprite with transparent margins.
    """
    if len({len(row) for row in rows}) != 1:
        raise ValueError("Sprite rows must have equal width.")
    result = np.zeros((len(rows), len(rows[0]), 4), dtype=np.uint8)
    for y, row in enumerate(rows):
        for x, symbol in enumerate(row):
            if symbol != ".":
                result[y, x, :3] = palette[symbol]
                result[y, x, 3] = 255
    return result


# An angular interpretation of the CP437 smiley
SNIPE_SPRITE = make_sprite((
    ".GGGGGGGGGG.",
    "GKKKKKKKKKKG",
    "GKKGGKKGGKKG",
    "GKKKKKKKKKKG",
    "GKKKKKKKKKKG",
    "GKKKKKKKKKKG",
    "GKKGGGGGGKKG",
    "GKKKGGGGKKKG",
    "GKKKKKKKKKKG",
    "GKKKKKKKKKKG",
    "GKKKKKKKKKKG",
    ".GGGGGGGGGG.",
), {"G": SNIPE_COLOUR, "K": PALETTE_BLACK})


GHOST_SPRITE = make_sprite((
    ".MMMMMMMMMM.",
    "MMMMMMMMMMMM",
    "MMMKKMMKKMMM",
    "MMMMMMMMMMMM",
    "MMMMMMMMMMMM",
    "MMMMMMMMMMMM",
    "MMMKKKKKKMMM",
    "MMMMKKKKMMMM",
    "MMMMMMMMMMMM",
    "MMMMMMMMMMMM",
    "MMMMMMMMMMMM",
    ".MMMMMMMMMM.",
), {"M": GHOST_COLOUR, "K": PALETTE_BLACK})


# Counterclockwise screen directions: right, up-right, up, up-left, and so on.
_ARROW_RIGHT = make_sprite((
    "...G...",
    "...GG..",
    "...GGG.",
    "GGGGGGG",
    "...GGG.",
    "...GG..",
    "...G...",
), {"G": SNIPE_COLOUR})
_ARROW_UP_RIGHT = make_sprite((
    "..GGGGG",
    "...GGGG",
    "....GGG",
    "...GGGG",
    "..GGG.G",
    ".GGG...",
    "GGG....",
), {"G": SNIPE_COLOUR})
ARROW_SPRITES = tuple(
    np.pad(np.rot90(sprite, turns), ((1, 1), (1, 1), (0, 0)))
    for turns in range(4)
    for sprite in (_ARROW_RIGHT, _ARROW_UP_RIGHT)
)


PROJECTILE_COLOUR = (110, 255, 40)
PROJECTILE_HIGHLIGHT_COLOUR = (255, 255, 180)
PROJECTILE_SPRITE = make_sprite((".G.", "GWG", ".G."),
                               {"G": PROJECTILE_COLOUR, "W": PROJECTILE_HIGHLIGHT_COLOUR})
PROJECTILE_TAIL_SPRITE = make_sprite(("G",), {"G": PROJECTILE_COLOUR})
PROJECTILE_TAIL_OFFSETS = tuple(
    PROJECTILE_TAIL_LENGTH * step / PROJECTILE_TAIL_STEPS
    for step in range(1, PROJECTILE_TAIL_STEPS + 1)
)


# Pixel representations of CP437 explosion glyphs
EXPLOSION_GLYPHS = {
    "░": (0x22, 0x88, 0x22, 0x88, 0x22, 0x88, 0x22, 0x88),
    "▓": (0xDD, 0x77, 0xDD, 0x77, 0xDD, 0x77, 0xDD, 0x77),
    "*": (0x00, 0x66, 0x3C, 0xFF, 0x3C, 0x66, 0x00, 0x00),
    "☼": (0x18, 0x5A, 0x3C, 0xE7, 0xE7, 0x3C, 0x5A, 0x18),
    "•": (0x00, 0x00, 0x18, 0x3C, 0x3C, 0x18, 0x00, 0x00),
    " ": (0x00,) * 8,
}
EXPLOSION_COLOURS = (PALETTE_WHITE, PALETTE_BRIGHT_CYAN, PALETTE_BRIGHT_RED,
                     PALETTE_RED, PALETTE_BROWN, PALETTE_DARK_GREY)
EXPLOSION_PATTERNS = (("░▓", "▓░"), ("▓░", "░▓"), ("░▓", "▓░"),
                      ("▓░", "░▓"), ("*☼", "*☼"), ("• ", "• "))


def _make_explosion_frames() -> tuple[np.ndarray, ...]:
    """
    Rasterise two by two glyph panels with an opaque black background.
    """
    frames = []
    for pattern, colour in zip(EXPLOSION_PATTERNS, EXPLOSION_COLOURS):
        pixels = np.zeros((16, 16, 4), dtype=np.uint8)
        pixels[:, :, 3] = 255
        for row, text in enumerate(pattern):
            for column, character in enumerate(text):
                glyph = np.array(EXPLOSION_GLYPHS[character], dtype=np.uint8)
                ink = (glyph[:, None] & (128 >> np.arange(8))) != 0
                pixels[row * 8:(row + 1) * 8, column * 8:(column + 1) * 8, :3][ink] = colour
        frames.append(pixels)
    return tuple(frames)


EXPLOSION_SPRITES = _make_explosion_frames()


# Pixel representations of CP437 characters
# Each corner meets its neighbour across the character-cell boundary.
ANIMATED_GLYPHS = {
    "▓": EXPLOSION_GLYPHS["▓"],
    "•": EXPLOSION_GLYPHS["•"],
    "┌": (0, 0, 0, 0x1F, 0x10, 0x10, 0x10, 0x10),
    "┐": (0, 0, 0, 0xF8, 0x08, 0x08, 0x08, 0x08),
    "└": (0x10, 0x10, 0x10, 0x10, 0x1F, 0, 0, 0),
    "┘": (0x08, 0x08, 0x08, 0x08, 0xF8, 0, 0, 0),
    "○": (0, 0x3C, 0x66, 0xC3, 0xC3, 0x66, 0x3C, 0),
    "☼": EXPLOSION_GLYPHS["☼"],
}
GENERATOR_COLOURS = (
    (PALETTE_WHITE, PALETTE_YELLOW, PALETTE_BRIGHT_MAGENTA, PALETTE_BRIGHT_RED),
    *((colour,) * 4 for colour in (PALETTE_YELLOW, PALETTE_BRIGHT_MAGENTA,
                                   PALETTE_BRIGHT_RED, PALETTE_BRIGHT_CYAN,
                                   PALETTE_BRIGHT_GREEN, PALETTE_BRIGHT_BLUE, PALETTE_RED)),
)
PLAYER_BULLET_COLOURS = (PALETTE_YELLOW, PALETTE_BRIGHT_CYAN)


def _glyph_panel(characters: tuple[str, ...], colours: tuple[tuple[int, int, int], ...],
                 opaque_background: bool = True) -> np.ndarray:
    """
    Draw character cells with an opaque black or transparent background.
    """
    pixels = np.zeros((8 * len(characters), 8 * len(characters[0]), 4), dtype=np.uint8)
    pixels[:, :, 3] = 255 if opaque_background else 0
    for row, text in enumerate(characters):
        for column, character in enumerate(text):
            glyph = np.array(ANIMATED_GLYPHS[character], dtype=np.uint8)
            ink = (glyph[:, None] & (128 >> np.arange(8))) != 0
            pixels[row * 8:(row + 1) * 8, column * 8:(column + 1) * 8][ink] = (
                *colours[row * len(text) + column], 255)
    return pixels


_BLANK_GENERATOR_SPRITE = np.zeros((16, 16, 4), dtype=np.uint8)
_BLANK_GENERATOR_SPRITE[:, :, 3] = 255 if GENERATOR_BLACK_PIXELS_VISIBLE else 0
GENERATOR_SPRITES = tuple(
    frame for colours in GENERATOR_COLOURS
    for frame in (_glyph_panel(("┌┐", "└┘"), colours, opaque_background=GENERATOR_BLACK_PIXELS_VISIBLE),
                  _BLANK_GENERATOR_SPRITE)
)
PLAYER_BULLET_SPRITES = tuple(
    _glyph_panel((character,), (colour,), opaque_background=False)
    for character, colour in zip(("○", "☼"), PLAYER_BULLET_COLOURS)
)
# Source frames 0–2 share the white shading; ghost destruction begins at frame 2.
GHOST_EXPLOSION_SPRITES = tuple(
    _glyph_panel((character,), (colour,))
    for character, colour in zip(("▓", "▓", "▓", "☼", "○", "•"),
                                 (PALETTE_WHITE,) * 3 + (PALETTE_BRIGHT_CYAN,
                                  PALETTE_BRIGHT_RED, PALETTE_RED))
)


class Raycaster:
    """
    Render a level view at two by four dots per terminal character.
    """

    def __init__(self, columns: int = 79, rows: int = 20, depth_test_enabled: bool = True):
        self.depth_test_enabled = depth_test_enabled
        self._arrow_directions: dict[int, tuple[Enemy, int]] = {}
        self.canvas = BrailleFramebuffer(columns, rows)
        self.resize(columns, rows)

    def resize(self, columns: int, rows: int) -> None:
        """
        Reallocate bounded view arrays after a terminal resize.
        """
        if columns < 16 or rows < 6:
            raise ValueError("The 3D view requires at least 16 columns and six rows.")
        self.canvas.resize(columns, rows)
        self.width, self.height = columns * 2, rows * 4
        self.rgb = np.zeros((self.height, self.width, 3), dtype=np.uint8)
        self.depths = np.full((self.height, self.width), np.inf)
        self.wall_depths = np.empty(self.width)
        self._screen_y, self._screen_x = np.indices((self.height, self.width))
        self._dither = DITHER[self._screen_y % 4, self._screen_x % 4]
        self._camera_x = (2 * (np.arange(self.width) + 0.5) / self.width - 1) * math.tan(FIELD_OF_VIEW_RADIANS / 2)
        self.focal_length = self.width / (2 * math.tan(FIELD_OF_VIEW_RADIANS / 2))

    def _walls(self, game: Game) -> None:
        cosine, sine = math.cos(game.angle), math.sin(game.angle)
        sides = np.empty(self.width)
        texture = np.empty(self.width)
        for column, camera_x in enumerate(self._camera_x):
            hit = cast_ray(game.walls, game.x, game.y, cosine - sine * camera_x, sine + cosine * camera_x)
            self.wall_depths[column] = max(0.03, hit.distance)
            sides[column], texture[column] = hit.side, hit.texture
        wall_height = self.focal_length / self.wall_depths
        top = self.height / 2 - wall_height / 2
        relative_y = (self._screen_y - top[None, :]) / wall_height[None, :]
        wall_mask = (relative_y >= 0) & (relative_y < 1)
        self.depths[wall_mask] = np.broadcast_to(self.wall_depths, self.depths.shape)[wall_mask]
        light = np.clip(1 / (1 + self.wall_depths * 0.13), 0.22, 1) * (1 - sides * 0.22)
        colours = (WALL_COLOUR[None, :] * light[:, None]).astype(np.uint8)
        # A fixed ordered pattern gives distant walls a quieter dot texture.
        density = np.clip(17 - self.wall_depths * 0.6, 7, 16)
        dots = wall_mask & (self._dither < density[None, :])
        self.rgb[dots] = np.broadcast_to(colours, self.rgb.shape)[dots]
        mortar = ((relative_y * 4) % 1 < 0.055) | (texture[None, :] < 0.045)
        self.rgb[wall_mask & mortar] = (12, 25, 60)

    def _sprite(self, game: Game, x: float, y: float, sprite: np.ndarray,
                world_width: float, world_height: float, centre_height: float) -> None:
        dx, dy = x - game.x, y - game.y
        cosine, sine = math.cos(game.angle), math.sin(game.angle)
        depth = dx * cosine + dy * sine
        if depth <= 0.04:
            return
        horizontal = -dx * sine + dy * cosine
        centre_x = self.width / 2 + self.focal_length * horizontal / depth
        centre_y = self.height / 2 + self.focal_length * (0.5 - centre_height) / depth
        width = max(1, self.focal_length * world_width / depth)
        height = max(1, self.focal_length * world_height / depth)
        left, top = centre_x - width / 2, centre_y - height / 2
        x0, x1 = max(0, math.floor(left)), min(self.width, math.ceil(left + width))
        y0, y1 = max(0, math.floor(top)), min(self.height, math.ceil(top + height))
        if x0 >= x1 or y0 >= y1:
            return
        source_x = np.clip(((np.arange(x0, x1) - left) / width * sprite.shape[1]).astype(int), 0, sprite.shape[1] - 1)
        source_y = np.clip(((np.arange(y0, y1) - top) / height * sprite.shape[0]).astype(int), 0, sprite.shape[0] - 1)
        pixels = sprite[source_y[:, None], source_x[None, :]]
        visible = (pixels[:, :, 3] != 0) & (depth < self.wall_depths[None, x0:x1])
        self.rgb[y0:y1, x0:x1][visible] = pixels[:, :, :3][visible]
        self.depths[y0:y1, x0:x1][visible] = depth

    def _map(self, game: Game) -> None:
        height, width = game.walls.shape
        if width + 4 > self.width or height + 4 > self.height:
            return
        # Keep the normal maze clear of the crosshair, with a small edge margin.
        scale = max(1, min((self.width // 3) // width, (self.height // 2) // height, 4))
        left, top = self.width - width * scale - 3, self.height - height * scale - 3
        self.rgb[max(0, top - 2):top + height * scale + 2, max(0, left - 2):left + width * scale + 2] = 0
        self.depths[max(0, top - 2):top + height * scale + 2, max(0, left - 2):left + width * scale + 2] = 0
        tiles = np.repeat(np.repeat(game.walls, scale, axis=0), scale, axis=1)
        region = self.rgb[top:top + height * scale, left:left + width * scale]
        region[tiles] = (50, 90, 230)
        for items, colour in ((game.generators, (255, 180, 45)), (game.enemies, SNIPE_COLOUR),
                              (game.ghosts, GHOST_COLOUR)):
            for item in items:
                x, y = left + int(item.x * scale), top + int(item.y * scale)
                self.rgb[y:y + 2, x:x + 2] = colour
        x, y = left + int(game.x * scale), top + int(game.y * scale)
        self.rgb[y:y + 2, x:x + 2] = PALETTE_WHITE
        for step in range(1, scale + 1):
            px, py = x + round(math.cos(game.angle) * step), y + round(math.sin(game.angle) * step)
            if 0 <= px < self.width and 0 <= py < self.height:
                self.rgb[py, px] = PALETTE_WHITE

    def _snipe_arrow(self, game: Game, enemy: Enemy) -> tuple[float, float, np.ndarray, float, float, float] | None:
        """
        Place a camera-facing arrow beside the face, slightly towards the camera.
        """
        pose = game.snipe_arrow_pose(enemy)
        if pose is None:
            return None
        x, y, direction = pose
        self._arrow_directions[id(enemy)] = (enemy, direction)
        return x, y, ARROW_SPRITES[direction], ARROW_WIDTH, ARROW_WIDTH, 0.40

    def render_rgb(self, game: Game, map_enabled: bool = False) -> np.ndarray:
        """
        Draw the scene into a reusable RGB array, without Braille conversion.
        """
        self.rgb.fill(0)
        self.depths.fill(np.inf)
        floor = (self._screen_y > self.height / 2) & (self._screen_x % 6 == 0) & (self._screen_y % 6 == 0)
        self.rgb[floor] = (35, 40, 65)
        self._walls(game)
        # Retain only living entities, including across restarts with a new Game.
        self._arrow_directions = {id(enemy): self._arrow_directions[id(enemy)]
                                  for enemy in game.enemies if id(enemy) in self._arrow_directions}
        sprites = [(item.x, item.y, SNIPE_SPRITE, *SNIPE_DIMENSIONS) for item in game.enemies]
        sprites += [(item.x, item.y, GHOST_SPRITE, *GHOST_DIMENSIONS[:2], item.centre_height)
                    for item in game.ghosts]
        for enemy in game.enemies:
            arrow = self._snipe_arrow(game, enemy)
            if arrow is not None:
                sprites.append(arrow)
        animation_tick = math.floor(game.time_seconds / SPRITE_FRAME_SECONDS + 1e-9)
        sprites += [(item.x, item.y, GENERATOR_SPRITES[
            (animation_tick + item.animation_offset) % len(GENERATOR_SPRITES)],
            *GENERATOR_DIMENSIONS) for item in game.generators]
        for item in game.explosions:
            dimensions = GHOST_DIMENSIONS if item.is_ghost else (
                GENERATOR_DIMENSIONS if item.is_generator else SNIPE_DIMENSIONS)
            frames = GHOST_EXPLOSION_SPRITES if item.is_ghost else EXPLOSION_SPRITES
            height = dimensions[2] if item.centre_height is None else item.centre_height
            sprites.append((item.x, item.y, frames[item.frame_index], *dimensions[:2], height))
        for item in game.projectiles:
            sprites.append((item.x, item.y, PROJECTILE_SPRITE, *PROJECTILE_DIMENSIONS))
            # Overlapping small billboards form a shaft behind the velocity vector.
            # Sorting with the scene preserves foreshortening and head/wall occlusion.
            sprites.extend((item.x - item.dx * offset, item.y - item.dy * offset,
                            PROJECTILE_TAIL_SPRITE, PROJECTILE_TAIL_WIDTH,
                            PROJECTILE_TAIL_WIDTH, PROJECTILE_DIMENSIONS[2])
                           for offset in PROJECTILE_TAIL_OFFSETS)
        sprites += [(item.x, item.y, PLAYER_BULLET_SPRITES[
            math.floor(item.elapsed_seconds / SPRITE_FRAME_SECONDS + 1e-9) % len(PLAYER_BULLET_SPRITES)],
            0.20, 0.20, 0.5) for item in game.shot_visuals]
        cosine, sine = math.cos(game.angle), math.sin(game.angle)
        sprites.sort(key=lambda item: (item[0] - game.x) * cosine + (item[1] - game.y) * sine, reverse=True)
        for item in sprites:
            self._sprite(game, *item)
        centre_x, centre_y = self.width // 2, self.height // 2
        for offset in (-3, -2, 2, 3):
            self.rgb[centre_y, centre_x + offset] = (255, 255, 240)
            self.rgb[centre_y + offset, centre_x] = (255, 255, 240)
            self.depths[centre_y, centre_x + offset] = 0
            self.depths[centre_y + offset, centre_x] = 0
        gun_height = max(6, self.height // 7)
        self.rgb[-gun_height:, centre_x - 3:centre_x + 4] = (135, 145, 165)
        # Interface artwork is in front of every world surface.
        self.depths[-gun_height:, centre_x - 3:centre_x + 4] = 0
        self.rgb[-gun_height + 2:, centre_x:centre_x + 2] = (45, 50, 65)
        if game.flash_seconds > 0:
            self.rgb[-gun_height - 3:-gun_height, centre_x - 5:centre_x + 6] = (255, 220, 60)
            self.depths[-gun_height - 3:-gun_height, centre_x - 5:centre_x + 6] = 0
        if game.hurt_seconds > 0.35:
            self.rgb[[0, -1], :] = (255, 55, 55)
            self.rgb[:, [0, -1]] = (255, 55, 55)
            self.depths[[0, -1], :] = 0
            self.depths[:, [0, -1]] = 0
        if map_enabled:
            self._map(game)
        return self.rgb

    def render(self, game: Game, map_enabled: bool = False, colour_enabled: bool = True) -> BrailleFramebuffer:
        """
        Convert the scene into coloured or monochrome yutu Braille cells.
        """
        self.render_rgb(game, map_enabled)
        visible = np.any(self.rgb != 0, axis=2)
        y, x = np.nonzero(visible)
        points = np.column_stack((x, y))
        self.canvas.draw_points(points, self.rgb[visible] if colour_enabled else None,
                                depths=self.depths[visible], depth_test_enabled=self.depth_test_enabled)
        return self.canvas
