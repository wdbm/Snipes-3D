"""
Run the graphical interface (Pygame or VisPy) with a shared pixel interface.
"""

import math

import numpy as np
import pygame

from yutu.pixel import PygameFramebufferPresenter, VispyFramebufferPresenter, WindowEvent, fit_rectangle

from .controller import GameController
from .display_settings import (DEFAULT_RESOLUTION, DEFAULT_WINDOW_SIZE, focused_screen_position,
                              validate_resolution, validate_window_size)
from .hud import (BANNER_BACKGROUND, BANNER_FOREGROUND, BANNER_HEALTH_WARNING,
                 BANNER_HIGHLIGHT, GAME_TITLE, PALETTE_BLACK,
                 banner_text, entity_statistics)
from .rendering import ARROW_SPRITES, GHOST_SPRITE, GENERATOR_SPRITES, SNIPE_SPRITE


# Logical interface coordinates are independent of the initial window size.
FRAME_SIZE                       = (960, 720)
SCENE_SIZE                       = DEFAULT_RESOLUTION
SCENE_TOP                        = 96
SCENE_HEIGHT                     = 564
SNIPE_BANNER_SPRITE              = np.zeros((12, 24, 4), dtype=np.uint8)
SNIPE_BANNER_SPRITE[:, :12]      = SNIPE_SPRITE
SNIPE_BANNER_SPRITE[1:10, 14:23] = ARROW_SPRITES[0]


class PixelInterface:
    """
    Compose HUD text and enlarged scene pixels into one RGB frame.
    """

    def __init__(self):
        pygame.font.init()
        self.scale = 0
        self._resize_for_scene(SCENE_SIZE)

    def _resize_for_scene(self, size: tuple[int, int]) -> None:
        """
        Keep scene detail through composition while scaling the fixed interface layout.
        """
        scale = max(1, math.ceil(size[0] / FRAME_SIZE[0]), math.ceil(size[1] / SCENE_HEIGHT))
        if scale == self.scale:
            return
        self.scale = scale
        self.frame_size = (FRAME_SIZE[0] * scale, FRAME_SIZE[1] * scale)
        self.surface = pygame.Surface(self.frame_size)
        self.font = pygame.font.SysFont("monospace", 18 * scale)
        self.menu_font = pygame.font.SysFont("monospace", 22 * scale)

    def _text(self, text: str, position: tuple[int, int], colour: tuple[int, int, int] = (235, 235, 235)) -> None:
        self.surface.blit(self.font.render(text, True, colour),
                          (position[0] * self.scale, position[1] * self.scale))

    def _banner(self, controller: GameController) -> None:
        """
        Draw a banner with separate destroyed and remaining counts.
        """
        def display_colour(rgb):
            if controller.colour_enabled:
                return rgb
            grey = (rgb[0] * 77 + rgb[1] * 150 + rgb[2] * 29) >> 8
            return (grey, grey, grey)

        background, foreground, highlight = map(display_colour,
                                               (BANNER_BACKGROUND, BANNER_FOREGROUND, BANNER_HIGHLIGHT))
        scale = self.scale
        self.surface.fill(background, (0, 0, self.frame_size[0], SCENE_TOP * scale))
        game = controller.game
        health_text, skill_text, time_text, score_text = banner_text(game)
        self._text(GAME_TITLE.upper(), (10, 8), foreground)
        health_colour = display_colour(BANNER_HEALTH_WARNING) if game.health == 0 else foreground
        self._text(health_text, (10, 68), health_colour)
        for x in (160, 320, 500, 680):
            pygame.draw.line(self.surface, foreground, (x * scale, 4 * scale), (x * scale, 90 * scale), 2 * scale)
        for x, (_, destroyed, remaining), sprite in zip(
                (172, 342, 522), entity_statistics(game), (GENERATOR_SPRITES[2], SNIPE_BANNER_SPRITE, GHOST_SPRITE)):
            for y, count, colour in ((8, destroyed, highlight), (38, remaining, foreground)):
                icon = np.empty((*sprite.shape[:2], 3), dtype=np.uint8)
                icon[:] = background
                icon[np.any(sprite[:, :, :3] != 0, axis=2)] = colour
                surface = pygame.surfarray.make_surface(icon.transpose(1, 0, 2))
                icon_width = round(26 * scale * sprite.shape[1] / sprite.shape[0])
                self.surface.blit(pygame.transform.scale(surface, (icon_width, 26 * scale)),
                                  (x * scale, (y - 3) * scale))
                self._text(str(count), (x + 66, y), colour)
        self._text(skill_text, (704, 8), foreground)
        self._text(time_text, (704, 38), foreground)
        self._text(score_text, (704, 68), foreground)

    def render(self, controller: GameController, backend: str) -> np.ndarray:
        """
        Return a full window frame, preserving scene colours per pixel.
        """
        pixels = controller.renderer.render_rgb(controller.game, controller.map_enabled)
        self._resize_for_scene((pixels.shape[1], pixels.shape[0]))
        scale = self.scale
        if not controller.colour_enabled:
            values = pixels.astype(np.uint16)
            grey = ((values[:, :, 0] * 77 + values[:, :, 1] * 150 + values[:, :, 2] * 29) >> 8).astype(np.uint8)
            pixels = np.repeat(grey[:, :, None], 3, axis=2)
        scene = pygame.surfarray.make_surface(pixels.transpose(1, 0, 2))
        self.surface.fill(PALETTE_BLACK)
        x, y, width, height = fit_rectangle(scene.get_size(), (self.frame_size[0], SCENE_HEIGHT * scale))
        self.surface.blit(pygame.transform.scale(scene, (width, height)), (x, SCENE_TOP * scale + y))
        self._banner(controller)
        self._text(controller.status_text(), (10, 668))
        self._text(controller.footer_text(), (10, 694))
        lines = controller.overlay_lines()
        if lines:
            width = min(self.frame_size[0] - 24 * scale, max(self.menu_font.size(line)[0] for line in lines) + 32 * scale)
            height = (len(lines) * 28 + 24) * scale
            rectangle = pygame.Rect((self.frame_size[0] - width) // 2,
                                    SCENE_TOP * scale + (SCENE_HEIGHT * scale - height) // 2, width, height)
            pygame.draw.rect(self.surface, (16, 16, 16), rectangle)
            pygame.draw.rect(self.surface, (180, 180, 180), rectangle, 2 * scale)
            for index, line in enumerate(lines):
                text = self.menu_font.render(line, True, (240, 240, 240))
                left = rectangle.left + 16 * scale if controller.overlay in ("intro", "help") else rectangle.centerx - text.get_width() // 2
                self.surface.blit(text, (left, rectangle.top + (12 + index * 28) * scale))
        return pygame.surfarray.array3d(self.surface).transpose(1, 0, 2)


class GraphicalGame(GameController):
    """
    Apply native key events and fixed simulation steps to either pixel presenter.
    """

    def __init__(self, *args, backend: str = "pygame", window_size: tuple[int, int] = DEFAULT_WINDOW_SIZE,
                 resolution: tuple[int, int] = DEFAULT_RESOLUTION, **kwargs):
        if backend not in ("pygame", "vispy"):
            raise ValueError("Graphical backend must be pygame or vispy.")
        validate_window_size(window_size)
        validate_resolution(resolution)
        super().__init__(*args, **kwargs)
        self.backend = backend
        self.window_size = window_size
        self.resolution = resolution
        self.presenter = None
        self.renderer.resize(resolution[0] // 2, resolution[1] // 4)
        self.focused = True
        self._physical_keys: set[str] = set()
        self.interface = None

    def handle_event(self, event: WindowEvent) -> bool:
        """
        Apply a key transition once, clearing movement whenever focus is lost.
        """
        if event.kind == "close":
            return False
        if event.kind == "focus":
            self.focused = event.focused
            if not self.focused:
                self._physical_keys.clear()
                self.focus_lost()
                self.clock.accumulated_seconds = 0
            return True
        if event.kind != "key":
            return True
        if not event.pressed:
            self._physical_keys.discard(event.key)
            self.held.discard(event.key)
            return True
        if event.key in self._physical_keys or not self.focused:
            return True
        self._physical_keys.add(event.key)
        if event.modified:
            return True
        if event.key == "f11":
            if self.presenter is not None:
                self.presenter.set_fullscreen(not self.presenter.fullscreen)
                self._clear_controls()
            return True
        self.held.add(event.key)
        return self.command(event.key)

    def advance(self, elapsed_seconds: float, view_available: bool = True) -> None:
        """
        Advance shared simulation only while the window is focused and available.
        """
        super().advance(elapsed_seconds, view_available=view_available and self.focused)

    def frame(self, elapsed_seconds: float) -> np.ndarray:
        """
        Advance play and compose the current window image.
        """
        self.advance(elapsed_seconds)
        return self.interface.render(self, self.backend)

    def run(self) -> None:
        """
        Open the selected window and restore graphics and sound on exit.
        """
        presenter = None
        try:
            position = focused_screen_position(self.window_size)
            self.interface = PixelInterface()
            presenter_type = PygameFramebufferPresenter if self.backend == "pygame" else VispyFramebufferPresenter
            placement = {} if position is None else {"position": position}
            presenter = presenter_type(self.window_size, title=f"{GAME_TITLE} — {self.backend}", **placement)
            self.presenter = presenter
            presenter.run(self.frame, self.handle_event, self.frame_rate)
        except KeyboardInterrupt:
            pass
        finally:
            if presenter is not None:
                presenter.close()
            self.presenter = None
            self._clear_controls()
            self.sound.close()
            pygame.font.quit()
