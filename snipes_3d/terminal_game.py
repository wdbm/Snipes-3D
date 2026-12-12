"""
Run the terminal interface with yutu colour presentation and timing.
"""

import curses
import time

from yutu.terminal import BraillePresenter
from yutu.terminal_input import TerminalInput

from .controller import GameController, MOVE_SPEED, MOVE_STEP, TURN_SPEED, TURN_STEP
from .hud import TERMINAL_BANNER_ROWS, banner_text, terminal_banner


MINIMUM_COLUMNS = 52
MINIMUM_ROWS = 20
MAXIMUM_VIEW_COLUMNS = 120
MAXIMUM_VIEW_ROWS = 36
COMMAND_MODIFIERS = 2 | 4 | 8 | 16 | 32


class TerminalGame(GameController):
    """
    Input and presentation (without tying simulation speed to frame rate)
    """

    uses_braille = True

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.presenter = BraillePresenter(self.renderer.canvas, self.colour_enabled)
        self.view = None
        self.dimensions = None
        self.keyboard = TerminalInput()
        self._banner_attributes = None
        self._health_warning_attribute = None

    def _clear_controls(self) -> None:
        self.keyboard.clear()
        super()._clear_controls()

    def _toggle_colour(self) -> None:
        super()._toggle_colour()
        self.presenter.toggle_colour()
        self._initialise_banner_colours()

    def _initialise_banner_colours(self) -> None:
        """
        Allocate banner colours after the framebuffer palette without replacing it.
        """
        self._banner_attributes = None
        self._health_warning_attribute = None
        if not self.presenter.colour_available:
            return
        first_pair = len(self.presenter._colour_attributes) + 1
        if first_pair + 1 >= min(curses.COLOR_PAIRS, 256):
            return
        background = 19 if curses.COLORS >= 256 else curses.COLOR_BLUE
        foreground = 231 if curses.COLORS >= 256 else curses.COLOR_WHITE
        highlight = 87 if curses.COLORS >= 256 else curses.COLOR_CYAN
        try:
            curses.init_pair(first_pair, foreground, background)
            curses.init_pair(first_pair + 1, highlight, background)
            self._banner_attributes = (curses.color_pair(first_pair), curses.color_pair(first_pair + 1))
            if first_pair + 2 < min(curses.COLOR_PAIRS, 256):
                # The 256-colour palette approximates #FF5555 with #FF5F5F.
                warning = 203 if curses.COLORS >= 256 else curses.COLOR_RED
                curses.init_pair(first_pair + 2, warning, background)
                self._health_warning_attribute = curses.color_pair(first_pair + 2)
        except curses.error:
            return

    def _input(self, screen, view_available: bool) -> bool:
        for event in self.keyboard.poll(screen.getch):
            self.keyboard.apply(event)
            key = event.key
            if event.kind == "focus":
                if not self.keyboard.focused:
                    self.focus_lost()
                continue
            if event.kind != "press":
                continue
            if key == "c" and event.modifiers & 4:
                return False
            if event.modifiers & COMMAND_MODIFIERS or not self.keyboard.focused:
                continue
            if not self.command(key, continuous=self.keyboard.enhanced, view_available=view_available):
                return False
        return True

    def _held_input(self, seconds: float) -> None:
        """
        Apply held controls at simulation speed, with normalised diagonal motion.
        """
        if not self.keyboard.enhanced or not self.keyboard.focused:
            return
        if self.overlay is not None or self.game.state != "playing":
            self._clear_controls()
            return
        keys = {key for key, event in self.keyboard.held.items()
                if not event.modifiers & COMMAND_MODIFIERS}
        self.apply_movement(keys, seconds)

    def _layout(self, screen) -> bool:
        rows, columns = screen.getmaxyx()
        if self.dimensions != (rows, columns):
            self.dimensions = rows, columns
            screen.erase()
            self.view = None
            if rows >= MINIMUM_ROWS and columns >= MINIMUM_COLUMNS:
                view_columns = min(columns - 1, MAXIMUM_VIEW_COLUMNS)
                view_rows = min(rows - TERMINAL_BANNER_ROWS - 2, MAXIMUM_VIEW_ROWS)
                self.renderer.resize(view_columns, view_rows)
                # Leave the lower-right character unused to avoid curses wrapping.
                self.view = screen.derwin(view_rows, view_columns + 1, TERMINAL_BANNER_ROWS,
                                          (columns - view_columns - 1) // 2)
        return self.view is not None

    @staticmethod
    def _line(window, row: int, text: str, attribute: int = 0) -> None:
        rows, columns = window.getmaxyx()
        if 0 <= row < rows and columns > 1:
            window.addnstr(row, 0, text.ljust(columns - 1), columns - 1, attribute)

    def _hud(self, screen) -> None:
        game = self.game
        colour = "on" if self.presenter.colour_enabled and self.presenter.colour_available else "off"
        attributes = self._banner_attributes if colour == "on" else None
        for row, text in enumerate(terminal_banner(game, self.dimensions[1])):
            attribute = attributes[0] if attributes else curses.A_REVERSE
            self._line(screen, row, text, attribute | curses.A_BOLD)
            if row == 0 and attributes:
                fields = text.split("|")
                column = len(fields[0]) + 1
                for field in fields[1:4]:
                    screen.addnstr(row, column, field, len(field), attributes[1] | curses.A_BOLD)
                    column += len(field) + 1
        if game.health == 0 and attributes and self._health_warning_attribute is not None:
            health_text = banner_text(game)[0]
            screen.addnstr(2, 0, health_text, len(health_text), self._health_warning_attribute | curses.A_BOLD)
        self._line(screen, self.dimensions[0] - 2, " " + self.status_text())
        self._line(screen, self.dimensions[0] - 1, " " + self.footer_text())

    def _overlay(self) -> None:
        lines = self.overlay_lines()
        if not lines:
            return
        rows, columns = self.view.getmaxyx()
        if len(lines) + 2 > rows and self.overlay in ("intro", "help"):
            lines = self.overlay_lines(compact_help=True)
        width = min(columns - 2, max(map(len, lines)) + 4)
        left, top = (columns - width) // 2, max(0, (rows - len(lines) - 2) // 2)
        for offset, text in enumerate(("", *lines, "")):
            if top + offset < rows:
                formatted = ("  " + text).ljust(width) if self.overlay in ("intro", "help") else text.center(width)
                self.view.addnstr(top + offset, left, formatted, width, curses.A_REVERSE)
        self.view.noutrefresh()
        curses.doupdate()

    def _run(self, screen) -> None:
        screen.nodelay(True)
        # Decode bytes ourselves so curses does not delay or split key reports.
        screen.keypad(False)
        try:
            with self.keyboard:
                self._loop(screen)
        finally:
            self._clear_controls()

    def _loop(self, screen) -> None:
        try:
            curses.curs_set(0)
        except curses.error:
            pass
        self.presenter.initialise_colours()
        self._initialise_banner_colours()
        previous_seconds = time.perf_counter()
        while True:
            frame_start_seconds = time.perf_counter()
            dimensions = screen.getmaxyx()
            try:
                available = self._layout(screen)
                if not self._input(screen, available):
                    return
                elapsed_seconds = frame_start_seconds - previous_seconds
                previous_seconds = frame_start_seconds
                self.advance(elapsed_seconds, view_available=available and self.keyboard.focused)
                if not available:
                    self._line(screen, 0, "Resize to at least 52 columns x 20 rows. Q: quit")
                    screen.refresh()
                else:
                    self.renderer.render(self.game, self.map_enabled, self.presenter.colour_enabled)
                    self._hud(screen)
                    screen.noutrefresh()
                    if not self.presenter.present(self.view):
                        curses.doupdate()
                    self._overlay()
            except curses.error:
                if screen.getmaxyx() == dimensions:
                    raise
                self.dimensions = None
            remaining_seconds = 1 / self.frame_rate - (time.perf_counter() - frame_start_seconds)
            if remaining_seconds > 0:
                time.sleep(remaining_seconds)

    def run(self) -> None:
        """
        Run the game and restore terminal and audio state on exit.
        """
        try:
            curses.wrapper(self._run)
        except KeyboardInterrupt:
            pass
        finally:
            self.sound.close()
