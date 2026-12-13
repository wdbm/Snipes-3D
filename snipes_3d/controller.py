"""
Share game commands, continuous movement and menus across display backends.
"""

import math

from yutu.timing import FixedStepClock

from .demo import DemoController
from .game_settings import new_seed, skill_difficulty, validate_frame_rate
from .hud import (DEFAULT_STATUS_TEXT, DEFEAT_MESSAGE, GAME_TITLE, MAP_STATUS_TEXT,
                 REPLAY_QUESTION, VICTORY_MESSAGE)
from .rendering import Raycaster
from .sound import SoundBank
from .world import Game


MOVE_STEP = 0.20
TURN_STEP = math.radians(7)
MOVE_SPEED = 3.0
TURN_SPEED = math.radians(120)
HELP_LINES = f"""
               {GAME_TITLE.upper()}

W/S or up/down:    Move
A/D:               Strafe
Left/right or J/L: Turn
Space:             Fire

M: Map             P: Pause
C: Colour          V: Sound
R: Retry           N: New maze
H: Help            K: New skill level

Enter:             Play/resume
Q/Escape:          Quit
F11:               Fullscreen/windowed
"""
FOOTER_ITEMS = (
    "W/S move",
    "A/D strafe",
    "J/L turn",
    "Space fire",
    "M map",
    "H help",
    "F11 fullscreen",
    "Q quit",
)


class GameController:
    """
    Own shared simulation, commands and presentation state.
    """

    uses_braille = False

    def __init__(self, seed: int, frame_rate: int = 30, colour_enabled: bool = True,
                 sound_enabled: bool = True, difficulty: str = "normal", depth_test_enabled: bool = True,
                 sound_style: str = "original", shooting_sound_enabled: bool = False,
                 ghosts_enabled: bool | None = None, demo_enabled: bool = False):
        validate_frame_rate(frame_rate)
        self.ghosts_override = ghosts_enabled
        self.game = Game(seed, difficulty=difficulty, ghosts_enabled=ghosts_enabled)
        self.frame_rate = frame_rate
        self.clock = FixedStepClock()
        self.renderer = Raycaster(depth_test_enabled=depth_test_enabled)
        self.colour_enabled = colour_enabled
        self.sound = SoundBank(sound_enabled, style=sound_style, shooting_enabled=shooting_sound_enabled)
        self.map_enabled = False
        self.demo = DemoController(MOVE_SPEED, TURN_SPEED) if demo_enabled else None
        self.overlay = None if demo_enabled else "intro"
        self.skill_input = ""
        self.skill_error = ""
        self._dialogue_return_overlay: str | None = None
        self.held: set[str] = set()
        self._pressed_controls: set[str] = set()

    def _clear_controls(self) -> None:
        self.held.clear()
        self._pressed_controls.clear()

    def _held_input(self, seconds: float) -> None:
        """
        Apply native held controls for one simulation step.
        """
        self.apply_movement(self.held, seconds)

    def advance(self, elapsed_seconds: float, view_available: bool = True) -> None:
        """
        Advance fixed simulation steps and dispatch sound once per display frame.

        Paused or unavailable views discard elapsed time and held controls.
        """
        if view_available and self.overlay is None:
            for _ in range(self.clock.advance(elapsed_seconds)):
                self.game.update(self.clock.step_seconds)
                if self.demo is not None:
                    if self.demo.advance(self.game, self.clock.step_seconds):
                        self._restart(self.game.seed + 1)
                else:
                    self._held_input(self.clock.step_seconds)
        else:
            self.clock.accumulated_seconds = 0
            self._clear_controls()
        self.sound.play_events(self.game.events)
        self.game.events.clear()

    def _restart(self, seed: int, difficulty: str | None = None) -> None:
        self._clear_controls()
        self.sound.stop()
        self.game = Game(seed, difficulty=self.game.difficulty.name if difficulty is None else difficulty,
                         ghosts_enabled=self.ghosts_override)
        self.overlay = None
        self.skill_input = ""
        self.skill_error = ""
        self._dialogue_return_overlay = None
        self.renderer.canvas.invalidate()

    def _open_dialogue(self, overlay: str, return_overlay: str | None) -> None:
        """
        Open a modal dialogue and retain the screen restored on cancellation.
        """
        self._clear_controls()
        self.sound.stop()
        self._dialogue_return_overlay = return_overlay
        self.overlay = overlay
        self.renderer.canvas.invalidate()

    def _cancel_dialogue(self) -> None:
        """
        Restore the previous screen without replacing the current game.
        """
        self.overlay = self._dialogue_return_overlay
        self._dialogue_return_overlay = None
        self.skill_error = ""

    def _open_skill_prompt(self, return_overlay: str | None = None) -> None:
        """
        Prefill the current skill and retain the screen restored on cancellation.
        """
        self._open_dialogue("skill", return_overlay)
        code = self.game.difficulty.name
        # Named presets have no equivalent two-character skill code.
        self.skill_input = code if len(code) == 2 and code != "A1" else ""
        self.skill_error = ""

    def _confirmation_command(self, key: str) -> bool:
        """
        Confirm a new maze or skill selection, or restore the current game.
        """
        self._clear_controls()
        if key == "y":
            if self.overlay == "confirm_maze":
                self._restart(new_seed(self.game.seed))
            else:
                self._open_skill_prompt(self._dialogue_return_overlay)
        elif key in ("n", "escape"):
            self._cancel_dialogue()
        self.renderer.canvas.invalidate()
        return True

    def _skill_command(self, key: str) -> bool:
        """
        Edit a skill code without interpreting letters as gameplay shortcuts.
        """
        self._clear_controls()
        if key == "escape":
            self._cancel_dialogue()
        elif key in ("backspace", "delete"):
            self.skill_input = self.skill_input[:-1]
            self.skill_error = ""
        elif key == "enter":
            try:
                difficulty = skill_difficulty(self.skill_input)
            except ValueError as error:
                self.skill_error = str(error)
            else:
                self._restart(new_seed(self.game.seed), difficulty=difficulty.name)
        elif len(key) == 1 and key in "abcdefghijklmnopqrstuvwxyz0123456789":
            if len(self.skill_input) < 2:
                self.skill_input += key.upper()
                self.skill_error = ""
        self.renderer.canvas.invalidate()
        return True

    def _toggle_colour(self) -> None:
        self.colour_enabled = not self.colour_enabled

    def focus_lost(self) -> None:
        """
        Pause on focus loss, requiring fresh movement keys after resuming.
        """
        self._clear_controls()
        if self.overlay is None:
            self.overlay = "pause"
            self.renderer.canvas.invalidate()

    def command(self, key: str, continuous: bool = True, view_available: bool = True) -> bool:
        """
        Handle one key press and return whether play should continue.
        """
        key = key.lower()
        if self.overlay == "skill":
            return self._skill_command(key)
        if self.overlay in ("confirm_skill", "confirm_maze"):
            return self._confirmation_command(key)
        if self.overlay is None and (self.game.state == "lost" or
                                     self.game.state == "won" and not self.game.explosions):
            if key == "n":
                return False
            if key == "y":
                self._open_skill_prompt()
                return True
        if key in ("escape", "q"):
            return False
        if self.overlay == "intro" and key in ("1", "2", "3"):
            self._restart(self.game.seed, difficulty=("easy", "normal", "hard")[int(key) - 1])
            self.overlay = "intro"
        elif key == "k":
            if self.game.state == "playing":
                self._open_dialogue("confirm_skill", self.overlay)
            else:
                self._open_skill_prompt(self.overlay)
        elif key == "c":
            self._toggle_colour()
        elif key == "b" and self.uses_braille:
            self.renderer.depth_test_enabled = not self.renderer.depth_test_enabled
            self.renderer.canvas.invalidate()
        elif key == "v":
            self.sound.toggle()
        elif key == "x":
            self.sound.toggle_shooting()
            self.game.message = "Player-shot sound " + ("on" if self.sound.shooting_enabled else "off")
            self.game.message_seconds = 2.0
        elif key == "m":
            self.map_enabled = not self.map_enabled
        elif key in ("enter", "h", "p"):
            self._clear_controls()
            if key == "enter":
                self.overlay = None
            elif key == "h":
                self.overlay = None if self.overlay == "help" else "help"
            else:
                self.overlay = None if self.overlay else "pause"
            self.renderer.canvas.invalidate()
        elif key == "r":
            self._restart(new_seed(self.game.seed))
        elif key == "n":
            self._open_dialogue("confirm_maze", self.overlay)
        elif self.overlay is None and view_available and self.demo is None:
            if continuous:
                self._pressed_controls.add(key)
                if key == "space":
                    self.game.fire()
            elif key in ("w", "up"):
                self.game.move(MOVE_STEP)
            elif key in ("s", "down"):
                self.game.move(-MOVE_STEP)
            elif key in ("a", "d"):
                self.game.move(0, MOVE_STEP if key == "d" else -MOVE_STEP)
            elif key in ("j", "left", "l", "right"):
                self.game.turn(TURN_STEP if key in ("l", "right") else -TURN_STEP)
            elif key == "space":
                self.game.fire()
        if self.overlay is not None or not view_available or self.game.state != "playing":
            self._clear_controls()
        return True

    def apply_movement(self, keys: set[str], seconds: float) -> None:
        """
        Apply held controls at simulation speed with normalised diagonal motion.
        """
        if self.overlay is not None or self.game.state != "playing":
            self._clear_controls()
            return
        keys = keys | self._pressed_controls
        self._pressed_controls.clear()
        forward = int(bool(keys & {"w", "up"})) - int(bool(keys & {"s", "down"}))
        sideways = int("d" in keys) - int("a" in keys)
        turn = int(bool(keys & {"l", "right"})) - int(bool(keys & {"j", "left"}))
        distance = math.hypot(forward, sideways)
        self.game.turn(turn * TURN_SPEED * seconds)
        if distance:
            self.game.move(forward / distance * MOVE_SPEED * seconds,
                           sideways / distance * MOVE_SPEED * seconds)
        if "space" in keys:
            self.game.fire()

    def footer_text(self) -> str:
        """
        Return shared shortcuts with spacing and fullscreen hints suited to the display.
        """
        items = FOOTER_ITEMS
        if self.uses_braille:
            items = tuple(item for item in items if not item.startswith("F11 "))
        separator = "  " if self.uses_braille else " "
        return separator.join(items)

    def status_text(self) -> str:
        """
        Return the map legend, current game message or objective.
        """
        if self.map_enabled:
            return MAP_STATUS_TEXT
        if self.game.message_seconds > 0 or self.game.state != "playing":
            return self.game.message
        return DEFAULT_STATUS_TEXT

    def overlay_lines(self, compact_help: bool = False) -> tuple[str, ...]:
        """
        Return opening instructions, pause text or the completed game result.

        Omit blank help rows when space is limited, retaining the shared wording.
        """
        if self.overlay == "confirm_skill":
            return ("Quit the current game and choose a new skill?",
                    "Y: choose skill   N/Escape: cancel")
        if self.overlay == "confirm_maze":
            return ("Quit the current game and start a new maze?",
                    "Y: new maze   N/Escape: cancel")
        if self.overlay == "skill":
            return (f"Enter new skill level (A-Z)(1-9): {self.skill_input}_",
                    self.skill_error or "Enter: play   Escape: cancel")
        if self.overlay in ("intro", "help"):
            lines = tuple(HELP_LINES.strip("\n").splitlines())
            if self.uses_braille:
                lines = tuple(line for line in lines if not line.startswith("F11:"))
                lines += ("B: depth colours / averaged colours",)
            if compact_help:
                lines = tuple(line for line in lines if line.strip())
            return lines
        if self.overlay == "pause":
            return "PAUSED", "P or Enter: resume   H: help   Q: quit"
        if self.game.state == "won" and not self.game.explosions:
            return VICTORY_MESSAGE, REPLAY_QUESTION
        if self.game.state == "lost":
            return DEFEAT_MESSAGE, REPLAY_QUESTION
        return ()
