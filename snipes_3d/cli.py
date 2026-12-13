#!/usr/bin/env python3


"""
################################################################################
#                                                                              #
# Snipes-3D                                                                    #
#                                                                              #
################################################################################
#                                                                              #
# LICENCE INFORMATION                                                          #
#                                                                              #
# This program is a maze shooting game with graphical and yutu terminal        #
# displays.                                                                    #
#                                                                              #
# copyright (C) 2026 Will Breaden Madden, wbm@protonmail.ch                    #
#                                                                              #
# This software is released under the terms of the GNU General Public License  #
# version 3 (GPLv3).                                                           #
#                                                                              #
# This program is free software: you can redistribute it and/or modify it      #
# under the terms of the GNU General Public License as published by the Free   #
# Software Foundation, either version 3 of the License, or (at your option)    #
# any later version.                                                           #
#                                                                              #
# This program is distributed in the hope that it will be useful, but WITHOUT  #
# ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or        #
# FITNESS FOR A PARTICULAR PURPOSE. See the GNU General Public License for     #
# more details.                                                                #
#                                                                              #
# For a copy of the GNU General Public License, see                            #
# <http://www.gnu.org/licenses>.                                               #
#                                                                              #
################################################################################

Usage:
    snipes-3d [--backend=<backend>] [--demo] [--window-size=<size>] [--resolution=<size>] [--seed=<seed>] [--difficulty=<level>] [--no-ghosts] [--fps=<fps>] [--mute] [--sound-style=<style>] [--shooting-sound] [--monochrome] [--no-depth-test]
    snipes-3d --headless [--demo] [--seed=<seed>] [--difficulty=<level>] [--no-ghosts] [--frames=<count>] [--monochrome] [--no-depth-test]
    snipes-3d (-h | --help)
    snipes-3d --version

Options:
    --demo                Play automatically, starting another maze after each result.
    --backend=<backend>    Display: tty, pygame or vispy [default: vispy].
    --window-size=<size>   Graphical window WIDTHxHEIGHT, 480x360–3840x2160 (default: 960x720).
    --resolution=<size>    Graphical scene WIDTHxHEIGHT, 64x48–1920x1080 (default: 320x188).
                           Width must be divisible by 2, height by 4.
    --seed=<seed>          Initial maze seed (default: random on each launch).
    --difficulty=<level>   Choose easy, normal, hard or A1-Z9 [default: normal].
    --no-ghosts            Disable ghosts (enabled by default).
    --fps=<fps>            Display frame rate, from 5 to 60 [default: 30].
    --mute                 Start without sound.
    --sound-style=<style>  Original or extended [default: original].
    --shooting-sound       Enable player-shot sounds (also toggled with X).
    --monochrome           Start without colour (greyscale in graphical windows).
    --no-depth-test        TTY only: average dot colours instead of favouring nearer surfaces.
    --headless             Run a demonstration without terminal or audio.
    --frames=<count>       Demonstration frames, from 1 to 10000 [default: 120].
    -h --help              Show usage and options.
    --version              Show the version.
"""

import hashlib
import json
import math
import os
import sys
import time

from docopt import docopt

from . import __version__

from .display_settings import (DEFAULT_RESOLUTION, DEFAULT_WINDOW_SIZE, parse_dimensions,
                              validate_resolution, validate_window_size)
from .game_settings import get_difficulty, new_seed, validate_frame_rate, validate_sound_style


os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")


def run_headless(seed: int, frame_count: int, colour_enabled: bool, difficulty: str = "normal",
                 depth_test_enabled: bool = True, ghosts_enabled: bool | None = None,
                 demo_enabled: bool = False) -> dict:
    """
    Exercise movement, simulation and yutu rasterisation without display devices.
    """
    from .rendering import Raycaster
    from .world import Game, cast_ray

    game, renderer = Game(seed, difficulty=difficulty, ghosts_enabled=ghosts_enabled), Raycaster(depth_test_enabled=depth_test_enabled)
    demo = None
    if demo_enabled:
        from .controller import MOVE_SPEED, TURN_SPEED
        from .demo import DemoController

        demo = DemoController(MOVE_SPEED, TURN_SPEED)
    started = time.perf_counter()
    for frame in range(frame_count):
        if demo is not None:
            for _ in range(2):
                game.update(1 / 60)
                if demo.advance(game, 1 / 60):
                    game = Game(game.seed + 1, difficulty=difficulty, ghosts_enabled=ghosts_enabled)
        else:
            obstacle = cast_ray(game.walls, game.x, game.y, math.cos(game.angle), math.sin(game.angle))
            if obstacle.distance < 0.75:
                game.turn(0.15)
            else:
                game.move(0.035)
            if frame % 10 == 0:
                game.fire()
            game.update(1 / 60)
            game.update(1 / 60)
        game.events.clear()
        renderer.render(game, colour_enabled=colour_enabled)
        renderer.canvas.mark_presented()
    elapsed_seconds = time.perf_counter() - started
    digest = hashlib.sha256(renderer.canvas.cells.tobytes() + renderer.canvas.cell_colours.tobytes()).hexdigest()[:16]
    return {"seed": seed, "difficulty": game.difficulty.name, "frames": frame_count, "health": game.health, "state": game.state,
            "score": game.score, "ghosts_enabled": game.ghosts_enabled, "ghost_count": len(game.ghosts), "frame_digest": digest, "depth_test_enabled": depth_test_enabled,
            "milliseconds_per_frame": round(elapsed_seconds * 1000 / frame_count, 2)}


def main() -> int:
    """
    Validate options and launch interactive play or a headless demonstration.
    """
    options = docopt(__doc__, version=__version__)
    try:
        backend = options["--backend"]
        if backend not in ("tty", "pygame", "vispy"):
            raise ValueError("Backend must be tty, pygame or vispy.")
        if not options["--headless"] and backend != "tty" and options["--no-depth-test"]:
            raise ValueError("--no-depth-test applies only to the tty backend.")
        if backend == "tty" and (options["--window-size"] is not None or options["--resolution"] is not None):
            raise ValueError("--window-size and --resolution apply only to pygame and vispy backends.")
        window_size = (DEFAULT_WINDOW_SIZE if options["--window-size"] is None else
                       parse_dimensions(options["--window-size"], "--window-size"))
        resolution = (DEFAULT_RESOLUTION if options["--resolution"] is None else
                      parse_dimensions(options["--resolution"], "--resolution"))
        validate_window_size(window_size)
        validate_resolution(resolution)
        difficulty = get_difficulty(options["--difficulty"]).name
        validate_sound_style(options["--sound-style"])
        seed = new_seed() if options["--seed"] is None else int(options["--seed"])
        frame_rate = int(options["--fps"])
        frame_count = int(options["--frames"])
        validate_frame_rate(frame_rate)
        if not 1 <= frame_count <= 10000:
            raise ValueError("Demonstration frames must be between 1 and 10000.")
    except ValueError as error:
        print(f"Invalid option: {error}", file=sys.stderr)
        return 2
    ghosts_enabled = False if options["--no-ghosts"] else None
    if options["--headless"]:
        print(json.dumps(run_headless(seed, frame_count, not options["--monochrome"], difficulty,
                                      not options["--no-depth-test"], ghosts_enabled,
                                      demo_enabled=options["--demo"]), sort_keys=True))
        return 0
    if backend == "tty" and (not sys.stdin.isatty() or not sys.stdout.isatty()):
        print("Interactive play requires a terminal. Use --headless for a device-free quick test.", file=sys.stderr)
        return 2
    if backend == "tty":
        from .terminal_game import TerminalGame
        game_type, backend_options = TerminalGame, {}
    else:
        from .graphical_game import GraphicalGame
        game_type, backend_options = GraphicalGame, {"backend": backend, "window_size": window_size,
                                                    "resolution": resolution}

    game = game_type(seed, frame_rate, not options["--monochrome"], not options["--mute"], difficulty=difficulty,
                        depth_test_enabled=not options["--no-depth-test"], sound_style=options["--sound-style"],
                        shooting_sound_enabled=options["--shooting-sound"], ghosts_enabled=ghosts_enabled,
                        demo_enabled=options["--demo"], **backend_options)
    try:
        game.run()
    except (RuntimeError, ImportError) as error:
        print(f"Could not run the {backend} backend: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
