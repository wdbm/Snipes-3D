"""
Define shared text and colours and format the status banner.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .world import Game


PALETTE_BLACK          = (0, 0, 0)
PALETTE_BLUE           = (0, 0, 170)
PALETTE_GREEN          = (0, 170, 0)
PALETTE_MAGENTA        = (170, 0, 170)
PALETTE_RED            = (170, 0, 0)
PALETTE_BROWN          = (170, 85, 0)
PALETTE_DARK_GREY      = (85, 85, 85)
PALETTE_BRIGHT_BLUE    = (85, 85, 255)
PALETTE_BRIGHT_GREEN   = (85, 255, 85)
PALETTE_BRIGHT_CYAN    = (85, 255, 255)
PALETTE_BRIGHT_RED     = (255, 85, 85)
PALETTE_BRIGHT_MAGENTA = (255, 85, 255)
PALETTE_YELLOW         = (255, 255, 85)
PALETTE_WHITE          = (255, 255, 255)

BANNER_BACKGROUND      = PALETTE_BLUE
BANNER_FOREGROUND      = PALETTE_WHITE
BANNER_HIGHLIGHT       = PALETTE_BRIGHT_CYAN
BANNER_HEALTH_WARNING  = PALETTE_BRIGHT_RED
TERMINAL_BANNER_ROWS   = 3
GAME_TITLE             = "Snipes 3D"
DEFAULT_STATUS_TEXT    = "Destroy every generator, snipe and ghost. Keep moving to dodge shots."
MAP_STATUS_TEXT        = "Map: white = player, green = snipe, magenta = ghost, gold = generator. M: close map"
REPLAY_QUESTION        = "Play another game? (Y or N)"
VICTORY_MESSAGE        = "Congratulations --- YOU ACTUALLY WON!!!"
DEFEAT_MESSAGE         = "The SNIPES have triumphed!!!"
RESULT_CONTROLS        = "Y: choose skill  N: quit  R: retry"
MAZE_CLEARED_MESSAGE   = f"Maze cleared! {RESULT_CONTROLS}"


def elapsed_time(game: Game) -> str:
    """
    Format elapsed simulation time as minutes and seconds.
    """
    seconds = int(game.time_seconds)
    return f"{seconds // 60:02d}:{seconds % 60:02d}"


def entity_statistics(game: Game) -> tuple[tuple[str, int, int], ...]:
    """
    Return entity labels, destroyed counts and remaining counts in banner order.
    """
    return (("Hives", game.generators_destroyed, len(game.generators)),
            ("Snipes", game.snipes_destroyed, len(game.enemies)),
            ("Ghosts", game.ghosts_destroyed, len(game.ghosts)))


def banner_text(game: Game) -> tuple[str, str, str, str]:
    """
    Return health, skill, time and score text for either display layout.
    """
    return (f"HP {game.health}", f"Skill {game.difficulty.name}",
            f"Time {elapsed_time(game)}", f"Score {game.score:06d}")


def terminal_banner(game: Game, columns: int) -> tuple[str, ...]:
    """
    Fit labelled statistics to the terminal width without dropping an entity column.
    """
    width = columns - 1
    label_width = 10
    summary_width = max(12, min(20, width // 4))
    entity_width = (width - label_width - summary_width - 4) // 3
    summary_width = width - label_width - 3 * entity_width - 4
    statistics = entity_statistics(game)
    health_text, skill_text, time_text, score_text = banner_text(game)
    rows = []
    for label, values, summary in (
        (GAME_TITLE.upper(), tuple(f"{icon:<2} {item[1]:>4}" for icon, item in zip(("□", "☺→", "☻"), statistics)),
         skill_text),
        ("", tuple(f"{icon:<2} {item[2]:>4}" for icon, item in zip(("□", "☺→", "☻"), statistics)),
         time_text),
        (health_text, ("", "", ""), score_text),
    ):
        rows.append("|".join((label.ljust(label_width),
                              *(value[:entity_width].center(entity_width) for value in values),
                              summary[:summary_width].ljust(summary_width))))
    return tuple(rows)
