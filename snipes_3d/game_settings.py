"""
Define difficulty, sound settings and maze seeds.
"""

from dataclasses import dataclass
import re
import secrets


SOUND_STYLES = ("original", "extended")
MINIMUM_FRAME_RATE = 5
MAXIMUM_FRAME_RATE = 60


def validate_frame_rate(frame_rate: int) -> None:
    """
    Reject frame rates outside the supported display range.
    """
    if not MINIMUM_FRAME_RATE <= frame_rate <= MAXIMUM_FRAME_RATE:
        raise ValueError(f"Frame rate must be between {MINIMUM_FRAME_RATE} and "
                         f"{MAXIMUM_FRAME_RATE} frames per second.")


def validate_sound_style(style: str) -> None:
    """
    Reject unsupported sound styles with a shared explanation.
    """
    if style not in SOUND_STYLES:
        raise ValueError(f"Sound style must be {' or '.join(SOUND_STYLES)}.")


@dataclass(frozen=True)
class Difficulty:
    name: str
    generator_count: int
    initial_enemy_count: int
    enemy_limit: int
    enemy_speed: float
    projectile_speed: float
    projectile_damage: int
    contact_damage: int
    firing_interval_multiplier: float
    spawning_interval_multiplier: float
    ghosts_enabled: bool = True


DIFFICULTIES = {
    "easy": Difficulty(
        name="easy", generator_count=2, initial_enemy_count=2, enemy_limit=8,
        enemy_speed=0.4, projectile_speed=2.0, projectile_damage=8, contact_damage=6,
        firing_interval_multiplier=1.5, spawning_interval_multiplier=1.5,
    ),
    "normal": Difficulty(
        name="normal", generator_count=3, initial_enemy_count=4, enemy_limit=16,
        enemy_speed=0.6, projectile_speed=2.8, projectile_damage=12, contact_damage=10,
        firing_interval_multiplier=1.0, spawning_interval_multiplier=1.0,
    ),
    "hard": Difficulty(
        name="hard", generator_count=4, initial_enemy_count=6, enemy_limit=24,
        enemy_speed=0.8, projectile_speed=3.5, projectile_damage=16, contact_damage=14,
        firing_interval_multiplier=0.7, spawning_interval_multiplier=0.7,
    ),
}


# population limits
SKILL_GENERATOR_COUNTS = (3, 3, 4, 4, 5, 5, 6, 8, 10)
SKILL_ENEMY_LIMITS = (10, 20, 30, 40, 60, 80, 100, 120, 150)


def skill_difficulty(code: str) -> Difficulty:
    """
    Adapt an A1–Z9 skill code to combat pressure and population tables.
    """
    code = code.upper()
    if re.fullmatch(r"[A-Z][1-9]", code) is None:
        raise ValueError("Use a letter A-Z, then a digit 1-9.")
    strength = (ord(code[0]) - ord("A")) / 25
    index = int(code[1]) - 1
    easy, hard = DIFFICULTIES["easy"], DIFFICULTIES["hard"]

    def interpolate(attribute: str) -> float:
        low, high = getattr(easy, attribute), getattr(hard, attribute)
        return low + (high - low) * strength

    return Difficulty(
        name=code, generator_count=SKILL_GENERATOR_COUNTS[index],
        enemy_limit=SKILL_ENEMY_LIMITS[index],
        initial_enemy_count=round(interpolate("initial_enemy_count")),
        enemy_speed=interpolate("enemy_speed"), projectile_speed=interpolate("projectile_speed"),
        projectile_damage=round(interpolate("projectile_damage")), contact_damage=round(interpolate("contact_damage")),
        firing_interval_multiplier=interpolate("firing_interval_multiplier"),
        spawning_interval_multiplier=interpolate("spawning_interval_multiplier"),
    )


def get_difficulty(name: str) -> Difficulty:
    """
    Return a preset or report the skill settings.
    """
    if name in DIFFICULTIES:
        return DIFFICULTIES[name]
    if re.fullmatch(r"[A-Za-z][1-9]", name):
        return skill_difficulty(name)
    raise ValueError(f"Unknown difficulty {name!r}. Choose easy, normal, hard or an A1-Z9 skill code.")


def new_seed(previous_seed: int | None = None) -> int:
    """
    Return a pseudorandom 64 bit seed distinct from the previous game seed.
    """
    while True:
        seed = secrets.randbits(64)
        if seed != previous_seed:
            return seed
