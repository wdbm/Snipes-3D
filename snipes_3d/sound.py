"""
Tone sequences with optional, non-blocking mono audio output
"""

from collections.abc import Iterable
from dataclasses import dataclass
import math
import time

import numpy as np
import pygame

from .game_settings import validate_sound_style


SAMPLE_RATE        = 48000
TIMER_FREQUENCY_HZ = 13125000 / 11
SOUND_TICK_SECONDS = 65535 / TIMER_FREQUENCY_HZ

# UpdateExplosions advances the counter before UpdateSound runs. Frame zero is
# therefore not audible on creation. Player destruction repeats with reversed
# pitches.
ORIGINAL_DIVISORS = {
    "shot":       (1900,),
    "ricochet":   (1400,),
    "enemy_shot": (1600,),
    "ghost":      (1800, 1600, 1200),
    "explode":    (6600, 1800, 4400, 8400, 1100),
    "generator":  (8000, 6500, 4000, 2500, 1000),
    "lose":       (8000, 6500, 4000, 2500, 1000, 1000, 2500, 4000, 6500, 8000, 2000),
}
EFFECTS = {name: (len(divisors) * SOUND_TICK_SECONDS,
                  tuple(TIMER_FREQUENCY_HZ / divisor for divisor in divisors))
           for name, divisors in ORIGINAL_DIVISORS.items()}
EXTRA_EFFECTS = {
    "hit":  (0.10, (1300, 700)),
    "hurt": (0.16, (160, 90)),
    "win":  (0.50, (392, 494, 587, 784)),
}
# Original priority order, with optional feedback below destruction effects.
EFFECT_PRIORITIES = {"shot": 0, "ricochet": 0, "enemy_shot": 1, "ghost": 2,
                     "explode": 3, "generator": 4, "lose": 4,
                     "hit": 2, "hurt": 2, "win": 4}


def _waveform(frequencies: np.ndarray, phase: float = 0.0) -> np.ndarray:
    """
    Render centred square waves, softening only clip boundaries to limit clicks.
    """
    count = len(frequencies)
    cycles = phase + np.cumsum(frequencies) / SAMPLE_RATE
    envelope = np.minimum(1, np.arange(count) / (SAMPLE_RATE * 0.004))
    envelope *= np.minimum(1, np.arange(count)[::-1] / (SAMPLE_RATE * 0.015))
    return (np.where(frequencies > 0, np.where(cycles % 1 < 0.5, 1, -1), 0)
            * envelope * 3500).astype(np.int16)


def synthesise(duration_seconds: float, frequencies: tuple[float, ...]) -> np.ndarray:
    """
    Return signed 16 bit square waves with equal-duration pitch stages.
    """
    if not math.isfinite(duration_seconds) or duration_seconds <= 0:
        raise ValueError("Sound duration must be finite and positive.")
    count = round(duration_seconds * SAMPLE_RATE)
    if count < 2 or not frequencies or any(not math.isfinite(value) or value <= 0 for value in frequencies):
        raise ValueError("Sound effects require finite positive frequencies and at least two samples.")
    indices = np.minimum(len(frequencies) - 1,
                         (np.arange(count) / SAMPLE_RATE / duration_seconds * len(frequencies)).astype(int))
    return _waveform(np.asarray(frequencies, dtype=float)[indices])


@dataclass(frozen=True)
class ScheduledEffect:
    name: str
    started_seconds: float


def scheduled_frequencies(effects: list[ScheduledEffect], settings: dict,
                          now_seconds: float) -> np.ndarray:
    """
    Select one pitch per sample, letting higher-priority effects mask lower ones.

    Masked effects continue ageing and can become audible again if still active.
    Equal-priority events favour the most recently scheduled effect.
    """
    remaining = max((effect.started_seconds + settings[effect.name][0] - now_seconds
                     for effect in effects), default=0)
    count = max(0, round(remaining * SAMPLE_RATE))
    output = np.zeros(count)
    times = now_seconds + np.arange(count) / SAMPLE_RATE
    for effect in sorted(effects, key=lambda item: EFFECT_PRIORITIES[item.name]):
        duration, frequencies = settings[effect.name]
        elapsed = times - effect.started_seconds
        active = (elapsed >= 0) & (elapsed < duration)
        indices = np.minimum(len(frequencies) - 1, (elapsed[active] / duration * len(frequencies)).astype(int))
        output[active] = np.asarray(frequencies)[indices]
    return output


class SoundBank:
    """
    Play one prioritised voice, and remain silent when audio is unavailable.
    """

    def __init__(self, enabled: bool = True, style: str = "original", shooting_enabled: bool = False):
        validate_sound_style(style)
        self.enabled = enabled
        self.style = style
        self.shooting_enabled = shooting_enabled or style == "extended"
        self.available = False
        self.settings = {**EFFECTS, **(EXTRA_EFFECTS if style == "extended" else {})}
        self.channel = None
        self._scheduled: list[ScheduledEffect] = []
        self._started_seconds = 0.0
        self._frequencies = np.empty(0)
        self._phase = 0.0
        if enabled:
            self._open()

    def _open(self) -> None:
        try:
            pygame.mixer.init(frequency=SAMPLE_RATE, size=-16, channels=1, buffer=512)
            pygame.mixer.set_num_channels(1)
            self.channel = pygame.mixer.Channel(0)
            self.available = True
        except pygame.error:
            self.available = False

    def stop(self) -> None:
        """
        Stop playback and discard effects from the previous game or sound mode.
        """
        if self.available:
            self.channel.stop()
        self._scheduled.clear()
        self._frequencies = np.empty(0)
        self._phase = 0.0

    def toggle(self) -> None:
        """
        Switch sound output and attempt device initialisation when needed.
        """
        self.enabled = not self.enabled
        if self.enabled and not self.available:
            self._open()
        if not self.enabled:
            self.stop()

    def toggle_shooting(self) -> None:
        """
        Toggle player-shot audio independently.
        """
        self.shooting_enabled = not self.shooting_enabled

    def play(self, name: str) -> None:
        """
        Schedule a known event without blocking simulation.
        """
        self.play_events([name])

    def play_events(self, names: Iterable[str]) -> None:
        """
        Present a batch through one voice with original sound-effect priorities.
        """
        if not self.enabled or not self.available:
            return
        selected = [name for name in names if name in self.settings
                    and (self.shooting_enabled or name not in ("shot", "ricochet"))]
        if not selected:
            return
        now = time.monotonic()
        self._scheduled = [effect for effect in self._scheduled
                           if effect.started_seconds + self.settings[effect.name][0] > now]
        self._scheduled.extend(ScheduledEffect(name, now) for name in selected)
        # Preserve oscillator phase when a new event changes the remaining audio.
        played = min(len(self._frequencies), max(0, round((now - self._started_seconds) * SAMPLE_RATE)))
        self._phase = (self._phase + self._frequencies[:played].sum() / SAMPLE_RATE) % 1
        self._started_seconds = now
        self._frequencies = scheduled_frequencies(self._scheduled, self.settings, now)
        if len(self._frequencies) > 1:
            clip = pygame.mixer.Sound(buffer=_waveform(self._frequencies, self._phase).tobytes())
            self.channel.play(clip)

    def close(self) -> None:
        """
        Stop playback and release the audio device.
        """
        self.stop()
        if self.available:
            pygame.mixer.quit()
            self.available = False
