"""Local alert sound playback, cooldown management, and funny warning messages."""

from __future__ import annotations

import math
import random
import struct
import threading
import time
import wave
from pathlib import Path

ASSETS_DIR = Path(__file__).resolve().parent / "assets"
ALERT_WAV = ASSETS_DIR / "alert.wav"

FUNNY_MESSAGES: list[str] = [
    "Put the phone down! Your future self is judging you.",
    "Caught in 4K! Those reels can wait until you pass.",
    "Plot twist: the textbook won't read itself!",
    "Doomscroll detected! Step away from the glowing rectangle.",
    "Your GPA just dropped 0.1 points for looking at that.",
    "Is that really an emergency, or is it just memes?",
    "Alert! Brain cells escaping toward short-form video.",
    "Nice try! I saw that hand reach for the phone.",
    "Back to studying! TikTok will still be there later.",
    "Focus mode called—it wants its human back.",
    "That notification can survive without you for 25 minutes.",
    "Reminder: scrolling doesn't count as thumb cardio.",
]


def ensure_alert_sound(wav_path: Path = ALERT_WAV) -> Path:
    """Generate a short local two-tone warning chime WAV if missing."""
    if wav_path.exists():
        return wav_path

    wav_path.parent.mkdir(parents=True, exist_ok=True)
    sample_rate = 44100
    tones = [
        (784.0, 0.16, 0.45),  # G5
        (0.0, 0.06, 0.0),     # brief pause
        (1046.5, 0.22, 0.50), # C6
        (0.0, 0.06, 0.0),     # brief pause
        (784.0, 0.16, 0.40),  # G5
    ]

    frames = bytearray()
    for freq, duration, volume in tones:
        n_samples = int(sample_rate * duration)
        for i in range(n_samples):
            if freq <= 0:
                sample = 0.0
            else:
                # Smooth fade in/out to avoid audio clicks
                env = min(1.0, i / 400.0, (n_samples - i) / 400.0)
                sample = volume * env * math.sin(2.0 * math.pi * freq * (i / sample_rate))
            int_sample = max(-32767, min(32767, int(sample * 32767)))
            frames.extend(struct.pack("<h", int_sample))

    with wave.open(str(wav_path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(bytes(frames))

    return wav_path


class AlertManager:
    """Handles cooldown, mute state, funny messages, and continuous alarm audio."""

    def __init__(self, cooldown_sec: float = 10.0, muted: bool = False) -> None:
        self.cooldown_sec = float(cooldown_sec)
        self.muted = bool(muted)
        self.last_alert_time: float = 0.0
        self.last_message: str = ""
        self._recent_messages: list[str] = []
        self._is_alarm_active: bool = False
        self._alarm_channel = None
        self._wav_path = ensure_alert_sound()
        self._audio_backend = self._init_audio()

    def _init_audio(self) -> str:
        """Initialize pygame-ce mixer if available, otherwise fall back to winsound."""
        try:
            import pygame

            if not pygame.mixer.get_init():
                pygame.mixer.init(frequency=44100, size=-16, channels=1, buffer=512)
            self._sound = pygame.mixer.Sound(str(self._wav_path))
            return "pygame"
        except Exception:
            self._sound = None

        try:
            import winsound  # noqa: F401

            return "winsound"
        except Exception:
            return "none"

    def set_cooldown(self, cooldown_sec: float) -> None:
        self.cooldown_sec = max(1.0, float(cooldown_sec))

    def set_muted(self, muted: bool) -> None:
        self.muted = bool(muted)
        if self.muted:
            self.stop_alarm()

    @property
    def is_alarm_active(self) -> bool:
        return self._is_alarm_active

    def can_alert(self, now: float | None = None) -> bool:
        now = time.monotonic() if now is None else now
        return (now - self.last_alert_time) >= self.cooldown_sec

    def _pick_message(self) -> str:
        choices = [m for m in FUNNY_MESSAGES if m not in self._recent_messages[-4:]]
        msg = random.choice(choices or FUNNY_MESSAGES)
        self._recent_messages.append(msg)
        if len(self._recent_messages) > 6:
            self._recent_messages.pop(0)
        return msg

    def start_alarm(self) -> None:
        """Start playing the warning sound continuously until stop_alarm() is called."""
        if self.muted or self._is_alarm_active:
            return

        if self._audio_backend == "pygame" and self._sound is not None:
            try:
                self._alarm_channel = self._sound.play(loops=-1)
                self._is_alarm_active = True
                return
            except Exception:
                pass

        if self._audio_backend == "winsound":
            try:
                import winsound

                winsound.PlaySound(
                    str(self._wav_path),
                    winsound.SND_FILENAME | winsound.SND_ASYNC | winsound.SND_LOOP,
                )
                self._is_alarm_active = True
            except Exception:
                pass

    def stop_alarm(self) -> None:
        """Immediately stop the continuous warning alarm."""
        if self._audio_backend == "pygame":
            try:
                if self._alarm_channel is not None:
                    self._alarm_channel.stop()
                elif self._sound is not None:
                    self._sound.stop()
            except Exception:
                pass
            self._alarm_channel = None
        elif self._audio_backend == "winsound":
            try:
                import winsound

                winsound.PlaySound(None, winsound.SND_PURGE)
            except Exception:
                pass

        self._is_alarm_active = False

    def play_sound(self) -> None:
        """Play a single one-shot preview chime without looping."""
        if self.muted:
            return

        if self._audio_backend == "pygame" and self._sound is not None:
            try:
                self._sound.play()
                return
            except Exception:
                pass

        if self._audio_backend == "winsound":
            def _win_play() -> None:
                try:
                    import winsound

                    winsound.PlaySound(
                        str(self._wav_path),
                        winsound.SND_FILENAME | winsound.SND_ASYNC,
                    )
                except Exception:
                    try:
                        import winsound

                        winsound.Beep(880, 220)
                    except Exception:
                        pass

            threading.Thread(target=_win_play, daemon=True).start()

    def trigger(self) -> str | None:
        """Trigger a continuous alarm if not already ringing and cooldown elapsed."""
        if self._is_alarm_active:
            return None
        now = time.monotonic()
        if not self.can_alert(now):
            return None
        self.last_alert_time = now
        self.last_message = self._pick_message()
        self.start_alarm()
        return self.last_message

    def get_active_message(self, display_sec: float = 4.5) -> str:
        """Return the active warning message while alarm is ringing or recently fired."""
        if not self.last_message:
            return ""
        if self._is_alarm_active:
            return self.last_message
        if (time.monotonic() - self.last_alert_time) <= display_sec:
            return self.last_message
        return ""

    @property
    def audio_backend(self) -> str:
        return self._audio_backend
