import math
import sys
import os
import warnings
import contextlib
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

# Silence library prompts/logs before imports
os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")  # silence TF/TFLite INFO/WARN
os.environ.setdefault("GLOG_minloglevel", "3")

import cv2
import numpy as np
import pygame

try:
    import mediapipe as mp
except Exception as exc:  # pragma: no cover
    print("Failed to import mediapipe. Make sure it is installed.")
    raise

# Lower absl logging verbosity if available
try:  # pragma: no cover - best-effort silencing
    from absl import logging as absl_logging

    absl_logging.set_verbosity(absl_logging.ERROR)
except Exception:
    pass

# Suppress specific noisy warnings
warnings.filterwarnings(
    "ignore",
    message=r"SymbolDatabase\.GetPrototype\(\) is deprecated.*",
)


@contextlib.contextmanager
def _suppress_console_output():
    """Temporarily redirect stdout/stderr to devnull to hide C++/library logs."""
    with open(os.devnull, "w") as devnull:
        old_out, old_err = sys.stdout, sys.stderr
        try:
            sys.stdout = devnull
            sys.stderr = devnull
            yield
        finally:
            sys.stdout = old_out
            sys.stderr = old_err


# ----------------------------- Audio utilities -----------------------------

SAMPLE_RATE = 44100
MIX_CHANNELS = 2


def _to_int16_stereo(mono: np.ndarray) -> np.ndarray:
    """Convert a mono float32 array [-1, 1] to int16 stereo for pygame."""
    mono_clipped = np.clip(mono, -1.0, 1.0)
    int16 = (mono_clipped * 32767.0).astype(np.int16)
    stereo = np.stack([int16, int16], axis=1)
    return stereo


def _exponential_decay(num_samples: int, decay_seconds: float) -> np.ndarray:
    if decay_seconds <= 0:
        return np.ones(num_samples, dtype=np.float32)
    tau = decay_seconds * SAMPLE_RATE
    n = np.arange(num_samples, dtype=np.float32)
    return np.exp(-n / tau).astype(np.float32)


def _linear_env(num_samples: int, attack_ms: float, release_ms: float) -> np.ndarray:
    """Linear attack-sustain-release envelope of exact length num_samples.

    If attack + release exceeds num_samples, release is shortened so the
    resulting envelope length equals num_samples. This prevents shape
    mismatches when multiplying with audio buffers.
    """
    attack = int(max(1, SAMPLE_RATE * attack_ms / 1000.0))
    release = int(max(1, SAMPLE_RATE * release_ms / 1000.0))
    if attack + release > num_samples:
        release = max(1, num_samples - attack)
    sustain = max(0, num_samples - attack - release)

    env = np.empty(num_samples, dtype=np.float32)
    # Attack
    env[:attack] = np.linspace(0.0, 1.0, attack, endpoint=False, dtype=np.float32)
    # Sustain
    env[attack:attack + sustain] = 1.0
    # Release
    rel = np.linspace(1.0, 0.0, release, endpoint=True, dtype=np.float32)
    env[attack + sustain: attack + sustain + release] = rel
    return env


def _sine_wave(freq_hz: float, num_samples: int) -> np.ndarray:
    t = np.arange(num_samples, dtype=np.float32) / SAMPLE_RATE
    return np.sin(2.0 * np.pi * freq_hz * t)


def _square_wave(freq_hz: float, num_samples: int) -> np.ndarray:
    return np.sign(_sine_wave(freq_hz, num_samples)).astype(np.float32)


def _saw_wave(freq_hz: float, num_samples: int) -> np.ndarray:
    t = np.arange(num_samples, dtype=np.float32) / SAMPLE_RATE
    phase = (freq_hz * t) % 1.0
    return (2.0 * phase - 1.0).astype(np.float32)


def _triangle_wave(freq_hz: float, num_samples: int) -> np.ndarray:
    return 2.0 * np.abs(_saw_wave(freq_hz, num_samples)) - 1.0


def _freq_sweep(start_hz: float, end_hz: float, num_samples: int) -> np.ndarray:
    """Linear frequency sweep sine from start to end over num_samples."""
    freqs = np.linspace(start_hz, end_hz, num_samples, dtype=np.float32)
    phase = 2.0 * np.pi * np.cumsum(freqs) / SAMPLE_RATE
    return np.sin(phase)


def _white_noise(num_samples: int) -> np.ndarray:
    return np.random.uniform(-1.0, 1.0, size=num_samples).astype(np.float32)


def _bandpass_like(noise: np.ndarray, center_hz: float, width_hz: float) -> np.ndarray:
    """Simple spectral shaping without SciPy: average two allpass-ish tones."""
    n = noise.size
    tone1 = _sine_wave(center_hz - width_hz / 2.0, n)
    tone2 = _sine_wave(center_hz + width_hz / 2.0, n)
    shaped = 0.15 * noise + 0.25 * (noise * tone1) + 0.25 * (noise * tone2)
    return shaped.astype(np.float32)


def _loopable_wave(wave_fn, freq_hz: float, approx_seconds: float = 0.35) -> np.ndarray:
    """Create a seamlessly loopable tone by making an integer number of cycles."""
    samples_per_cycle = max(8, int(round(SAMPLE_RATE / max(1.0, freq_hz))))
    cycles = max(8, int(round(freq_hz * approx_seconds)))
    total_samples = samples_per_cycle * cycles
    wave = wave_fn(freq_hz, total_samples)
    # Small fade at edges to avoid clicks even if not perfectly aligned.
    edge = min(256, total_samples // 40)
    if edge > 0:
        fade = np.linspace(0.0, 1.0, edge, dtype=np.float32)
        wave[:edge] *= fade
        wave[-edge:] *= fade[::-1]
    return wave.astype(np.float32)


class AudioEngine:
    """Low-latency audio: left-hand drums (one-shots) and right-hand synth (loops)."""

    def __init__(self) -> None:
        pygame.mixer.pre_init(frequency=SAMPLE_RATE, size=-16, channels=MIX_CHANNELS, buffer=256)
        pygame.init()

        # Build drum one-shots
        self.drum_sounds: Dict[str, pygame.mixer.Sound] = self._build_drums()

        # Build synth loopables per finger
        self.synth_sounds: Dict[str, pygame.mixer.Sound] = self._build_synths()

        # Track active looping channels for right hand
        self.active_right_channels: Dict[str, pygame.mixer.Channel] = {}

    def _build_drums(self) -> Dict[str, pygame.mixer.Sound]:
        drums: Dict[str, pygame.mixer.Sound] = {}

        # Kick: short sine sweep with exponential decay
        dur_kick = 0.18
        n_kick = int(SAMPLE_RATE * dur_kick)
        kick = 0.9 * _freq_sweep(160.0, 50.0, n_kick) * _exponential_decay(n_kick, dur_kick * 0.55)
        kick += 0.08 * _white_noise(n_kick)  # subtle click
        drums["kick"] = pygame.sndarray.make_sound(_to_int16_stereo(kick))

        # Snare: noise burst + low tone
        dur_snare = 0.22
        n_snare = int(SAMPLE_RATE * dur_snare)
        noise = _white_noise(n_snare)
        snare = 0.75 * _bandpass_like(noise, center_hz=2500.0, width_hz=1800.0) * _linear_env(n_snare, 1.0, 110.0)
        snare += 0.15 * _sine_wave(180.0, n_snare) * _exponential_decay(n_snare, 0.12)
        drums["snare"] = pygame.sndarray.make_sound(_to_int16_stereo(snare))

        # Hi-hat: bright short noise
        dur_hat = 0.07
        n_hat = int(SAMPLE_RATE * dur_hat)
        hat = 0.6 * _bandpass_like(_white_noise(n_hat), center_hz=8000.0, width_hz=5000.0) * _linear_env(n_hat, 0.5, 50.0)
        drums["hihat"] = pygame.sndarray.make_sound(_to_int16_stereo(hat))

        # Clap: three quick noise bursts
        dur_clap = 0.35
        n_clap = int(SAMPLE_RATE * dur_clap)
        clap = np.zeros(n_clap, dtype=np.float32)
        for offset_ms in (0.0, 16.0, 32.0):
            start = int(SAMPLE_RATE * (offset_ms / 1000.0))
            length = int(SAMPLE_RATE * 0.06)
            burst = 0.7 * _bandpass_like(_white_noise(length), center_hz=3000.0, width_hz=2200.0) * _linear_env(length, 0.5, 60.0)
            end = min(n_clap, start + length)
            clap[start:end] += burst[: end - start]
        clap = np.clip(clap, -1.0, 1.0)
        drums["clap"] = pygame.sndarray.make_sound(_to_int16_stereo(clap))

        return drums

    def _build_synths(self) -> Dict[str, pygame.mixer.Sound]:
        synths: Dict[str, pygame.mixer.Sound] = {}

        def loop_sound(arr: np.ndarray) -> pygame.mixer.Sound:
            return pygame.sndarray.make_sound(_to_int16_stereo(arr))

        # Four distinct timbres and pitches for right-hand fingers
        synths["index"] = loop_sound(0.35 * _loopable_wave(_saw_wave, 261.63))  # C4 saw
        synths["middle"] = loop_sound(0.30 * _loopable_wave(_square_wave, 329.63))  # E4 square
        synths["ring"] = loop_sound(0.32 * _loopable_wave(_sine_wave, 392.00))  # G4 sine
        synths["pinky"] = loop_sound(0.32 * _loopable_wave(_triangle_wave, 493.88))  # B4 triangle
        return synths

    # ------------------------ Public trigger operations ------------------------

    def play_drum(self, name: str) -> None:
        sound = self.drum_sounds.get(name)
        if sound is not None:
            sound.play()  # one-shot

    def start_synth(self, finger: str) -> None:
        if finger in self.active_right_channels:
            return
        sound = self.synth_sounds.get(finger)
        if sound is None:
            return
        channel = sound.play(loops=-1, fade_ms=35)
        if channel is not None:
            self.active_right_channels[finger] = channel

    def stop_synth(self, finger: str, fade_ms: int = 120) -> None:
        ch = self.active_right_channels.pop(finger, None)
        if ch is not None:
            ch.fadeout(fade_ms)

    def stop_all_synth(self) -> None:
        for finger in list(self.active_right_channels.keys()):
            self.stop_synth(finger)


# ----------------------------- Vision utilities -----------------------------

FINGER_TIPS = {
    "thumb": 4,
    "index": 8,
    "middle": 12,
    "ring": 16,
    "pinky": 20,
}


@dataclass
class TouchState:
    """Per-finger hysteresis state for touch detection."""

    is_touching: bool = False

    def update(self, distance_px: float, diag_px: float, on_ratio: float, off_ratio: float) -> Tuple[bool, bool]:
        on_threshold = on_ratio * diag_px
        off_threshold = off_ratio * diag_px
        pressed = False
        released = False
        if not self.is_touching and distance_px <= on_threshold:
            self.is_touching = True
            pressed = True
        elif self.is_touching and distance_px >= off_threshold:
            self.is_touching = False
            released = True
        return pressed, released


class HandMusicApp:
    """Main application: tracks both hands and triggers sounds."""

    def __init__(self) -> None:
        self.audio = AudioEngine()

        with _suppress_console_output():
            self.hands = mp.solutions.hands.Hands(
                static_image_mode=False,
                max_num_hands=2,
                model_complexity=1,
                min_detection_confidence=0.6,
                min_tracking_confidence=0.6,
            )

        self.drawer = mp.solutions.drawing_utils
        self.draw_style = mp.solutions.drawing_styles

        # Hysteresis thresholds relative to hand bbox diagonal
        self.touch_on_ratio = 0.18
        self.touch_off_ratio = 0.25

        # Minimal UI configuration
        self.show_skeleton = False
        self.show_idle_tips = False  # draw tips even when not touching
        self.tip_radius = 4
        self.touch_color = (0, 255, 0)
        self.idle_color = (60, 60, 60)

        # Per-hand, per-finger touch states
        self.touch_states: Dict[str, Dict[str, TouchState]] = {
            "Left": {f: TouchState() for f in ("index", "middle", "ring", "pinky")},
            "Right": {f: TouchState() for f in ("index", "middle", "ring", "pinky")},
        }

        # Map left-hand fingers to drum names
        self.left_drum_map: Dict[str, str] = {
            "index": "snare",
            "middle": "kick",
            "ring": "hihat",
            "pinky": "clap",
        }

    def _landmarks_to_pixels(self, lm_list, w: int, h: int) -> List[Tuple[int, int]]:
        pts = []
        for lm in lm_list:
            x = int(lm.x * w)
            y = int(lm.y * h)
            pts.append((x, y))
        return pts

    def _bbox_diag(self, pts: List[Tuple[int, int]]) -> float:
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        dx = float(max(xs) - min(xs) + 1)
        dy = float(max(ys) - min(ys) + 1)
        return math.hypot(dx, dy)

    def _process_hand(self, label: str, pts: List[Tuple[int, int]], frame: np.ndarray) -> None:
        diag = self._bbox_diag(pts)
        thumb = pts[FINGER_TIPS["thumb"]]
        for finger in ("index", "middle", "ring", "pinky"):
            tip = pts[FINGER_TIPS[finger]]
            dist = math.hypot(tip[0] - thumb[0], tip[1] - thumb[1])
            state = self.touch_states[label][finger]
            pressed, released = state.update(dist, diag, self.touch_on_ratio, self.touch_off_ratio)

            # Minimal visual feedback: small dot only when touching (or faint if enabled)
            if self.show_idle_tips or state.is_touching:
                color = self.touch_color if state.is_touching else self.idle_color
                cv2.circle(frame, tip, self.tip_radius, color, -1)

            if label == "Left":
                if pressed:
                    self.audio.play_drum(self.left_drum_map[finger])
            else:  # Right hand controls synth
                if pressed:
                    self.audio.start_synth(finger)
                elif released:
                    self.audio.stop_synth(finger)

    def run(self) -> None:
        cap = cv2.VideoCapture(0)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 960)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 540)
        if not cap.isOpened():  # pragma: no cover
            print("Could not open camera")
            return

        # Create a resizable window (no HUD text drawn anywhere)
        window_name = "HandMusic"
        cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(window_name, 960, 540)

        right_visible = False
        try:
            while True:
                ok, frame = cap.read()
                if not ok:
                    break

                # Mirror for a natural selfie-view while preserving handedness labels
                frame = cv2.flip(frame, 1)
                h, w = frame.shape[:2]

                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                rgb.flags.writeable = False
                with _suppress_console_output():
                    results = self.hands.process(rgb)

                seen_right = False
                if results.multi_hand_landmarks and results.multi_handedness:
                    for hand_lms, handedness in zip(results.multi_hand_landmarks, results.multi_handedness):
                        label = handedness.classification[0].label  # "Left" or "Right"
                        pts = self._landmarks_to_pixels(hand_lms.landmark, w, h)

                        # Optional skeleton (off by default for minimal UI)
                        if self.show_skeleton:
                            self.drawer.draw_landmarks(
                                frame,
                                hand_lms,
                                mp.solutions.hands.HAND_CONNECTIONS,
                                self.draw_style.get_default_hand_landmarks_style(),
                                self.draw_style.get_default_hand_connections_style(),
                            )

                        self._process_hand(label, pts, frame)
                        if label == "Right":
                            seen_right = True

                # Stop sustained tones if the right hand disappears
                if right_visible and not seen_right:
                    self.audio.stop_all_synth()
                right_visible = seen_right

                # Suppress noisy C++ logs that sometimes print to console on imshow/waitKey
                with _suppress_console_output():
                    cv2.imshow(window_name, frame)
                key = cv2.waitKey(1) & 0xFF
                if key == 27 or key == ord("q"):
                    break
        finally:
            cap.release()
            cv2.destroyAllWindows()
            self.audio.stop_all_synth()


def main() -> None:
    app = HandMusicApp()
    app.run()


if __name__ == "__main__":
    main()


