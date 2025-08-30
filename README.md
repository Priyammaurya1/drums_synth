# Hand Drums + Synth (MediaPipe + OpenCV + Pygame)

Play virtual drums with your left hand and a sustaining synth with your right hand. Touch any fingertip to the thumb to trigger sounds. You can use both hands simultaneously with low-latency audio.

## Features
- Left hand = drum one-shots
  - index: snare
  - middle: kick
  - ring: hi-hat
  - pinky: clap
- Right hand = synth (sustains while touching, fades on release)
  - index: saw (C4)
  - middle: square (E4)
  - ring: sine (G4)
  - pinky: triangle (B4)
- Minimal, resizable camera window
- Hysteresis-based touch detection for stable triggering

## Requirements
- Python 3.10+
- Webcam
- Windows/macOS/Linux

## Install
```bash
pip install mediapipe==0.10.14 opencv-python==4.10.0.84 pygame==2.6.0 numpy==2.1.0
```

## Run
```bash
python main.py
```
- Quit with Esc or q
- The window is resizable; the camera preview is mirrored (selfie view)

## How it works
- MediaPipe Hands provides 21 keypoints and handedness per hand
- The app measures distance from each fingertip to the thumb and compares it to a percentage of the hand size (diagonal of bounding box)
- Left-hand touches trigger drum samples (procedurally synthesized)
- Right-hand touches start/stop looped synth tones (procedurally generated waveforms)

## Customize
Open `main.py` and look for `HandMusicApp.__init__` to tweak:
- `self.touch_on_ratio` / `self.touch_off_ratio`: sensitivity thresholds
- `self.show_skeleton`: draw the full hand skeleton overlay
- `self.show_idle_tips`: draw fingertip dots when not touching
- `self.tip_radius`, `self.touch_color`, `self.idle_color`: UI style

Change sounds in `AudioEngine`:
- Drums: `_build_drums()` (kick, snare, hat, clap)
- Synth: `_build_synths()` (choose wave type and pitch)

## Performance tips
- Use even lighting facing you; avoid backlight for better tracking
- Close other CPU/Audio-heavy apps for lower latency
- If needed, reduce webcam resolution in `run()` with `CAP_PROP_FRAME_WIDTH/HEIGHT`

## Troubleshooting
- Camera won’t open: ensure no other app is using it
- Crackly audio: try headphones; increase mixer buffer in `pygame.mixer.pre_init(..., buffer=512)`
- Tracking unstable: raise `min_detection_confidence`/`min_tracking_confidence` in the MediaPipe Hands constructor

## License
MIT
