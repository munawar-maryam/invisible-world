# Invisible World

**See a pulse in someone's face and vibrations too small for the eye, live, with an ordinary webcam.**

### [Try it in your browser](https://meryambutt123-a11y.github.io/invisible-world/)

[![Start screen: a person drawn entirely in blood vessels](docs/plate.png)](https://meryambutt123-a11y.github.io/invisible-world/)

Nothing to install, and it works on phones. Your video never leaves your device. No camera? The page has a simulated person you can use to try to fool it.

![Blood flow mode on the built-in synthetic scene](docs/blood.gif)

*The built-in demo: a computer-made face with a known pulse of 72 BPM. The colour change is far too small to see without magnification.*

No special hardware, no GPU, no cloud. There are two versions: a **web page** with pulse, blood flow and trust checks, and a **Python app** that adds motion magnification and vibration measurement.

## Can you trust this?

Webcam pulse software can print a confident number for a coffee mug. This one has to earn it: a BPM appears only when seven checks pass.

| Check | What it catches |
|---|---|
| Enough data | Guessing from too few heartbeats |
| Frame rate | A camera too slow to follow a pulse |
| Light | Skin that is too dark or washed out |
| Stillness | Head movement posing as a signal |
| Clear rhythm | Random noise with no dominant beat |
| Steady reading | Estimates that jump around |
| **Wall test** | Flickering light posing as a heartbeat |

The **wall test** is a control experiment. The same analysis runs on a patch of background. A wall has no heart, so if it shows the same rhythm, the reading is rejected.

![Pulse mode with all checks passed](docs/pulse.png)

## Run the Python app

Needs Python 3.10 or newer.

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows
source .venv/bin/activate       # macOS / Linux
pip install -r requirements.txt

python -m invisible_world            # webcam
python -m invisible_world --demo     # no camera needed
python -m invisible_world --video clip.mp4 --mode blood --output result.mp4
```

| Key | Action |
|---|---|
| `1` `2` `3` `4` | Pulse, blood flow, motion magnifier, vibration map |
| `+` `-` | More or less magnification |
| `T` | Show or hide the trust checks |
| `L` | Log a reading to `readings.csv` |
| `R` `S` | Record video, save a picture |
| `Q` | Quit |

**For a good pulse reading:** face a window or lamp, keep some plain wall in view, and sit still for about 15 seconds.
**For vibrations:** rest the camera on something solid and drag a box around a textured object.

## How it works

**Pulse.** Each heartbeat changes skin colour by well under 1%. The app averages the forehead and cheeks, combines red, green and blue with the POS method so brightness changes cancel out, and finds the strongest rhythm between 42 and 180 BPM with an FFT.

**Magnification.** Every pixel is treated as a signal over time. A band-pass filter keeps only the interesting frequencies, which are multiplied and added back. Colour works on a heavily shrunken image to beat camera noise; motion works on a Laplacian pyramid. The filters are recursive, so they run live.

**Vibration.** Lucas-Kanade optical flow follows points in the chosen box, and an FFT finds their frequency. The background is tracked too, to spot a shaking camera. The heatmap estimates movement in pixels from brightness change divided by image gradient.

![Vibration map of a synthetic beam clamped on the left](docs/heatmap.png)

| File | Job |
|---|---|
| `spectrum.py` | Resampling, FFT, peak quality |
| `pulse.py`, `face.py` | Colour to pulse wave, face and wall areas |
| `trust.py` | The trust rules and their limits |
| `monitor.py` | Joins the pulse steps together |
| `magnify.py`, `vibration.py` | Magnifiers, heatmap, frequency meter |
| `synthetic.py` | Scenes with known answers |
| `app.py`, `panel.py` | Window, keys, recording, drawing |

**In the browser.** `docs/` holds a JavaScript port with no libraries. It uses the same pulse method and trust limits as the Python code, plus one extra step: light changes that also appear on the wall are subtracted from the skin, which helps in rooms with changing light. The face detector is a from-scratch version of the Viola-Jones search, using OpenCV's trained data. The page's security policy blocks it from making network connections.

| File | Job |
|---|---|
| `docs/core.js` | Pulse, trust checks, colour magnifier |
| `docs/face.js` | Face detector, skin and wall areas |
| `docs/scene.js` | The simulated person |
| `docs/app.js` | Camera, controls, drawing |
| `docs/vessels.js` | The figure, grown by `tools/grow_vessels.mjs` |

## Testing

Python: `pip install pytest`, then `pytest`. Browser version: `node --test tests/web.test.mjs`. Both use synthetic scenes with known answers:

- pulses of 50, 72, 95 and 130 BPM are read to within 2 BPM
- a face with no pulse never gets a BPM
- a lamp pulsing at 72 BPM is caught by the wall test alone
- sub-pixel vibrations of 2 to 11 Hz are measured to within 0.1 Hz

**This shows that the maths works, not how accurate it is on real people.** That experiment is still to be done: log readings with `L`, count the pulse by hand at the same time, fill in `manual_bpm`, and run `python tools/accuracy.py readings.csv`.

## Limits

- **Not a medical device.** Don't use it for any health decision.
- Pulse reading is harder on darker skin, in dim light, and through makeup or video compression.
- The trust checks lower the chance of a wrong reading. They can't remove it.
- A 30 FPS camera sees only vibrations under 15 Hz. Faster ones, like most engines, appear as a false slower rhythm.
- The vibration map shows where something **moves** most. That is not the same as stress.
- Strong magnification also enlarges noise and big movements.
- Only measure people who have agreed to it.

## Credits

The methods come from published research. This is an independent implementation:

- Wu et al., *Eulerian Video Magnification for Revealing Subtle Changes in the World*, SIGGRAPH 2012
- Wang et al., *Algorithmic Principles of Remote PPG*, IEEE Transactions on Biomedical Engineering, 2017
- Lucas and Kanade, *An Iterative Image Registration Technique*, 1981
- Runions et al., *Modeling and Visualization of Leaf Venation Patterns*, SIGGRAPH 2005 (the blood vessel figure)
- Viola and Jones, *Rapid Object Detection using a Boosted Cascade of Simple Features*, 2001

The face detector data in `docs/cascade.js` comes from OpenCV and keeps its own Intel licence, included in that file. The Grenze typefaces are by Omnibus-Type, under the SIL Open Font License.

Project by Maryam Munawar. [MIT licence](LICENSE).
