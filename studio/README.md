# Parrot Studio

Download [index.html](index.html) using GitHub's **Download raw file** button and open it in Edge or Chrome. If you cloned the repo, open `studio/index.html` directly. This single file contains the app and the sample from [8.wav](../8.wav). All processing runs on your device.

1. Select **Try sample** for a quick check. For a live demo, select **Record a phrase** and grant microphone access when prompted.
2. Speak a short sentence. Select **Stop & play** to hear it and watch the tube shape change. Recording stops automatically after 30 seconds. Use **Open audio** for a saved clip.
3. Switch between **Original** and **Parrot** during playback. Drag the waveform to inspect the tube at any point.
4. Select **Export** to save parrot audio (16 kHz mono WAV), the animation with audio (MP4 or WebM, browser dependent), or tube radii in cm (CSV). Keep the tab visible while saving video. This takes one playback plus a short silence to protect both ends of the clip.

Audio stays in memory until replaced or the page is closed. If microphone capture is blocked on local files, use a saved recording or the local preview below.

## Model

The browser worker implements a 23-section grey parrot model. It analyzes each new clip directly. At 16 kHz, 40 ms Hamming frames advance by 10 ms. Pre-emphasis is 0.97. Autocorrelation and order-18 Levinson–Durbin estimation give the human LPC filters. Their complex poles yield formant targets. Autocorrelation also estimates pitch.

The grey parrot lattice runs at 32 kHz with 18 fixed tracheal sections, one variable larynx section and four variable mouth sections. The tracheal radius comes from the supplied model's calibration. For every voiced frame the worker searches 1,024 precomputed shapes plus the previous fit, then refines the best choice by bounded coordinate search in log area. It follows F2 and F3 with a continuity penalty and leaves F1 free. The tube shape is a possible acoustic fit. It cannot uniquely recover an anatomical shape from speech.

The fitted radii yield junction reflections and a beak reflection of 0.90. Step-up recursion gives the synthesis filter, updated every 5 ms. The first 17 junctions have zero reflection, so many coefficients can be skipped. A harmonic source follows the pitch contour scaled around 279 Hz. Unvoiced parts use the input waveform with a 20 ms crossfade. This differs from the Python model's residual reconstruction. The faster search and sub-bin peak interpolation can also change the sound and tube shapes. Speech in noise, whispers and unusual pitches can reduce tracking quality.

## Rebuild and verify

Edit the layout in `studio.html.in`, styles in `style.css`, the audio model in `model.js` and the interface in `studio.js`. Run these commands from the repository root to rebuild and test the offline file. The build uses the Python 3 standard library. The tests use Node.js without npm dependencies.

```sh
python studio/build.py
node studio/test.js
```

Add `--save-example` to write `studio/parrot-studio-example.wav`. The fixture `reference.csv` holds voicing flags and human formants from the Python analysis of `8.wav`, one row per frame. It is used only in tests. The test independently recomputes all 23 filter coefficients and the full reference frequency grid, checks anatomical limits and tests silence, four synthetic vowels and a 30-second clip. On the supplied sample the browser model matches the reference voiced mask (121 of 315 frames). Median absolute errors measured against human targets are 7.2 Hz for F2 and 47.9 Hz for F3.

For a local development preview, run `python studio/preview.py` and open http://127.0.0.1:8934/ in your browser. The separate /test page substitutes a loop of the example for the microphone and checks exports in memory. Stop the preview with Ctrl+C.
