#!/usr/bin/env python3
"""Single-track spectral analysis, white-harmonic excitation, and LPC resynthesis.

This programme follows the peak-analysis and phase-continuity methods in
mySinAnalysis2026.m and AdditiveSynth2026_HsuSM.m, with MAX_NUM_PEAKS = 1.
It selects one spectral peak per frame, tracks that component between frames,
then expands the track into an equal-amplitude (white-magnitude) integer
harmonic series. No subharmonics are generated.

Workflow:
  1. Run analyze_lpc.py to create <name>_lpc_filters.csv.
  2. Run this script and enter the same original WAV path in the terminal.
  3. The script creates the phase-locked harmonic excitation, filters it
     through the time-varying LPC synthesis filters, saves the WAVs and track
     CSV, and plays the excitation followed by the reconstruction.
"""

from __future__ import annotations

import csv
import re
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import get_window

from lpc_analysis import (
    interpolate_lpc_coefficient_frames,
    synthesize_time_varying_lpc,
)


# ---------------------------------------------------------------------------
# Settings. These are deliberately defined here rather than requested in the
# terminal. R is the synthesis hop; every sinusoidal frame has length 2*R.
# ---------------------------------------------------------------------------
HOP_MS = 20.0                    # R; frame length is 2*R = 40 ms by default.
MAX_NUM_PEAKS = 1               # Estimate one spectral track; harmonics are generated below.
FFT_OVERSAMPLE = 4              # Zero-padding improves sub-bin frequency estimates.
MIN_PEAK_SEPARATION_HZ = 35.0  # Minimum separation for peak suppression.
MAX_TRACK_JUMP_HZ = 100.0      # AdditiveSynth nearest-track association limit.
WINDOW = "hann"                # Periodic Hann, as in hann(2*R+1) with last removed.

# The MATLAB peak analysis returns 20*log10(abs(X)). We scale the FFT by the
# coherent-gain correction 2/sum(window), so an isolated bin-centred cosine's
# estimated amplitude is approximately its peak amplitude in the input WAV.
# Set False to reproduce raw FFT-magnitude scaling more literally.
NORMALIZE_SPECTRUM_TO_PEAK_AMPLITUDE = True
PHASE_ESTIMATION_METHOD = "weighted_ls"  # or "spectral_interpolation" for the MATLAB formula.

# White harmonic distribution: every integer harmonic below Nyquist has the
# same peak amplitude as the estimated track. No subharmonics are generated.
MAX_HARMONICS: int | None = None  # None means all integer harmonics below Nyquist.
NORMALIZE_HARMONIC_RMS = False    # False preserves equal partial amplitudes.

# Audio playback is independently peak-normalized; saved FLOAT WAVs are not.
PLAYBACK_PEAK = 0.95


# ---------------------------------------------------------------------------
# Input and LPC filter CSV loading
# ---------------------------------------------------------------------------
def prompt_for_original_wav() -> Path:
    """Ask for the original WAV path in the terminal (no file dialog)."""
    while True:
        entered = input("Enter the path to the ORIGINAL WAV file: ").strip()
        entered = entered.strip('"').strip("'")
        if not entered:
            print("Please enter a file path.")
            continue
        path = Path(entered).expanduser()
        if not path.is_file():
            print(f"File not found: {path}")
            continue
        if path.suffix.lower() != ".wav":
            print("The input must be a .wav file.")
            continue
        return path.resolve()


def load_filter_csv(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Load frame centres and ordered a0...ap LPC coefficient rows."""
    with path.open("r", newline="", encoding="utf-8-sig") as file:
        reader = csv.DictReader(file)
        if not reader.fieldnames:
            raise ValueError(f"No CSV header found in {path}")

        coefficient_columns: list[tuple[int, str]] = []
        for name in reader.fieldnames:
            match = re.fullmatch(r"a(\d+)", name.strip())
            if match:
                coefficient_columns.append((int(match.group(1)), name))
        coefficient_columns.sort(key=lambda item: item[0])
        indices = [index for index, _ in coefficient_columns]
        if indices != list(range(len(indices))):
            raise ValueError(
                "Filter CSV must contain consecutive coefficient columns "
                "a0, a1, ..., ap."
            )
        if not coefficient_columns:
            raise ValueError("No LPC coefficient columns (a0, a1, ...) found.")
        if "center_sample" not in reader.fieldnames:
            raise ValueError("Filter CSV is missing center_sample.")

        centres: list[float] = []
        filters: list[list[float]] = []
        for row in reader:
            centres.append(float(row["center_sample"]))
            filters.append([float(row[column]) for _, column in coefficient_columns])

    A_frames = np.asarray(filters, dtype=np.float64)
    frame_centres = np.asarray(centres, dtype=np.float64)
    if A_frames.ndim != 2 or A_frames.shape[0] == 0:
        raise ValueError("Filter CSV contains no LPC frames.")
    if not np.isfinite(A_frames).all() or not np.isfinite(frame_centres).all():
        raise ValueError("Filter CSV contains non-finite values.")
    if np.any(np.diff(frame_centres) <= 0):
        raise ValueError("Filter frame centres must be strictly increasing.")
    if not np.allclose(A_frames[:, 0], 1.0, rtol=1e-7, atol=1e-10):
        raise ValueError("Expected normalized LPC coefficients with a0 = 1.")
    return A_frames, frame_centres


# ---------------------------------------------------------------------------
# mySinAnalysis2026: spectral peak analysis
# ---------------------------------------------------------------------------
def analyse_spectral_peaks(
    frame: np.ndarray,
    sample_rate: int,
    *,
    max_num_peaks: int = MAX_NUM_PEAKS,
    min_separation_hz: float = MIN_PEAK_SEPARATION_HZ,
    fft_oversample: int = FFT_OVERSAMPLE,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return peak amplitudes (dB), frequencies (rad/sample), and phases.

    This closely follows mySinAnalysis2026.m. This function applies the
    periodic Hann analysis window internally. The FFT vector contains DC
    through the bin below
    Nyquist, excluding the Nyquist bin itself.
    """
    x = np.asarray(frame, dtype=np.float64)
    if x.ndim != 1 or x.size < 6 or x.size % 2:
        raise ValueError("Analysis frame must be a 1-D even-length array >= 6 samples.")
    if max_num_peaks < 1 or min_separation_hz < 0 or fft_oversample < 1:
        raise ValueError("max_num_peaks/fft_oversample must be positive and min_separation_hz non-negative")

    frame_length = x.size
    window = np.asarray(get_window(WINDOW, frame_length, fftbins=True), dtype=np.float64)
    windowed = x * window
    n_fft = frame_length * int(fft_oversample)
    # rfft returns [DC ... Nyquist]; the method excludes Nyquist. Optional
    # zero-padding only interpolates the spectrum more finely; it does not
    # change the analysis window or the frame-to-frame synthesis hop.
    spectrum = np.fft.rfft(windowed, n=n_fft)[:-1]
    M = spectrum.size
    if M < 3:
        raise ValueError("Spectrum must contain at least three positive-frequency bins.")

    if NORMALIZE_SPECTRUM_TO_PEAK_AMPLITUDE:
        window_sum = float(np.sum(window))
        if window_sum > np.finfo(np.float64).tiny:
            spectrum = spectrum * (2.0 / window_sum)

    tiny = np.finfo(np.float64).tiny
    mag_db = 20.0 * np.log10(np.maximum(np.abs(spectrum), tiny))
    sample_offsets = np.arange(frame_length, dtype=np.float64)
    weighted_x = window * x
    phase_unwrapped = np.unwrap(np.angle(spectrum))
    if PHASE_ESTIMATION_METHOD not in {"weighted_ls", "spectral_interpolation"}:
        raise ValueError(
            "PHASE_ESTIMATION_METHOD must be 'weighted_ls' or 'spectral_interpolation'."
        )

    # Match MATLAB: interior local maxima, strict on the left and non-strict
    # on the right. DC and the highest retained positive-frequency bin are
    # intentionally ineligible because interpolation needs both neighbours.
    peak_bins = np.flatnonzero(
        (mag_db[1:-1] > mag_db[:-2]) & (mag_db[1:-1] >= mag_db[2:])
    ) + 1

    # MATLAB pads to maxNumPeaks with -199 dB, zero-frequency, zero-phase slots.
    out_amp_db = np.full(max_num_peaks, -199.0, dtype=np.float64)
    out_freq_rad = np.zeros(max_num_peaks, dtype=np.float64)
    out_phase = np.zeros(max_num_peaks, dtype=np.float64)

    if peak_bins.size == 0:
        return out_amp_db, out_freq_rad, out_phase

    # Sort candidates by descending magnitude; stronger peaks suppress nearby
    # weaker peaks within D bins, exactly as in mySinAnalysis2026.m.
    df_hz = (sample_rate / 2.0) / M
    D = int(np.floor(min_separation_hz / df_hz))
    ordered = peak_bins[np.argsort(mag_db[peak_bins])[::-1]]
    accepted: list[int] = []
    for bin_index in ordered:
        if all(abs(int(bin_index) - kept) > D for kept in accepted):
            accepted.append(int(bin_index))
            if len(accepted) >= max_num_peaks:
                break

    peaks: list[tuple[float, float, float]] = []
    for bin_index in accepted:
        L0 = float(mag_db[bin_index])
        A = (
            float(mag_db[bin_index - 1])
            + float(mag_db[bin_index + 1])
            - 2.0 * L0
        ) / 2.0
        B = (float(mag_db[bin_index + 1]) - float(mag_db[bin_index - 1])) / 2.0

        if abs(A) < np.finfo(np.float64).eps:
            q = 0.0
            refined_amp_db = L0
        else:
            q = float(np.clip(-B / (2.0 * A), -0.5, 0.5))
            refined_amp_db = L0 - (B * B) / (4.0 * A)

        # MATLAB: ((ii-1)+q)*pi/M, with ii represented here by bin_index+1.
        frequency_rad = ((bin_index + q) * np.pi) / M

        if PHASE_ESTIMATION_METHOD == "spectral_interpolation":
            # Literal phase interpolation used in mySinAnalysis2026.m.
            if q >= 0.0:
                phase = (
                    (1.0 - q) * phase_unwrapped[bin_index]
                    + q * phase_unwrapped[bin_index + 1]
                )
            else:
                phase = (
                    (1.0 + q) * phase_unwrapped[bin_index]
                    + (-q) * phase_unwrapped[bin_index - 1]
                )
        else:
            # Robust alternative: phase from a weighted sinusoid least-squares
            # fit at the refined frequency. Direct phase interpolation can
            # select the wrong 2*pi branch in multi-tone mixtures.
            cosine = np.cos(frequency_rad * sample_offsets)
            sine = np.sin(frequency_rad * sample_offsets)
            cc = float(np.dot(window, cosine * cosine))
            ss = float(np.dot(window, sine * sine))
            cs = float(np.dot(window, cosine * sine))
            xc = float(np.dot(weighted_x, cosine))
            xs = float(np.dot(weighted_x, sine))
            determinant = cc * ss - cs * cs
            if determinant > np.finfo(np.float64).eps:
                cosine_coefficient = (xc * ss - xs * cs) / determinant
                sine_coefficient = (xs * cc - xc * cs) / determinant
                phase = float(np.arctan2(-sine_coefficient, cosine_coefficient))
            else:
                phase = float(phase_unwrapped[bin_index])
        peaks.append((float(refined_amp_db), float(frequency_rad), float(phase)))

    # mySinAnalysis2026 sorts the output by frequency. Unused slots have
    # zero frequency and therefore appear first, but they are silent (-199 dB).
    peaks.sort(key=lambda peak: peak[1])
    for i, (amp_db, freq_rad, phase) in enumerate(peaks[:max_num_peaks]):
        out_amp_db[i] = amp_db
        out_freq_rad[i] = freq_rad
        out_phase[i] = phase

    # Keep active peaks at the end, as MATLAB's sortrows places zero-frequency
    # padding first. This makes the active portion easy to identify.
    return out_amp_db, out_freq_rad, out_phase


# ---------------------------------------------------------------------------
# AdditiveSynth2026_HsuSM: nearest-track connection, phase update and OLA
# ---------------------------------------------------------------------------
def update_track_phases(
    current_freqs_rad: np.ndarray,
    current_amps_db: np.ndarray,
    previous_freqs_rad: np.ndarray,
    previous_phases: np.ndarray,
    previous_track_ids: np.ndarray,
    sample_rate: int,
    hop_length: int,
    next_track_id: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, int, np.ndarray]:
    """Apply the supplied nearest-neighbour and split-resolution rule.

    Each current peak chooses its nearest previous frequency. If the distance
    exceeds MAX_TRACK_JUMP_HZ it is a birth (phase reset to zero). When several
    current peaks select the same previous peak, only the strongest inherits
    that track; the others are births. The phase update is copied from the
    MATLAB formula.

    Returns current phases, persistent track IDs, previous-peak indices
    (or -1 for births), next unused ID, and a boolean continuation flag.
    """
    n_current = current_freqs_rad.size
    phases = np.zeros(n_current, dtype=np.float64)
    track_ids = np.full(n_current, -1, dtype=np.int64)
    previous_indices = np.full(n_current, -1, dtype=np.int64)
    continued = np.zeros(n_current, dtype=bool)

    active_previous = np.flatnonzero(previous_freqs_rad > 0.0)
    if active_previous.size:
        proposed: dict[int, list[int]] = {}
        max_jump_rad = 2.0 * np.pi * MAX_TRACK_JUMP_HZ / sample_rate

        for j, current_frequency in enumerate(current_freqs_rad):
            if current_frequency <= 0.0:
                continue
            distances = np.abs(previous_freqs_rad[active_previous] - current_frequency)
            nearest_local = int(np.argmin(distances))
            nearest_previous = int(active_previous[nearest_local])
            if float(distances[nearest_local]) <= max_jump_rad:
                proposed.setdefault(nearest_previous, []).append(j)

        # Resolve splits: the loudest current peak keeps the previous track.
        for previous_index, current_indices in proposed.items():
            winner = max(current_indices, key=lambda j: current_amps_db[j])
            phases[winner] = previous_phases[previous_index] + (
                3.0 * previous_freqs_rad[previous_index]
                - current_freqs_rad[winner]
            ) * 0.5 * hop_length
            track_ids[winner] = previous_track_ids[previous_index]
            previous_indices[winner] = previous_index
            continued[winner] = True

    # Every unmatched peak, and every split loser, is a new track with phase 0.
    for j, frequency in enumerate(current_freqs_rad):
        if frequency > 0.0 and track_ids[j] < 0:
            track_ids[j] = next_track_id
            next_track_id += 1

    return phases, track_ids, previous_indices, next_track_id, continued


def _synthesize_white_harmonic_frame(
    frequency_rad_sample: float,
    amplitude_peak: float,
    phase_radians: float,
    sample_offsets: np.ndarray,
    sample_rate: int,
) -> tuple[np.ndarray, int]:
    """Synthesize a phase-locked, equal-amplitude harmonic series for a frame.

    Harmonic k has angular frequency k*f0 and phase k*phi. All integer
    harmonics strictly below Nyquist are included unless MAX_HARMONICS caps
    the count. There are no subharmonics.
    """
    if frequency_rad_sample <= 0.0 or amplitude_peak <= 0.0:
        return np.zeros_like(sample_offsets, dtype=np.float64), 0

    f0_hz = frequency_rad_sample * sample_rate / (2.0 * np.pi)
    nyquist_below = np.nextafter(sample_rate / 2.0, 0.0)
    harmonic_count = int(np.floor(nyquist_below / f0_hz))
    if MAX_HARMONICS is not None:
        if MAX_HARMONICS < 1:
            raise ValueError("MAX_HARMONICS must be None or a positive integer")
        harmonic_count = min(harmonic_count, int(MAX_HARMONICS))
    if harmonic_count < 1:
        return np.zeros_like(sample_offsets, dtype=np.float64), 0

    harmonic_numbers = np.arange(1, harmonic_count + 1, dtype=np.float64)
    phases = harmonic_numbers * phase_radians
    angular_frequencies = harmonic_numbers * frequency_rad_sample
    frame = amplitude_peak * np.sum(
        np.cos(
            angular_frequencies[:, None] * sample_offsets[None, :]
            + phases[:, None]
        ),
        axis=0,
    )
    if NORMALIZE_HARMONIC_RMS:
        frame /= np.sqrt(harmonic_count)
    return frame, harmonic_count


def analyse_and_synthesize_harmonic(
    audio: np.ndarray,
    sample_rate: int,
    *,
    hop_ms: float = HOP_MS,
    max_num_peaks: int = MAX_NUM_PEAKS,
    min_separation_hz: float = MIN_PEAK_SEPARATION_HZ,
) -> tuple[np.ndarray, list[dict[str, np.ndarray]], int]:
    """Track one detected sinusoid and synthesize its white harmonic series.

    A frame has length 2*R and adjacent frames are R samples apart. The
    tracked component's frequency, amplitude and phase are estimated using
    the supplied peak-analysis and phase-continuity procedures. Each frame is
    expanded into integer harmonics with equal amplitudes, Hann-windowed and
    overlap-added at 50%. The output is cropped to the original signal length.
    """
    x = np.asarray(audio, dtype=np.float64)
    if x.ndim != 1 or x.size == 0 or not np.isfinite(x).all():
        raise ValueError("audio must be a non-empty finite mono signal")
    if hop_ms <= 0.0:
        raise ValueError("HOP_MS must be positive")

    R = int(round(sample_rate * hop_ms / 1000.0))
    if R < 4:
        raise ValueError("The synthesis hop is too short for spectral peak analysis")
    frame_length = 2 * R
    window = np.asarray(get_window(WINDOW, frame_length, fftbins=True), dtype=np.float64)

    # Frames start at input samples 0,R,2R,... . Pad only the right edge so
    # the final frame can be analysed without changing the first-frame phase.
    n_frames = int(np.ceil(x.size / R))
    padded_input = np.pad(x, (0, frame_length), mode="constant")

    frame_records: list[dict[str, np.ndarray]] = []
    previous_freqs = np.zeros(0, dtype=np.float64)
    previous_phases = np.zeros(0, dtype=np.float64)
    previous_track_ids = np.zeros(0, dtype=np.int64)
    next_track_id = 0

    print(
        f"Analysing {n_frames} frames: {frame_length} samples "
        f"({1000.0 * frame_length / sample_rate:.1f} ms), "
        f"{R} sample hop ({1000.0 * R / sample_rate:.1f} ms), "
        f"up to {max_num_peaks} peaks per frame, "
        f"{FFT_OVERSAMPLE}x FFT zero-padding..."
    )

    for frame_index in range(n_frames):
        start = frame_index * R
        analysis_frame = padded_input[start : start + frame_length]
        amps_db, freqs_rad, measured_phases = analyse_spectral_peaks(
            analysis_frame,
            sample_rate,
            max_num_peaks=max_num_peaks,
            min_separation_hz=min_separation_hz,
            fft_oversample=FFT_OVERSAMPLE,
        )
        active = freqs_rad > 0.0
        amps_db = amps_db[active]
        freqs_rad = freqs_rad[active]
        measured_phases = measured_phases[active]

        if frame_index == 0:
            # The FFT phase is relative to the frame's first sample, here t=0.
            phases = measured_phases.copy()
            track_ids = np.arange(next_track_id, next_track_id + freqs_rad.size, dtype=np.int64)
            next_track_id += freqs_rad.size
            previous_indices = np.full(freqs_rad.size, -1, dtype=np.int64)
            continued = np.zeros(freqs_rad.size, dtype=bool)
        else:
            phases, track_ids, previous_indices, next_track_id, continued = update_track_phases(
                freqs_rad,
                amps_db,
                previous_freqs,
                previous_phases,
                previous_track_ids,
                sample_rate,
                R,
                next_track_id,
            )

        frame_centres_original = start + (frame_length - 1) / 2.0
        frame_frequency_hz = freqs_rad * sample_rate / (2.0 * np.pi)
        frame_amplitudes = np.power(10.0, amps_db / 20.0)
        if freqs_rad.size:
            _, frame_harmonic_count = _synthesize_white_harmonic_frame(
                float(freqs_rad[0]),
                float(frame_amplitudes[0]),
                float(phases[0]),
                np.zeros(1, dtype=np.float64),
                sample_rate,
            )
        else:
            frame_harmonic_count = 0

        frame_records.append({
            "frame_index": np.asarray([frame_index], dtype=np.int64),
            "center_sample": np.asarray([frame_centres_original], dtype=np.float64),
            "frequency_rad_sample": freqs_rad.copy(),
            "frequency_hz": frame_frequency_hz,
            "amplitude_db": amps_db.copy(),
            "amplitude_peak": frame_amplitudes,
            "phase_radians": phases.copy(),
            "track_id": track_ids.copy(),
            "previous_track_index": previous_indices.copy(),
            "continued": continued.copy(),
            "harmonic_count": np.asarray([frame_harmonic_count], dtype=np.int64),
        })

        previous_freqs = freqs_rad.copy()
        previous_phases = phases.copy()
        previous_track_ids = track_ids.copy()

        if (frame_index + 1) % 250 == 0:
            print(f"  processed {frame_index + 1}/{n_frames} frames")

    # Build a buffer whose index R corresponds to input time 0. Add a virtual
    # pre-roll frame at input time -R; it uses the first frame's tracks with
    # phase shifted backwards by omega*R. Thus its second half joins the first
    # real synthesis frame continuously, while Hann windows sum to unity.
    left_pad = R
    ola = np.zeros(x.size + 3 * R, dtype=np.float64)
    nn = np.arange(frame_length, dtype=np.float64)

    first = frame_records[0]
    first_freqs = first["frequency_rad_sample"]
    first_amps = first["amplitude_peak"]
    first_phases = first["phase_radians"]
    if first_freqs.size:
        # Extrapolate the tracked sinusoid backwards by one hop, then multiply
        # its phase by each harmonic number inside the frame synthesizer.
        virtual_phase = float(first_phases[0] - first_freqs[0] * R)
        virtual_frame, _ = _synthesize_white_harmonic_frame(
            float(first_freqs[0]),
            float(first_amps[0]),
            virtual_phase,
            nn,
            sample_rate,
        )
        ola[:frame_length] += virtual_frame * window

    # Actual frame i begins at input time i*R, which is padded index R+i*R.
    for i, record in enumerate(frame_records):
        freqs = record["frequency_rad_sample"]
        amps = record["amplitude_peak"]
        phases = record["phase_radians"]
        if freqs.size:
            frame_signal, _ = _synthesize_white_harmonic_frame(
                float(freqs[0]),
                float(amps[0]),
                float(phases[0]),
                nn,
                sample_rate,
            )
            frame_signal *= window
        else:
            frame_signal = np.zeros(frame_length, dtype=np.float64)
        start = left_pad + i * R
        ola[start : start + frame_length] += frame_signal

    excitation = ola[left_pad : left_pad + x.size].copy()
    return excitation, frame_records, R


def save_track_csv(path: Path, frame_records: list[dict[str, np.ndarray]], sample_rate: int) -> None:
    """Save detected sinusoidal components and their track associations."""
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow([
            "frame_index",
            "center_sample",
            "center_time_seconds",
            "track_id",
            "frequency_hz",
            "amplitude_db",
            "amplitude_peak",
            "phase_radians",
            "continued_from_previous",
            "previous_track_index",
            "harmonic_count",
        ])
        for record in frame_records:
            frame_index = int(record["frame_index"][0])
            center = float(record["center_sample"][0])
            for j in range(record["frequency_hz"].size):
                prev_index = int(record["previous_track_index"][j])
                writer.writerow([
                    frame_index,
                    f"{center:.8f}",
                    f"{center / sample_rate:.10f}",
                    int(record["track_id"][j]),
                    f"{record['frequency_hz'][j]:.8f}",
                    f"{record['amplitude_db'][j]:.8f}",
                    f"{record['amplitude_peak'][j]:.12g}",
                    f"{record['phase_radians'][j]:.12g}",
                    bool(record["continued"][j]),
                    prev_index,
                    int(record["harmonic_count"][0]),
                ])


def play_signal(sd, signal: np.ndarray, sample_rate: int, label: str) -> None:
    """Play a peak-normalized copy without changing the saved waveform."""
    y = np.asarray(signal, dtype=np.float64)
    if y.ndim != 1 or not np.isfinite(y).all():
        raise ValueError(f"{label} must be a finite mono signal")
    peak = float(np.max(np.abs(y))) if y.size else 0.0
    if peak <= np.finfo(np.float64).tiny:
        print(f"{label} is silent; skipping playback.")
        return
    playback = y * (PLAYBACK_PEAK / peak)
    print(f"Playing {label}...")
    sd.play(playback.astype(np.float32), sample_rate)
    sd.wait()


def main() -> None:
    original_path = prompt_for_original_wav()
    filters_path = original_path.with_name(original_path.stem + "_lpc_filters.csv")
    excitation_path = original_path.with_name(
        original_path.stem + "_lpc_single_track_white_harmonic_excitation.wav"
    )
    reconstruction_path = original_path.with_name(
        original_path.stem + "_lpc_single_track_white_harmonic_reconstruction.wav"
    )
    tracks_path = original_path.with_name(
        original_path.stem + "_lpc_single_track_white_harmonic_track.csv"
    )

    if not filters_path.is_file():
        raise SystemExit(
            f"LPC filter file not found: {filters_path}\n"
            "Run python analyze_lpc.py first, using this same WAV file."
        )

    audio, sample_rate = sf.read(original_path, dtype="float64", always_2d=False)
    if audio.ndim == 2:
        print(f"Input has {audio.shape[1]} channels; downmixing to mono by averaging.")
        audio = np.mean(audio, axis=1)
    elif audio.ndim != 1:
        raise SystemExit(f"Unsupported audio shape: {audio.shape}")
    if audio.size == 0 or not np.isfinite(audio).all():
        raise SystemExit("Input WAV is empty or contains non-finite samples.")

    A_frames, lpc_frame_centres = load_filter_csv(filters_path)
    print(f"\nInput: {original_path}")
    print(f"Sample rate: {sample_rate} Hz; duration: {audio.size / sample_rate:.3f} s")
    print(f"Loaded {A_frames.shape[0]} LPC filters of order {A_frames.shape[1] - 1}.")
    print(
        f"Single-track method: {2.0 * HOP_MS:g} ms Hann frames, "
        f"{HOP_MS:g} ms hop, {MAX_NUM_PEAKS} peak/frame, "
        f"minimum peak separation {MIN_PEAK_SEPARATION_HZ:g} Hz, "
        f"{FFT_OVERSAMPLE}x FFT zero-padding, "
        f"maximum track jump {MAX_TRACK_JUMP_HZ:g} Hz, "
        f"phase method {PHASE_ESTIMATION_METHOD}."
    )
    print(
        "White harmonic excitation: all integer harmonics strictly below "
        f"Nyquist, {'unlimited' if MAX_HARMONICS is None else f'capped at {MAX_HARMONICS}'}, "
        f"equal partial amplitude, RMS normalization {NORMALIZE_HARMONIC_RMS}."
    )

    excitation, frame_records, hop_length = analyse_and_synthesize_harmonic(
        audio,
        int(sample_rate),
        hop_ms=HOP_MS,
        max_num_peaks=MAX_NUM_PEAKS,
        min_separation_hz=MIN_PEAK_SEPARATION_HZ,
    )

    print("\nInterpolating LPC filters and synthesizing reconstruction...")
    A_samples = interpolate_lpc_coefficient_frames(
        A_frames,
        lpc_frame_centres,
        audio.size,
    )
    reconstruction = synthesize_time_varying_lpc(excitation, A_samples)

    sf.write(excitation_path, excitation.astype(np.float32), sample_rate, subtype="FLOAT")
    sf.write(
        reconstruction_path,
        reconstruction.astype(np.float32),
        sample_rate,
        subtype="FLOAT",
    )
    save_track_csv(tracks_path, frame_records, int(sample_rate))

    all_frequencies = np.concatenate([
        record["frequency_hz"] for record in frame_records if record["frequency_hz"].size
    ]) if any(record["frequency_hz"].size for record in frame_records) else np.array([])
    total_tracks = int(sum(record["frequency_hz"].size for record in frame_records))
    harmonic_counts = np.asarray(
        [int(record["harmonic_count"][0]) for record in frame_records], dtype=np.int64
    )
    print("\nAnalysis and resynthesis complete.")
    print(f"Sinusoidal frames:       {len(frame_records)}")
    print(f"Frames with a track:     {total_tracks}")
    if harmonic_counts.size:
        print(
            f"Harmonic count range:    {harmonic_counts.min()}–{harmonic_counts.max()}"
        )
    if all_frequencies.size:
        print(
            f"Detected frequency span: {np.min(all_frequencies):.1f}–"
            f"{np.max(all_frequencies):.1f} Hz"
        )
    print(f"Sinusoidal excitation:   {excitation_path}")
    print(f"LPC reconstruction:      {reconstruction_path}")
    print(f"Track details:           {tracks_path}")
    print(
        "\nThe excitation uses one detected spectral track per frame as its "
        "fundamental, expanded into a phase-locked series of integer harmonics "
        "with equal amplitude. No subharmonics are generated."
    )

    try:
        import sounddevice as sd
    except ImportError as exc:
        raise SystemExit(
            "Audio files were saved, but playback requires sounddevice. "
            "Install it with: python -m pip install sounddevice"
        ) from exc

    print("\nEach signal is peak-normalized independently for listening.")
    print("Press Ctrl+C to stop playback.")
    play_signal(sd, excitation, int(sample_rate), "single-track white harmonic excitation")
    play_signal(sd, reconstruction, int(sample_rate), "harmonic excitation through LPC filters")
    print("\nFinished.")


if __name__ == "__main__":
    main()
