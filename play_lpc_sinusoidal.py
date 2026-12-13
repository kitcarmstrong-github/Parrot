#!/usr/bin/env python3
"""Estimate one sinusoidal track, add its harmonics and subharmonics, and
use the resulting flat-partial excitation with the time-varying LPC filters.

Workflow:
  1. Run analyze_lpc.py to create <name>_lpc_filters.csv.
  2. Run this program and enter the same original WAV path.
  3. The program estimates one frequency-continuous spectral-peak track,
     with an adjustable preference for lower-frequency candidates. It adds
     every integer harmonic below Nyquist and subharmonics down to the
     configured minimum frequency, filters the excitation through the LPC
     synthesis filters, saves, and plays both.

The excitation contains A[n]*cos(k*phi[n]) for integer harmonics k >= 1,
plus A[n]*cos(phi[n]/m) for subharmonic divisors m >= 2 whose frequencies
remain at or above MIN_SUBHARMONIC_FREQ_HZ. All active components have equal
amplitude and are phase-related to the tracked sinusoid. The tracked component
is not necessarily the true fundamental; it is the selected dominant track.
"""

from __future__ import annotations

import csv
import re
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import find_peaks, get_window

from lpc_analysis import (
    interpolate_lpc_coefficient_frames,
    synthesize_time_varying_lpc,
)


# ---------------------------------------------------------------------------
# Settings. Keep SINUSOID_FRAME_MS consistent with FRAME_MS in analyze_lpc.py.
# The sinusoidal analysis uses the LPC frame centres loaded from its CSV.
# ---------------------------------------------------------------------------
SINUSOID_FRAME_MS = 40.0
MIN_FREQ_HZ = 50.0
MAX_FREQ_HZ: float | None = None  # None means up to Nyquist.
FFT_OVERSAMPLE = 4                # Zero-padding factor for peak interpolation.
MAX_CANDIDATES_PER_FRAME = 20
TRACK_SMOOTHNESS = 2.5             # Cost per octave of frequency movement.
# Low-frequency preference added to the track-selection cost, per octave.
# A larger value makes lower-frequency candidates more attractive, even when
# a higher-frequency peak has a somewhat larger amplitude. 0 disables it.
LOW_FREQUENCY_PREFERENCE_PER_OCTAVE = 0.75
WINDOW = "hann"

# None includes every integer harmonic strictly below Nyquist.
MAX_HARMONICS: int | None = None

# Add subharmonics f_track/2, f_track/3, ... down to this frequency.
# Only subharmonics at or above this minimum are included.
MIN_SUBHARMONIC_FREQ_HZ = 40.0

# Optional 1/sqrt(number_of_active_partials) scaling keeps total excitation
# power more comparable while retaining equal amplitude among all components.
# Default: off.
NORMALIZE_HARMONIC_RMS = False


def prompt_for_original_wav() -> Path:
    """Ask for the original WAV path in the terminal, without a dialog."""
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

        coefficient_indices = [index for index, _ in coefficient_columns]
        if coefficient_indices != list(range(len(coefficient_indices))):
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


def _extract_frame(
    audio: np.ndarray,
    centre: float,
    frame_length: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Extract a centred, zero-padded frame and its sample coordinates."""
    # For an even frame length, the geometric centre lies half-way between
    # two samples; using (N-1)/2 preserves that convention.
    offsets = np.arange(frame_length, dtype=np.float64) - (frame_length - 1) / 2.0
    positions = np.rint(centre + offsets).astype(np.int64)
    frame = np.zeros(frame_length, dtype=np.float64)
    valid = (positions >= 0) & (positions < audio.size)
    frame[valid] = audio[positions[valid]]
    return frame, offsets


def _parabolic_peak(log_magnitude: np.ndarray, bin_index: int) -> float:
    """Return a sub-bin peak location using quadratic log-magnitude fit."""
    if bin_index <= 0 or bin_index >= log_magnitude.size - 1:
        return float(bin_index)
    left = float(log_magnitude[bin_index - 1])
    middle = float(log_magnitude[bin_index])
    right = float(log_magnitude[bin_index + 1])
    denominator = left - 2.0 * middle + right
    if abs(denominator) < 1.0e-15:
        offset = 0.0
    else:
        offset = 0.5 * (left - right) / denominator
    return float(bin_index + np.clip(offset, -0.5, 0.5))


def _fit_sinusoid(
    frame: np.ndarray,
    offsets: np.ndarray,
    window: np.ndarray,
    sample_rate: int,
    frequency_hz: float,
) -> tuple[float, float]:
    """Weighted-LS amplitude and phase at the frame centre."""
    omega = 2.0 * np.pi * frequency_hz / sample_rate
    cosine = np.cos(omega * offsets)
    sine = np.sin(omega * offsets)
    design = np.column_stack((cosine, sine))

    # Weighted least squares with window as the data weight.
    sqrt_weight = np.sqrt(np.maximum(window, 0.0))
    weighted_design = design * sqrt_weight[:, None]
    weighted_frame = frame * sqrt_weight
    coefficients, *_ = np.linalg.lstsq(weighted_design, weighted_frame, rcond=None)
    cos_coefficient, sin_coefficient = map(float, coefficients)

    amplitude = float(np.hypot(cos_coefficient, sin_coefficient))
    # x(t) = C*cos(wt) + S*sin(wt) = A*cos(wt + phase)
    phase = float(np.arctan2(-sin_coefficient, cos_coefficient))
    return amplitude, phase


def _frame_peak_candidates(
    frame: np.ndarray,
    offsets: np.ndarray,
    window: np.ndarray,
    sample_rate: int,
    nfft: int,
    min_freq_hz: float,
    max_freq_hz: float,
    max_candidates: int,
    low_frequency_preference_per_octave: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Find local spectral peaks and fit amplitude/phase for each candidate.

    Candidate pruning uses a frequency-biased magnitude score, so weaker
    low-frequency peaks are less likely to be discarded before track selection.
    """
    spectrum = np.fft.rfft(frame * window, n=nfft)
    magnitude = np.abs(spectrum)
    frequencies = np.fft.rfftfreq(nfft, d=1.0 / sample_rate)

    low_bin = max(1, int(np.ceil(min_freq_hz * nfft / sample_rate)))
    high_bin = min(
        magnitude.size - 2,
        int(np.floor(max_freq_hz * nfft / sample_rate)),
    )
    if high_bin <= low_bin:
        raise ValueError(
            "Frequency limits leave no usable FFT bins. Check MIN_FREQ_HZ "
            "and MAX_FREQ_HZ for this sample rate."
        )

    # Local maxima inside the permitted frequency range.
    peaks, _ = find_peaks(magnitude)
    peaks = peaks[(peaks >= low_bin) & (peaks <= high_bin)]
    if peaks.size == 0:
        peaks = np.array([low_bin + int(np.argmax(magnitude[low_bin : high_bin + 1]))])

    # Rank candidates using both spectral magnitude and a low-frequency
    # preference. The preference is expressed in natural-log cost units per
    # octave, matching the amplitude cost used by the dynamic-programming
    # tracker below. This also helps weaker low-frequency peaks survive the
    # max-candidate pruning step.
    peak_frequencies = frequencies[peaks]
    frequency_penalty = (
        low_frequency_preference_per_octave
        * np.log2(peak_frequencies / min_freq_hz)
    )
    adjusted_peak_scores = (
        np.log(np.maximum(magnitude[peaks], np.finfo(np.float64).tiny))
        - frequency_penalty
    )
    strongest = peaks[np.argsort(adjusted_peak_scores)[-max_candidates:]]
    strongest = np.sort(strongest)

    log_mag = np.log(np.maximum(magnitude, np.finfo(np.float64).tiny))
    candidate_frequencies: list[float] = []
    candidate_amplitudes: list[float] = []
    candidate_phases: list[float] = []

    for peak in strongest:
        refined_bin = _parabolic_peak(log_mag, int(peak))
        frequency = refined_bin * sample_rate / nfft
        frequency = float(np.clip(frequency, min_freq_hz, max_freq_hz))
        amplitude, phase = _fit_sinusoid(
            frame, offsets, window, sample_rate, frequency
        )
        candidate_frequencies.append(frequency)
        candidate_amplitudes.append(amplitude)
        candidate_phases.append(phase)

    return (
        np.asarray(candidate_frequencies, dtype=np.float64),
        np.asarray(candidate_amplitudes, dtype=np.float64),
        np.asarray(candidate_phases, dtype=np.float64),
    )


def _select_continuous_track(
    frequencies: list[np.ndarray],
    amplitudes: list[np.ndarray],
    smoothness: float,
    low_frequency_preference_per_octave: float,
    min_freq_hz: float,
) -> np.ndarray:
    """Select one continuous peak path, with an optional low-frequency bias.

    Per-frame cost is the negative log relative amplitude plus a penalty that
    increases with frequency. The frequency penalty is measured per octave.
    """
    count = len(frequencies)
    costs: list[np.ndarray] = []
    backpointers: list[np.ndarray] = []

    first_amp = amplitudes[0]
    first_local = -np.log(
        np.maximum(first_amp, 1.0e-15) / max(float(np.max(first_amp)), 1.0e-15)
    ) + low_frequency_preference_per_octave * np.log2(
        frequencies[0] / min_freq_hz
    )
    costs.append(first_local)
    backpointers.append(np.full(first_local.size, -1, dtype=np.int64))

    for frame_index in range(1, count):
        previous_f = frequencies[frame_index - 1]
        current_f = frequencies[frame_index]
        current_amp = amplitudes[frame_index]

        local_cost = -np.log(
            np.maximum(current_amp, 1.0e-15)
            / max(float(np.max(current_amp)), 1.0e-15)
        ) + low_frequency_preference_per_octave * np.log2(
            current_f / min_freq_hz
        )
        octave_distance = np.abs(
            np.log2(current_f[:, None] / previous_f[None, :])
        )
        transition_cost = smoothness * octave_distance
        total_cost = transition_cost + costs[-1][None, :]
        best_previous = np.argmin(total_cost, axis=1)
        costs.append(local_cost + total_cost[np.arange(current_f.size), best_previous])
        backpointers.append(best_previous.astype(np.int64))

    selected = np.empty(count, dtype=np.int64)
    selected[-1] = int(np.argmin(costs[-1]))
    for frame_index in range(count - 1, 0, -1):
        selected[frame_index - 1] = backpointers[frame_index][selected[frame_index]]
    return selected


def estimate_one_sinusoidal_track(
    audio: np.ndarray,
    sample_rate: int,
    frame_centres: np.ndarray,
    *,
    frame_ms: float = SINUSOID_FRAME_MS,
    min_freq_hz: float = MIN_FREQ_HZ,
    max_freq_hz: float | None = MAX_FREQ_HZ,
    fft_oversample: int = FFT_OVERSAMPLE,
    max_candidates: int = MAX_CANDIDATES_PER_FRAME,
    smoothness: float = TRACK_SMOOTHNESS,
    low_frequency_preference_per_octave: float = LOW_FREQUENCY_PREFERENCE_PER_OCTAVE,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Estimate one continuous sinusoidal track at given frame centres.

    Returns frame-wise frequency, amplitude, unwrapped phase and the
    sample-rate excitation. The phase is measured at each frame centre.
    """
    audio = np.asarray(audio, dtype=np.float64)
    frame_centres = np.asarray(frame_centres, dtype=np.float64)
    if audio.ndim != 1 or audio.size == 0:
        raise ValueError("audio must be a non-empty mono signal")
    if frame_centres.ndim != 1 or frame_centres.size == 0:
        raise ValueError("frame_centres must be a non-empty 1-D array")
    if np.any(np.diff(frame_centres) <= 0):
        raise ValueError("frame_centres must be strictly increasing")
    if frame_ms <= 0 or fft_oversample < 1 or max_candidates < 1:
        raise ValueError("frame_ms, fft_oversample and max_candidates must be positive")
    if not np.isfinite(low_frequency_preference_per_octave) or low_frequency_preference_per_octave < 0:
        raise ValueError(
            "low_frequency_preference_per_octave must be finite and non-negative"
        )

    nyquist = sample_rate / 2.0
    if max_freq_hz is None:
        max_freq_hz = nyquist * (1.0 - 1.0e-9)
    else:
        max_freq_hz = min(float(max_freq_hz), nyquist * (1.0 - 1.0e-9))
    if min_freq_hz <= 0 or min_freq_hz >= max_freq_hz:
        raise ValueError("Require 0 < MIN_FREQ_HZ < MAX_FREQ_HZ <= Nyquist")

    frame_length = int(round(sample_rate * frame_ms / 1000.0))
    if frame_length < 8:
        raise ValueError("Sinusoidal analysis frame is too short")
    nfft_target = frame_length * fft_oversample
    nfft = 1 << int(np.ceil(np.log2(nfft_target)))
    window = np.asarray(get_window(WINDOW, frame_length, fftbins=False), dtype=np.float64)

    all_frequencies: list[np.ndarray] = []
    all_amplitudes: list[np.ndarray] = []
    all_phases: list[np.ndarray] = []

    print(f"Estimating one sinusoidal track from {frame_centres.size} frames...")
    for frame_index, centre in enumerate(frame_centres):
        frame, offsets = _extract_frame(audio, float(centre), frame_length)
        candidate_f, candidate_a, candidate_p = _frame_peak_candidates(
            frame,
            offsets,
            window,
            sample_rate,
            nfft,
            float(min_freq_hz),
            float(max_freq_hz),
            max_candidates,
            float(low_frequency_preference_per_octave),
        )
        all_frequencies.append(candidate_f)
        all_amplitudes.append(candidate_a)
        all_phases.append(candidate_p)
        if (frame_index + 1) % 250 == 0:
            print(f"  processed {frame_index + 1}/{frame_centres.size} frames")

    selected = _select_continuous_track(
        all_frequencies,
        all_amplitudes,
        smoothness,
        float(low_frequency_preference_per_octave),
        float(min_freq_hz),
    )
    frame_frequencies = np.asarray(
        [all_frequencies[i][selected[i]] for i in range(len(selected))],
        dtype=np.float64,
    )
    frame_amplitudes = np.asarray(
        [all_amplitudes[i][selected[i]] for i in range(len(selected))],
        dtype=np.float64,
    )
    wrapped_phases = np.asarray(
        [all_phases[i][selected[i]] for i in range(len(selected))],
        dtype=np.float64,
    )

    # Unwrap frame-centre phases using the selected frequency path to choose
    # the correct 2*pi branch. This keeps the generated sinusoid phase-continuous.
    unwrapped_phases = np.empty_like(wrapped_phases)
    unwrapped_phases[0] = wrapped_phases[0]
    for i in range(1, frame_centres.size):
        delta_samples = frame_centres[i] - frame_centres[i - 1]
        expected_phase = unwrapped_phases[i - 1] + (
            2.0 * np.pi
            * 0.5
            * (frame_frequencies[i - 1] + frame_frequencies[i])
            * delta_samples
            / sample_rate
        )
        cycle_count = np.round(
            (expected_phase - wrapped_phases[i]) / (2.0 * np.pi)
        )
        unwrapped_phases[i] = wrapped_phases[i] + 2.0 * np.pi * cycle_count

    # Interpolate amplitudes and phase at the original sample rate. Phase is
    # linearly interpolated between measured frame-centre phases, with end
    # extrapolation using the endpoint frequency estimates.
    sample_positions = np.arange(audio.size, dtype=np.float64)
    sample_amplitudes = np.interp(
        sample_positions,
        frame_centres,
        frame_amplitudes,
        left=float(frame_amplitudes[0]),
        right=float(frame_amplitudes[-1]),
    )
    sample_phases = np.interp(
        sample_positions,
        frame_centres,
        unwrapped_phases,
    )
    before = sample_positions < frame_centres[0]
    after = sample_positions > frame_centres[-1]
    sample_phases[before] = unwrapped_phases[0] + (
        2.0 * np.pi * frame_frequencies[0]
        * (sample_positions[before] - frame_centres[0]) / sample_rate
    )
    sample_phases[after] = unwrapped_phases[-1] + (
        2.0 * np.pi * frame_frequencies[-1]
        * (sample_positions[after] - frame_centres[-1]) / sample_rate
    )

    excitation = sample_amplitudes * np.cos(sample_phases)
    return frame_frequencies, frame_amplitudes, unwrapped_phases, excitation



def make_white_harmonic_excitation(
    audio_length: int,
    sample_rate: int,
    frame_centres: np.ndarray,
    frame_frequencies: np.ndarray,
    frame_amplitudes: np.ndarray,
    frame_phases: np.ndarray,
    *,
    max_harmonics: int | None = MAX_HARMONICS,
    min_subharmonic_freq_hz: float = MIN_SUBHARMONIC_FREQ_HZ,
    normalize_harmonic_rms: bool = NORMALIZE_HARMONIC_RMS,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Generate equal-amplitude harmonics and subharmonics.

    Harmonics are f, 2f, 3f, ... strictly below Nyquist.
    Subharmonics are f/2, f/3, ... but only while their frequency is at least
    min_subharmonic_freq_hz. Their phases are respectively phi/2, phi/3, ...,
    preserving a phase relationship to the estimated track.

    Returns:
        excitation,
        interpolated tracked frequency,
        number of active integer harmonics (including the tracked component),
        number of added subharmonics.
    """
    if audio_length <= 0 or sample_rate <= 0:
        raise ValueError("audio_length and sample_rate must be positive")
    arrays = [
        np.asarray(frame_centres, dtype=np.float64),
        np.asarray(frame_frequencies, dtype=np.float64),
        np.asarray(frame_amplitudes, dtype=np.float64),
        np.asarray(frame_phases, dtype=np.float64),
    ]
    centres, frequencies, amplitudes, phases = arrays
    if any(array.ndim != 1 for array in arrays):
        raise ValueError("Track arrays must all be one-dimensional")
    if len({array.size for array in arrays}) != 1 or centres.size == 0:
        raise ValueError("Track arrays must have equal, non-zero lengths")
    if np.any(np.diff(centres) <= 0):
        raise ValueError("frame_centres must be strictly increasing")
    if not all(np.isfinite(array).all() for array in arrays):
        raise ValueError("Track arrays contain non-finite values")
    if np.any(frequencies <= 0) or np.any(amplitudes < 0):
        raise ValueError("Frequencies must be positive and amplitudes non-negative")
    if max_harmonics is not None and max_harmonics < 1:
        raise ValueError("max_harmonics must be None or a positive integer")
    if not np.isfinite(min_subharmonic_freq_hz) or min_subharmonic_freq_hz <= 0:
        raise ValueError("min_subharmonic_freq_hz must be a positive finite value")

    positions = np.arange(audio_length, dtype=np.float64)
    sample_frequencies = np.interp(
        positions, centres, frequencies,
        left=float(frequencies[0]), right=float(frequencies[-1]),
    )
    sample_amplitudes = np.interp(
        positions, centres, amplitudes,
        left=float(amplitudes[0]), right=float(amplitudes[-1]),
    )
    sample_phases = np.interp(positions, centres, phases)
    before = positions < centres[0]
    after = positions > centres[-1]
    sample_phases[before] = phases[0] + (
        2.0 * np.pi * frequencies[0] * (positions[before] - centres[0]) / sample_rate
    )
    sample_phases[after] = phases[-1] + (
        2.0 * np.pi * frequencies[-1] * (positions[after] - centres[-1]) / sample_rate
    )

    # Integer harmonics, excluding a component exactly at Nyquist.
    nyquist_below = np.nextafter(sample_rate / 2.0, 0.0)
    harmonic_counts = np.floor(nyquist_below / sample_frequencies).astype(np.int64)
    if max_harmonics is not None:
        harmonic_counts = np.minimum(harmonic_counts, int(max_harmonics))
    if np.any(harmonic_counts < 1):
        raise ValueError("Tracked frequency is too high to fit a harmonic below Nyquist")

    # Include f/m for integer m >= 2, stopping before the frequency falls
    # below the configured minimum. floor(f/minimum) gives the largest
    # permitted divisor. When f < 2*minimum, there are no subharmonics.
    max_subharmonic_divisors = np.floor(
        sample_frequencies / min_subharmonic_freq_hz
    ).astype(np.int64)
    max_subharmonic_divisors = np.maximum(max_subharmonic_divisors, 1)
    subharmonic_counts = max_subharmonic_divisors - 1

    excitation = np.zeros(audio_length, dtype=np.float64)

    # Add the tracked component and its integer harmonics.
    for harmonic in range(1, int(np.max(harmonic_counts)) + 1):
        active = harmonic_counts >= harmonic
        excitation[active] += sample_amplitudes[active] * np.cos(
            harmonic * sample_phases[active]
        )

    # Add subharmonics f/2, f/3, ... down to the configured lower limit.
    # Dividing the unwrapped tracked phase by the same integer divisor keeps
    # each subharmonic phase-continuous and phase-related to the tracked tone.
    if np.any(subharmonic_counts > 0):
        largest_divisor = int(np.max(max_subharmonic_divisors))
        for divisor in range(2, largest_divisor + 1):
            active = max_subharmonic_divisors >= divisor
            excitation[active] += sample_amplitudes[active] * np.cos(
                sample_phases[active] / divisor
            )

    if normalize_harmonic_rms:
        total_partials = harmonic_counts + subharmonic_counts
        excitation /= np.sqrt(total_partials.astype(np.float64))

    return excitation, sample_frequencies, harmonic_counts, subharmonic_counts

def save_track_csv(
    path: Path,
    sample_rate: int,
    frame_centres: np.ndarray,
    frequencies: np.ndarray,
    amplitudes: np.ndarray,
    phases: np.ndarray,
) -> None:
    """Save the estimated sinusoidal track parameters at each frame centre."""
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow([
            "frame_index",
            "center_sample",
            "center_time_seconds",
            "frequency_hz",
            "amplitude_peak",
            "phase_radians_unwrapped",
        ])
        for i, (centre, frequency, amplitude, phase) in enumerate(
            zip(frame_centres, frequencies, amplitudes, phases)
        ):
            writer.writerow([
                i,
                f"{centre:.10f}",
                f"{centre / sample_rate:.10f}",
                f"{frequency:.10f}",
                f"{amplitude:.17g}",
                f"{phase:.17g}",
            ])


def play_signal(sd, signal: np.ndarray, sample_rate: int, label: str) -> None:
    """Play a peak-normalized copy without changing the saved waveform."""
    signal = np.asarray(signal, dtype=np.float64)
    if signal.ndim != 1 or not np.isfinite(signal).all():
        raise ValueError(f"{label} must be a finite mono signal")
    peak = float(np.max(np.abs(signal))) if signal.size else 0.0
    if peak <= np.finfo(np.float64).tiny:
        print(f"{label} is silent; skipping playback.")
        return
    playback = signal * (0.95 / peak)
    print(f"Playing {label}...")
    sd.play(playback.astype(np.float32), sample_rate)
    sd.wait()


def main() -> None:
    original_path = prompt_for_original_wav()
    filters_path = original_path.with_name(original_path.stem + "_lpc_filters.csv")
    track_path = original_path.with_name(original_path.stem + "_lpc_sinusoidal_track.csv")
    excitation_path = original_path.with_name(
        original_path.stem + "_lpc_harmonic_subharmonic_excitation.wav"
    )
    reconstruction_path = original_path.with_name(
        original_path.stem + "_lpc_harmonic_subharmonic_reconstruction.wav"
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

    A_frames, frame_centres = load_filter_csv(filters_path)
    print(f"\nInput: {original_path}")
    print(f"Sample rate: {sample_rate} Hz; duration: {audio.size / sample_rate:.3f} s")
    print(f"Loaded {A_frames.shape[0]} LPC filters of order {A_frames.shape[1] - 1}.")
    print(
        f"Sinusoidal analysis: {SINUSOID_FRAME_MS:g} ms frames, "
        f"{MIN_FREQ_HZ:g} Hz to "
        f"{'Nyquist' if MAX_FREQ_HZ is None else f'{MAX_FREQ_HZ:g} Hz'}"
    )
    print(
        "Low-frequency preference: "
        f"{LOW_FREQUENCY_PREFERENCE_PER_OCTAVE:g} cost units per octave"
    )

    frequencies, amplitudes, phases, _single_track = estimate_one_sinusoidal_track(
        audio,
        int(sample_rate),
        frame_centres,
    )
    excitation, sample_frequencies, harmonic_counts, subharmonic_counts = (
        make_white_harmonic_excitation(
            audio.size,
            int(sample_rate),
            frame_centres,
            frequencies,
            amplitudes,
            phases,
        )
    )

    A_samples = interpolate_lpc_coefficient_frames(
        A_frames,
        frame_centres,
        audio.size,
    )
    reconstruction = synthesize_time_varying_lpc(excitation, A_samples)

    save_track_csv(
        track_path,
        int(sample_rate),
        frame_centres,
        frequencies,
        amplitudes,
        phases,
    )
    sf.write(excitation_path, excitation.astype(np.float32), sample_rate, subtype="FLOAT")
    sf.write(
        reconstruction_path,
        reconstruction.astype(np.float32),
        sample_rate,
        subtype="FLOAT",
    )

    print("\nSinusoidal analysis and LPC resynthesis complete.")
    print(
        f"Tracked frequency range: {np.min(frequencies):.1f}–"
        f"{np.max(frequencies):.1f} Hz"
    )
    print(
        "Low-frequency preference: "
        f"{LOW_FREQUENCY_PREFERENCE_PER_OCTAVE:g} cost units per octave"
    )
    print(
        f"Harmonic count range:    {np.min(harmonic_counts)}–"
        f"{np.max(harmonic_counts)} per sample"
    )
    print(
        f"Subharmonic count range: {np.min(subharmonic_counts)}–"
        f"{np.max(subharmonic_counts)} per sample"
    )
    print(
        f"Subharmonic lower limit: {MIN_SUBHARMONIC_FREQ_HZ:g} Hz "
        "(no subharmonics below this frequency)"
    )
    print("Partial distribution:   equal amplitude (flat magnitude per component)")
    print(f"Track parameters:       {track_path}")
    print(f"Harmonic + subharmonic excitation: {excitation_path}")
    print(f"LPC resynthesis:                  {reconstruction_path}")
    print(
        "\nThe excitation contains the tracked component and its integer "
        "harmonics below Nyquist, plus subharmonics f/2, f/3, ... down to "
        f"{MIN_SUBHARMONIC_FREQ_HZ:g} Hz. All active components have equal "
        "amplitude and are phase-related to the tracked sinusoid. The "
        "reconstruction passes this excitation through the time-varying "
        "LPC synthesis filters."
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
    play_signal(sd, excitation, int(sample_rate), "white harmonic + subharmonic excitation")
    play_signal(sd, reconstruction, int(sample_rate), "harmonic + subharmonic excitation through LPC filters")
    print("\nFinished.")


if __name__ == "__main__":
    main()
