#!/usr/bin/env python3
"""Load LPC analysis outputs, synthesize, save, and play the signals.

The program asks for the ORIGINAL WAV path. It then looks beside that file
for the matching <name>_lpc_filters.csv and <name>_lpc_excitation.wav files.
It saves <name>_lpc_reconstruction.wav and plays the excitation followed by
the LPC-filtered reconstruction.

Run:
    python play_lpc.py
"""

from __future__ import annotations

import csv
import re
from pathlib import Path

import numpy as np
import soundfile as sf

from lpc_analysis import (
    interpolate_lpc_coefficient_frames,
    synthesize_time_varying_lpc,
)


def prompt_for_original_wav() -> Path:
    """Ask for the original WAV path in the terminal."""
    while True:
        entered = input("Enter the path to the ORIGINAL WAV file: ").strip().strip('"').strip("'")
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
    """Load frame centres and ordered LPC coefficient rows from the CSV."""
    with path.open("r", newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        if not reader.fieldnames:
            raise ValueError(f"No CSV header found in {path}")

        coefficient_columns = []
        for name in reader.fieldnames:
            match = re.fullmatch(r"a(\d+)", name.strip())
            if match:
                coefficient_columns.append((int(match.group(1)), name))
        coefficient_columns.sort(key=lambda item: item[0])

        indices = [index for index, _ in coefficient_columns]
        if not coefficient_columns or indices != list(range(len(indices))):
            raise ValueError("CSV must contain consecutive coefficient columns a0, a1, ..., ap")
        if "center_sample" not in reader.fieldnames:
            raise ValueError("CSV is missing the center_sample column")

        centers = []
        filters = []
        for row in reader:
            centers.append(float(row["center_sample"]))
            filters.append([float(row[column]) for _, column in coefficient_columns])

    A_frames = np.asarray(filters, dtype=np.float64)
    frame_centers = np.asarray(centers, dtype=np.float64)
    if A_frames.ndim != 2 or A_frames.shape[0] == 0:
        raise ValueError("CSV contains no LPC filter frames")
    if not np.isfinite(A_frames).all() or not np.isfinite(frame_centers).all():
        raise ValueError("CSV contains non-finite values")
    return A_frames, frame_centers


def play_signal(sd, signal: np.ndarray, sample_rate: int, label: str) -> None:
    """Play a peak-normalized copy without modifying the saved signal."""
    signal = np.asarray(signal, dtype=np.float64)
    if signal.ndim != 1 or not np.isfinite(signal).all():
        raise ValueError(f"{label} must be a finite mono signal")

    peak = float(np.max(np.abs(signal))) if signal.size else 0.0
    if peak == 0.0:
        print(f"{label} is silent; skipping playback.")
        return

    playback = signal * (0.95 / peak)
    print(f"Playing {label}...")
    sd.play(playback.astype(np.float32), sample_rate)
    sd.wait()


def main() -> None:
    original_path = prompt_for_original_wav()
    filters_path = original_path.with_name(original_path.stem + "_lpc_filters.csv")
    excitation_path = original_path.with_name(original_path.stem + "_lpc_excitation.wav")
    reconstruction_path = original_path.with_name(original_path.stem + "_lpc_reconstruction.wav")

    missing = [p for p in (filters_path, excitation_path) if not p.is_file()]
    if missing:
        details = "\n".join(f"  {p}" for p in missing)
        raise SystemExit(
            "Required analysis output(s) not found:\n" + details +
            "\nRun python analyze_lpc.py first."
        )

    excitation, sample_rate = sf.read(excitation_path, dtype="float64", always_2d=False)
    if excitation.ndim == 2:
        if excitation.shape[1] != 1:
            raise SystemExit("The excitation WAV must be mono.")
        excitation = excitation[:, 0]
    if excitation.ndim != 1:
        raise SystemExit(f"Unsupported excitation shape: {excitation.shape}")

    A_frames, frame_centers = load_filter_csv(filters_path)
    if not np.allclose(A_frames[:, 0], 1.0, rtol=1e-7, atol=1e-10):
        raise SystemExit("The filter CSV has unexpected a0 values; expected a0 = 1.")

    print(f"\nLoaded {A_frames.shape[0]} LPC filters of order {A_frames.shape[1] - 1}.")
    print(f"Excitation: {excitation_path}")

    A_samples = interpolate_lpc_coefficient_frames(
        A_frames,
        frame_centers,
        excitation.size,
    )
    reconstruction = synthesize_time_varying_lpc(excitation, A_samples)

    # Save reconstruction as floating-point WAV, preserving the calculated samples.
    sf.write(
        reconstruction_path,
        reconstruction.astype(np.float32),
        sample_rate,
        subtype="FLOAT",
    )
    print(f"Reconstruction saved to: {reconstruction_path}")

    # Compare with original audio when it is available and has the same length/rate.
    original, original_rate = sf.read(original_path, dtype="float64", always_2d=False)
    if original.ndim == 2:
        original = np.mean(original, axis=1)
    if original.ndim == 1 and original_rate == sample_rate:
        n = min(original.size, reconstruction.size)
        signal_power = float(np.sum(original[:n] ** 2))
        error_power = float(np.sum((original[:n] - reconstruction[:n]) ** 2))
        if error_power == 0.0:
            print("Reconstruction SNR: infinite (zero numerical error)")
        elif signal_power > 0.0:
            snr = 10.0 * np.log10(signal_power / error_power)
            print(f"Reconstruction SNR: {snr:.2f} dB (approximate)")

    try:
        import sounddevice as sd
    except ImportError as exc:
        raise SystemExit(
            "Reconstruction was saved, but playback requires sounddevice. "
            "Install it with: python -m pip install sounddevice"
        ) from exc

    print("\nEach signal is peak-normalized independently for listening.")
    print("Press Ctrl+C to stop playback.")
    play_signal(sd, excitation, int(sample_rate), "LPC excitation / residual")
    play_signal(sd, reconstruction, int(sample_rate), "LPC-filtered reconstruction")
    print("\nFinished.")


if __name__ == "__main__":
    main()
