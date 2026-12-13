#!/usr/bin/env python3
"""Run frame-based LPC analysis on a WAV file entered in the terminal.

Outputs, beside the input WAV:
    <name>_lpc_filters.csv      one LPC filter per frame
    <name>_lpc_excitation.wav   continuous overlap-added prediction residual

Run:
    python analyze_lpc.py
"""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
import soundfile as sf

from lpc_analysis import analyze_lpc, combine_excitation


# Analysis settings. Change these constants to experiment.
FRAME_MS = 40.0
HOP_MS = 10.0
LPC_ORDER: int | None = None  # None -> round(2 + sample_rate / 1000)
PREEMPHASIS = 0.0             # Disabled: residual corresponds to original audio.


def prompt_for_wav() -> Path:
    """Ask for a WAV path in the terminal (no file-picker dialog)."""
    while True:
        entered = input("Enter the path to the input WAV file: ").strip().strip('"').strip("'")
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


def save_filter_csv(result, output_path: Path) -> None:
    """Save one row per frame, including timing and a0...a_order."""
    coefficient_names = [f"a{k}" for k in range(result.order + 1)]
    header = [
        "frame_index",
        "start_sample",
        "center_sample",
        "start_time_seconds",
        "center_time_seconds",
        "prediction_error_power",
        *coefficient_names,
    ]

    with output_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        for i in range(result.A.shape[0]):
            start = int(result.frame_starts[i])
            center = float(result.frame_centers[i])
            writer.writerow([
                i,
                start,
                f"{center:.10f}",
                f"{start / result.sample_rate:.10f}",
                f"{center / result.sample_rate:.10f}",
                f"{result.prediction_error_power[i]:.17g}",
                *[f"{value:.17g}" for value in result.A[i]],
            ])


def main() -> None:
    input_path = prompt_for_wav()
    audio, sample_rate = sf.read(input_path, dtype="float64", always_2d=False)

    if audio.ndim == 2:
        print(
            f"Input has {audio.shape[1]} channels; downmixing to mono by averaging."
        )
        audio = np.mean(audio, axis=1)
    elif audio.ndim != 1:
        raise SystemExit(f"Unsupported audio shape: {audio.shape}")

    print(f"\nInput: {input_path}")
    print(f"Sample rate: {sample_rate} Hz")
    print(f"Duration: {audio.size / sample_rate:.3f} seconds")
    print(
        f"Analysing with {FRAME_MS:g} ms frames, {HOP_MS:g} ms hop, "
        f"LPC order {'automatic' if LPC_ORDER is None else LPC_ORDER}..."
    )

    result = analyze_lpc(
        audio,
        int(sample_rate),
        frame_ms=FRAME_MS,
        hop_ms=HOP_MS,
        order=LPC_ORDER,
        preemphasis=PREEMPHASIS,
    )
    excitation = combine_excitation(result)

    filters_path = input_path.with_name(input_path.stem + "_lpc_filters.csv")
    excitation_path = input_path.with_name(input_path.stem + "_lpc_excitation.wav")

    save_filter_csv(result, filters_path)
    # FLOAT WAV preserves the residual's dynamic range without PCM clipping.
    sf.write(excitation_path, excitation.astype(np.float32), sample_rate, subtype="FLOAT")

    print("\nAnalysis complete.")
    print(f"Number of frames: {result.A.shape[0]}")
    print(f"LPC order: {result.order} ({result.order + 1} coefficients per frame)")
    print(f"Filter coefficients saved to: {filters_path}")
    print(f"Excitation saved to:          {excitation_path}")
    print("\nNext, run: python play_lpc.py")


if __name__ == "__main__":
    main()
