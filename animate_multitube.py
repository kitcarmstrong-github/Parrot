#!/usr/bin/env python3
"""Fit, animate, and listen to a time-varying multi-tube model.

The script:
  1. Prompts in the terminal for an LPC filter CSV and an excitation WAV.
  2. Fits a bounded tube-radius profile to every frame's LPC reflection
     coefficients.
  3. Converts the fitted radii back to PARCOR coefficients and then to an
     all-pole synthesis filter.
  4. Filters the supplied excitation through this time-varying tube model.
  5. Saves the fitted radii and reconstructed audio.
  6. Plays the already-rendered reconstruction with an external audio player
     while Matplotlib animates the tube radii independently.

The tube model is the discrete-time lattice/all-pole equivalent of the fitted
junction reflection coefficients. It uses the same PARCOR convention as the
LPC analysis code. The implementation is not a full 3-D acoustic solver with
physical section lengths, losses, and lip-radiation impedance.

Dependencies:
    python -m pip install numpy scipy matplotlib soundfile sounddevice

Run:
    python animate_multitube.py
"""

from __future__ import annotations

import csv
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import lfiltic, lfilter
from scipy.optimize import lsq_linear


# =============================================================================
# USER-EDITABLE MODEL PARAMETERS
# =============================================================================

# Number of tube sections. For an LPC filter of order p, p+1 tubes provide
# one tube junction for each of the p PARCOR coefficients.
N_TUBES = 19

# Per-tube radius bounds in centimetres. These are lists so that each tube can
# have its own bounds. Edit individual entries as required. Both lists must
# contain exactly N_TUBES values.
MIN_RADII_CM = [0.1] * N_TUBES
MAX_RADII_CM = [0.3] * N_TUBES

# How often the synthesis filter is updated while rendering the entire audio
# file offline. This does not control audio playback or animation timing.
FILTER_UPDATE_MS = 5.0

# Display refresh rate for the animation. Audio playback runs in a separate
# operating-system process and is not driven by this animation timer.
ANIMATION_FPS = 30

# The rendered audio file is peak-normalized to this value before saving and
# playback, so it has a convenient listening level without clipping.
PLAYBACK_PEAK = 0.95

# A tiny anchor selects an absolute radius scale because reflection
# coefficients determine area ratios, not absolute tube size.
RADIUS_ANCHOR_WEIGHT = 1.0e-6


# =============================================================================
# INPUT / VALIDATION
# =============================================================================


def prompt_for_file(prompt: str, suffix: str) -> Path:
    """Prompt for a file path in the terminal (no graphical file picker)."""
    while True:
        raw = input(prompt).strip().strip('"').strip("'")
        if not raw:
            print("Please enter a file path.")
            continue
        path = Path(raw).expanduser()
        if not path.is_file():
            print(f"File not found: {path}")
            continue
        if path.suffix.lower() != suffix.lower():
            print(f"The input must be a {suffix} file.")
            continue
        return path.resolve()


def expand_radius_bounds(
    values: list[float] | tuple[float, ...] | np.ndarray,
    n_tubes: int,
    label: str,
) -> np.ndarray:
    """Convert and validate a per-tube radius-bound list."""
    result = np.asarray(values, dtype=np.float64)
    if result.ndim != 1 or result.size != n_tubes:
        raise ValueError(
            f"{label} must contain exactly N_TUBES ({n_tubes}) values; "
            f"it currently contains {result.size if result.ndim == 1 else 'a non-1D array'}."
        )
    if not np.isfinite(result).all() or np.any(result <= 0.0):
        raise ValueError(f"{label} must contain finite, positive radii in cm.")
    return result


def validate_configuration() -> tuple[np.ndarray, np.ndarray]:
    if not isinstance(N_TUBES, int) or N_TUBES < 2:
        raise ValueError("N_TUBES must be an integer >= 2.")
    if FILTER_UPDATE_MS <= 0 or not np.isfinite(FILTER_UPDATE_MS):
        raise ValueError("FILTER_UPDATE_MS must be finite and positive.")
    if not isinstance(ANIMATION_FPS, int) or ANIMATION_FPS < 1:
        raise ValueError("ANIMATION_FPS must be a positive integer.")
    if not (0.0 < PLAYBACK_PEAK <= 1.0):
        raise ValueError("PLAYBACK_PEAK must be in the interval (0, 1].")

    lower = expand_radius_bounds(MIN_RADII_CM, N_TUBES, "MIN_RADII_CM")
    upper = expand_radius_bounds(MAX_RADII_CM, N_TUBES, "MAX_RADII_CM")
    if np.any(upper <= lower):
        bad = np.flatnonzero(upper <= lower) + 1
        raise ValueError(
            "Each maximum radius must exceed its minimum radius. "
            f"Invalid tube number(s): {bad.tolist()}"
        )
    return lower, upper


def read_lpc_csv(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Read centre times and a0...ap filter coefficients from the LPC CSV."""
    with path.open("r", newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        if not reader.fieldnames:
            raise ValueError("The CSV has no header row.")

        normalized = {name.strip(): name for name in reader.fieldnames}
        coefficient_columns: list[tuple[int, str]] = []
        for clean_name, original_name in normalized.items():
            match = re.fullmatch(r"a(\d+)", clean_name)
            if match:
                coefficient_columns.append((int(match.group(1)), original_name))
        coefficient_columns.sort(key=lambda item: item[0])

        indices = [index for index, _ in coefficient_columns]
        if not coefficient_columns or indices != list(range(len(indices))):
            raise ValueError(
                "The CSV must contain consecutive LPC columns a0, a1, ..., ap."
            )
        if "center_time_seconds" not in normalized:
            raise ValueError(
                "The CSV must contain center_time_seconds. Please generate it "
                "with the current analyze_lpc.py programme."
            )

        time_column = normalized["center_time_seconds"]
        filters: list[list[float]] = []
        frame_times: list[float] = []
        for row in reader:
            frame_times.append(float(row[time_column]))
            filters.append([float(row[col]) for _, col in coefficient_columns])

    A_frames = np.asarray(filters, dtype=np.float64)
    times = np.asarray(frame_times, dtype=np.float64)
    if A_frames.ndim != 2 or A_frames.shape[0] == 0:
        raise ValueError("The CSV does not contain any filter frames.")
    if not np.isfinite(A_frames).all() or not np.isfinite(times).all():
        raise ValueError("The CSV contains NaN or infinite values.")
    if not np.allclose(A_frames[:, 0], 1.0, rtol=1e-6, atol=1e-8):
        raise ValueError("Expected normalized LPC filters with a0 = 1 in every frame.")
    if times.size > 1 and np.any(np.diff(times) <= 0.0):
        raise ValueError("Frame centre times must be strictly increasing.")
    return A_frames, times


def read_excitation_wav(path: Path) -> tuple[np.ndarray, int]:
    """Read an excitation WAV, converting stereo to mono if necessary."""
    audio, sample_rate = sf.read(path, dtype="float64", always_2d=False)
    if audio.ndim == 2:
        print(f"Excitation has {audio.shape[1]} channels; downmixing to mono.")
        audio = np.mean(audio, axis=1)
    elif audio.ndim != 1:
        raise ValueError(f"Unsupported excitation audio shape: {audio.shape}")
    if audio.size == 0:
        raise ValueError("The excitation WAV is empty.")
    if not np.isfinite(audio).all():
        raise ValueError("The excitation WAV contains NaN or infinite samples.")
    return np.asarray(audio, dtype=np.float64), int(sample_rate)


# =============================================================================
# LPC <-> REFLECTION COEFFICIENT CONVERSION
# =============================================================================


def lpc_to_reflection_coefficients(a: np.ndarray) -> tuple[np.ndarray, int]:
    """Convert [1, a1, ..., ap] to PARCOR coefficients by step-down recursion."""
    a = np.asarray(a, dtype=np.float64)
    if a.ndim != 1 or a.size < 2:
        raise ValueError("Each LPC filter must contain a0 and at least a1.")
    if not np.isfinite(a).all() or abs(a[0]) < 1.0e-15:
        raise ValueError("Invalid LPC coefficient row.")

    work = a / a[0]
    order = work.size - 1
    reflection = np.empty(order, dtype=np.float64)
    clipped = 0
    safe_limit = 1.0 - 1.0e-8

    for m in range(order, 0, -1):
        k = float(work[m])
        if abs(k) >= safe_limit:
            k = float(np.clip(k, -safe_limit, safe_limit))
            clipped += 1
        reflection[m - 1] = k
        denominator = 1.0 - k * k
        if denominator <= 0.0 or not np.isfinite(denominator):
            raise ValueError("Could not step down an unstable LPC filter.")
        if m > 1:
            previous = (
                work[1:m] - k * work[m - 1 : 0 : -1]
            ) / denominator
            work = np.concatenate(([1.0], previous))
    return reflection, clipped


def reflection_coefficients_to_lpc(reflection: np.ndarray) -> np.ndarray:
    """Inverse step-up recursion: PARCOR coefficients -> LPC polynomial."""
    reflection = np.asarray(reflection, dtype=np.float64)
    a = np.array([1.0], dtype=np.float64)
    for k in reflection:
        if not np.isfinite(k) or abs(k) >= 1.0:
            raise ValueError("All PARCOR coefficients must be finite and have |k| < 1.")
        old = a
        order = old.size
        new = np.empty(order + 1, dtype=np.float64)
        new[0] = 1.0
        new[-1] = k
        if order > 1:
            new[1:-1] = old[1:] + k * old[-1:0:-1]
        a = new
    return a


def resample_reflections(reflection: np.ndarray, n_junctions: int) -> np.ndarray:
    """Interpolate a PARCOR sequence to the requested number of tube junctions."""
    if n_junctions < 1:
        raise ValueError("A tube model needs at least two tubes.")
    if reflection.size == n_junctions:
        return reflection.copy()
    source_positions = np.linspace(0.0, 1.0, reflection.size)
    target_positions = np.linspace(0.0, 1.0, n_junctions)
    return np.interp(target_positions, source_positions, reflection)


# =============================================================================
# FIT LPC REFLECTIONS WITH BOUNDED TUBE RADII
# =============================================================================


def fit_one_frame(
    target_reflection: np.ndarray,
    min_radius: np.ndarray,
    max_radius: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Fit tube radii by bounded least squares in log-radius coordinates."""
    n_tubes = min_radius.size
    if target_reflection.size != n_tubes - 1:
        raise ValueError("Target reflection count does not match tube count.")

    k = np.clip(target_reflection, -1.0 + 1.0e-8, 1.0 - 1.0e-8)
    target_log_differences = np.arctanh(k)

    difference_matrix = np.zeros((n_tubes - 1, n_tubes), dtype=np.float64)
    for i in range(n_tubes - 1):
        difference_matrix[i, i] = 1.0
        difference_matrix[i, i + 1] = -1.0

    log_min = np.log(min_radius)
    log_max = np.log(max_radius)
    log_mid = 0.5 * (log_min + log_max)
    anchor = np.sqrt(RADIUS_ANCHOR_WEIGHT)
    augmented_matrix = np.vstack(
        (difference_matrix, anchor * np.eye(n_tubes, dtype=np.float64))
    )
    augmented_target = np.concatenate((target_log_differences, anchor * log_mid))

    solution = lsq_linear(
        augmented_matrix,
        augmented_target,
        bounds=(log_min, log_max),
        method="trf",
        tol=1.0e-10,
        max_iter=200,
    )
    if not solution.success:
        raise RuntimeError(f"Tube-radius fit did not converge: {solution.message}")

    log_radii = solution.x
    radii = np.exp(log_radii)
    fitted_reflection = np.tanh(log_radii[:-1] - log_radii[1:])
    return radii, fitted_reflection


def fit_all_frames(
    A_frames: np.ndarray,
    n_tubes: int,
    min_radius: np.ndarray,
    max_radius: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Fit a tube-radius profile for every LPC frame."""
    n_frames = A_frames.shape[0]
    n_junctions = n_tubes - 1
    radii = np.empty((n_frames, n_tubes), dtype=np.float64)
    target_all = np.empty((n_frames, n_junctions), dtype=np.float64)
    clipped_count = 0

    for frame_index, a in enumerate(A_frames):
        reflection, clipped = lpc_to_reflection_coefficients(a)
        clipped_count += clipped
        target = resample_reflections(reflection, n_junctions)
        radii[frame_index], _ = fit_one_frame(target, min_radius, max_radius)
        target_all[frame_index] = target
        if (frame_index + 1) % 250 == 0 or frame_index + 1 == n_frames:
            print(f"Fitted frame {frame_index + 1}/{n_frames}", end="\r", flush=True)
    print()
    return radii, target_all, clipped_count


def save_radius_csv(
    path: Path,
    frame_times: np.ndarray,
    radii: np.ndarray,
    min_radius: np.ndarray,
    max_radius: np.ndarray,
) -> None:
    """Save fitted radii and a separate file containing their bounds."""
    header = ["frame_index", "time_seconds"] + [
        f"tube_{i + 1}_radius_cm" for i in range(radii.shape[1])
    ]
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        for i, (t, row) in enumerate(zip(frame_times, radii)):
            writer.writerow([i, f"{t:.10f}", *[f"{v:.10f}" for v in row]])

    bounds_path = path.with_name(path.stem + "_bounds.txt")
    with bounds_path.open("w", encoding="utf-8") as f:
        f.write("Tube radius bounds (cm)\n")
        for i, (lo, hi) in enumerate(zip(min_radius, max_radius), start=1):
            f.write(f"Tube {i}: {lo:g} to {hi:g} cm\n")


# =============================================================================
# TIME-VARYING MULTI-TUBE SYNTHESIS
# =============================================================================


def synthesize_through_tubes(
    excitation: np.ndarray,
    sample_rate: int,
    frame_times: np.ndarray,
    radii: np.ndarray,
) -> np.ndarray:
    """Filter excitation through the time-varying tube model.

    At each short synthesis block, the radii are interpolated in log space.
    The junction reflections are k_i = tanh(log(r_i) - log(r_(i+1))).
    The inverse Levinson step-up recursion converts these PARCOR values into
    the all-pole denominator A(z), and the block is filtered by 1/A(z).

    State is reconstructed from the preceding output samples at every block
    boundary. This makes the time-varying direct-form recursion exact for the
    chosen piecewise-constant coefficient trajectory, without resetting the
    filter memory when the tube radii change.
    """
    excitation = np.asarray(excitation, dtype=np.float64)
    if excitation.ndim != 1:
        raise ValueError("Excitation must be mono.")
    if radii.ndim != 2 or radii.shape[0] != frame_times.size:
        raise ValueError("Radius trajectory and frame times do not match.")
    if radii.shape[1] != N_TUBES:
        raise ValueError("Radius trajectory has an unexpected tube count.")
    if np.any(radii <= 0.0) or not np.isfinite(radii).all():
        raise ValueError("Tube radii must be finite and positive.")

    order = N_TUBES - 1
    block_size = max(1, int(round(sample_rate * FILTER_UPDATE_MS / 1000.0)))
    log_radii = np.log(radii)
    output = np.zeros_like(excitation)
    numerator = np.array([1.0], dtype=np.float64)

    n_samples = excitation.size
    for start in range(0, n_samples, block_size):
        end = min(start + block_size, n_samples)
        block_length = end - start
        block_time = (start + 0.5 * (block_length - 1)) / sample_rate

        current_log_radii = np.array(
            [np.interp(block_time, frame_times, log_radii[:, tube])
             for tube in range(N_TUBES)],
            dtype=np.float64,
        )
        junction_reflections = np.tanh(
            current_log_radii[:-1] - current_log_radii[1:]
        )
        a = reflection_coefficients_to_lpc(junction_reflections)

        # `lfiltic` seeds scipy's direct-form filter from the p most recent
        # outputs, so a coefficient update does not discard the tube state.
        history_start = max(0, start - order)
        previous_outputs = output[history_start:start][::-1]
        zi = lfiltic(numerator, a, y=previous_outputs)
        output[start:end], _ = lfilter(
            numerator,
            a,
            excitation[start:end],
            zi=zi,
        )

        if end == n_samples or (end // block_size) % 100 == 0:
            print(
                f"Filtered {end}/{n_samples} samples",
                end="\r",
                flush=True,
            )
    print()
    return output


# =============================================================================
# 2D TUBE ANIMATION + INDEPENDENT AUDIO-FILE PLAYBACK
# =============================================================================


def make_polygon_vertices(radii: np.ndarray) -> np.ndarray:
    """Create a side-view outline of connected tube sections."""
    top: list[tuple[float, float]] = []
    bottom: list[tuple[float, float]] = []
    for i, radius in enumerate(radii):
        top.extend(((float(i), float(radius)), (float(i + 1), float(radius))))
    for i in range(len(radii) - 1, -1, -1):
        radius = float(radii[i])
        bottom.extend(((float(i + 1), -radius), (float(i), -radius)))
    vertices = top + bottom
    vertices.append(vertices[0])
    return np.asarray(vertices, dtype=np.float64)


def start_external_audio_player(audio_path: Path) -> subprocess.Popen | None:
    """Start a separate OS audio player, keeping playback out of Matplotlib.

    macOS uses its built-in `afplay`. Other systems use `ffplay` when present.
    Returning None means that neither external player was found.
    """
    afplay = shutil.which("afplay")
    if afplay:
        return subprocess.Popen(
            [afplay, str(audio_path)],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )

    ffplay = shutil.which("ffplay")
    if ffplay:
        return subprocess.Popen(
            [ffplay, "-nodisp", "-autoexit", "-loglevel", "error", str(audio_path)],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )

    return None


def animate_tubes_with_audio(
    frame_times: np.ndarray,
    radii: np.ndarray,
    max_radius: np.ndarray,
    reconstruction_path: Path,
    sample_rate: int,
    title: str,
) -> None:
    """Play a completed WAV file independently while animating tube radii.

    Audio is delegated to an external media-player process (afplay on macOS,
    ffplay elsewhere when available). Matplotlib only updates the drawing; it
    never generates, filters, or streams audio. If no external player exists,
    sounddevice is used as a fallback.
    """
    try:
        import matplotlib.pyplot as plt
        from matplotlib.animation import FuncAnimation
    except ImportError as exc:
        raise SystemExit(
            "Animation requires matplotlib. Install it with: "
            "python -m pip install matplotlib"
        ) from exc

    duration = sf.info(reconstruction_path).duration
    n_tubes = radii.shape[1]
    log_radii = np.log(radii)

    fig, ax = plt.subplots(figsize=(max(9.0, min(16.0, n_tubes * 0.75)), 5.8))
    manager = fig.canvas.manager
    if hasattr(manager, "set_window_title"):
        manager.set_window_title("Time-varying multi-tube model")

    ax.set_xlim(0.0, float(n_tubes))
    y_limit = float(np.max(max_radius)) * 1.18
    ax.set_ylim(-y_limit, y_limit)
    ax.set_xticks(np.arange(n_tubes) + 0.5)
    ax.set_xticklabels([str(i + 1) for i in range(n_tubes)])
    ax.set_xlabel("Tube section (glottis → lips; schematic)")
    ax.set_ylabel("Radius (cm)")
    ax.grid(axis="y", alpha=0.25)
    ax.axhline(0.0, color="0.35", linewidth=0.8, linestyle="--")
    ax.set_title(title)

    tube_patch = plt.Polygon(
        make_polygon_vertices(radii[0]),
        closed=True,
        facecolor="#8ecae6",
        edgecolor="#16425b",
        linewidth=1.8,
        alpha=0.85,
    )
    ax.add_patch(tube_patch)
    for x in range(1, n_tubes):
        ax.axvline(x, color="0.55", linewidth=0.65, alpha=0.55)

    radius_text = ax.text(
        0.5, 0.96, "", transform=ax.transAxes,
        ha="center", va="top", fontsize=9, family="monospace",
    )
    time_text = ax.text(
        0.02, 0.04, "", transform=ax.transAxes,
        ha="left", va="bottom", fontsize=10,
        bbox={"boxstyle": "round,pad=0.3", "facecolor": "white", "alpha": 0.8},
    )

    def update_at_time(t: float) -> tuple[object, ...]:
        current_log = np.array(
            [np.interp(t, frame_times, log_radii[:, tube])
             for tube in range(n_tubes)],
            dtype=np.float64,
        )
        current = np.exp(current_log)
        tube_patch.set_xy(make_polygon_vertices(current))
        radius_text.set_text(
            "Radii (cm): " + "  ".join(f"{value:.2f}" for value in current)
        )
        time_text.set_text(f"t = {t:.3f} s    audio duration = {duration:.3f} s")
        return tube_patch, radius_text, time_text

    # Show the window before starting playback, so window initialization does
    # not delay or interrupt the audio stream.
    plt.show(block=False)
    plt.pause(0.20)
    if not plt.fignum_exists(fig.number):
        return

    player = start_external_audio_player(reconstruction_path)
    sounddevice_fallback = False
    if player is None:
        try:
            import sounddevice as sd
            audio_data, file_sample_rate = sf.read(
                reconstruction_path, dtype="float32", always_2d=False
            )
            if audio_data.ndim == 2:
                audio_data = np.mean(audio_data, axis=1)
            sd.play(audio_data, samplerate=file_sample_rate, blocking=False)
            sounddevice_fallback = True
            print(
                "No external player (afplay/ffplay) found; using sounddevice fallback."
            )
        except Exception as exc:
            plt.close(fig)
            raise RuntimeError(
                "Could not start audio playback. On macOS, afplay should be "
                f"available. Fallback error: {exc}"
            ) from exc
    else:
        player_name = "afplay" if shutil.which("afplay") else "ffplay"
        print(f"Playing completed reconstruction with {player_name}.")

    start_clock = time.perf_counter()
    timer_interval_ms = max(1, int(round(1000.0 / ANIMATION_FPS)))

    def animate(_frame: int) -> tuple[object, ...]:
        elapsed = time.perf_counter() - start_clock
        current_time = min(max(elapsed, 0.0), duration)
        artists = update_at_time(current_time)

        # Stop requesting animation frames once playback has finished. The
        # final geometry remains visible until the user closes the window.
        player_finished = player is not None and player.poll() is not None
        if elapsed >= duration or player_finished:
            update_at_time(duration)
            animation.event_source.stop()
        return artists

    def on_close(_event: object) -> None:
        if player is not None and player.poll() is None:
            player.terminate()
            try:
                player.wait(timeout=2.0)
            except subprocess.TimeoutExpired:
                player.kill()
        if sounddevice_fallback:
            try:
                import sounddevice as sd
                sd.stop()
            except Exception:
                pass

    fig.canvas.mpl_connect("close_event", on_close)
    update_at_time(0.0)
    animation = FuncAnimation(
        fig,
        animate,
        interval=timer_interval_ms,
        blit=False,
        repeat=False,
        cache_frame_data=False,
    )

    print("Audio playback and tube animation are running independently.")
    print("Close the animation window to stop the programme.")
    try:
        plt.show(block=True)
    finally:
        if player is not None and player.poll() is None:
            player.terminate()
            try:
                player.wait(timeout=2.0)
            except subprocess.TimeoutExpired:
                player.kill()
        if sounddevice_fallback:
            try:
                import sounddevice as sd
                sd.stop()
            except Exception:
                pass
        if plt.fignum_exists(fig.number):
            plt.close(fig)


# =============================================================================
# MAIN
# =============================================================================


def main() -> None:
    min_radius, max_radius = validate_configuration()

    print("Time-varying multi-tube model")
    print(f"Configured tube sections: {N_TUBES}")
    print(f"Filter update interval: {FILTER_UPDATE_MS:g} ms")
    print(f"Animation refresh: {ANIMATION_FPS} fps")
    print("\nEdit the model parameters at the top of animate_multitube.py.\n")

    csv_path = prompt_for_file("Enter the path to the LPC filters CSV file: ", ".csv")
    excitation_path = prompt_for_file("Enter the path to the excitation WAV file: ", ".wav")

    try:
        A_frames, frame_times = read_lpc_csv(csv_path)
        excitation, sample_rate = read_excitation_wav(excitation_path)
    except Exception as exc:
        raise SystemExit(f"Could not load inputs: {exc}") from exc

    lpc_order = A_frames.shape[1] - 1
    print(f"\nLoaded {A_frames.shape[0]} LPC frames, order {lpc_order}.")
    print(
        f"Loaded excitation: {excitation_path.name}, {sample_rate} Hz, "
        f"{excitation.size / sample_rate:.3f} seconds."
    )
    if N_TUBES - 1 != lpc_order:
        print(
            f"The {N_TUBES}-tube model has {N_TUBES - 1} junctions, while "
            f"the LPC has {lpc_order} PARCOR coefficients. The reflection "
            "sequence will be interpolated to match the tube count."
        )

    radii, target_reflections, clipped_count = fit_all_frames(
        A_frames, N_TUBES, min_radius, max_radius
    )
    fitted_reflections = np.tanh(np.log(radii[:, :-1]) - np.log(radii[:, 1:]))
    reflection_error = fitted_reflections - target_reflections
    rmse = float(np.sqrt(np.mean(reflection_error**2)))
    max_abs_error = float(np.max(np.abs(reflection_error)))

    print("\nFiltering excitation through the time-varying tube model...")
    reconstruction = synthesize_through_tubes(
        excitation,
        sample_rate,
        frame_times,
        radii,
    )

    base_name = csv_path.stem
    if base_name.endswith("_lpc_filters"):
        base_name = base_name[:-len("_lpc_filters")]
    radii_path = csv_path.with_name(base_name + "_multitube_radii.csv")
    save_radius_csv(radii_path, frame_times, radii, min_radius, max_radius)

    reconstruction_path = excitation_path.with_name(
        excitation_path.stem + "_multitube_reconstruction.wav"
    )
    playback_audio = reconstruction.copy()
    playback_peak = float(np.max(np.abs(playback_audio))) if playback_audio.size else 0.0
    if playback_peak > 0.0:
        playback_audio *= PLAYBACK_PEAK / playback_peak
    sf.write(
        reconstruction_path,
        playback_audio,
        sample_rate,
        subtype="PCM_24",
    )

    print("\nMulti-tube model complete.")
    print(f"Tube sections: {N_TUBES}")
    print(f"Junctions: {N_TUBES - 1}")
    print(f"Mean PARCOR/reflection-coefficient RMSE: {rmse:.6g}")
    print(f"Maximum absolute reflection-coefficient error: {max_abs_error:.6g}")
    if clipped_count:
        print(
            f"Warning: clipped {clipped_count} near-unit/unstable PARCOR values "
            "during LPC-to-reflection conversion."
        )
    print(f"Tube radii saved to: {radii_path}")
    print(f"Tube bounds saved to: {radii_path.with_name(radii_path.stem + '_bounds.txt')}")
    print(f"Reconstruction saved to: {reconstruction_path}")

    animate_tubes_with_audio(
        frame_times,
        radii,
        max_radius,
        reconstruction_path,
        sample_rate,
        title=f"Time-varying multi-tube model: {excitation_path.name}",
    )


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nCancelled by user.")
        sys.exit(130)
