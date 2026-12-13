"""Frame-based LPC analysis using autocorrelation and Levinson-Durbin.

For each frame, this module estimates an all-pole LPC synthesis filter

    H(z) = 1 / A(z),   A(z) = 1 + a[1] z^-1 + ... + a[p] z^-p

and computes the prediction residual (excitation)

    e[n] = A(z) x[n] = x[n] + sum(a[k] * x[n-k], k=1..p).

Frames overlap, but each row of A and E belongs to one frame and uses that
frame's own filter. E is computed on the original, unwindowed analysis signal;
the window is used only to estimate the LPC coefficients.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Union

import numpy as np
from numpy.typing import NDArray
from scipy.signal import get_window, lfilter

FloatArray = NDArray[np.float64]
WindowSpec = Union[str, tuple, FloatArray]


@dataclass
class LPCResult:
    """Results of frame-based LPC analysis.

    Attributes
    ----------
    A:
        LPC analysis-filter coefficients, shape (n_frames, order + 1).
        The first coefficient in every row is 1.0.
    E:
        Prediction residuals, shape (n_frames, frame_length). The final
        frame is zero-padded in E beyond its valid_length.
    frame_starts:
        Starting sample index of every frame in the original signal.
    frame_centers:
        Frame centre positions, in samples (may be fractional).
    valid_lengths:
        Number of real input samples in each frame (less than frame_length
        only for the final frame, if it extends past the end of the signal).
    prediction_error_power:
        Final prediction-error power from Levinson-Durbin for each frame.
    sample_rate, frame_length, hop_length, order, preemphasis:
        Analysis settings.
    """

    A: FloatArray
    E: FloatArray
    frame_starts: NDArray[np.int64]
    frame_centers: FloatArray
    valid_lengths: NDArray[np.int64]
    prediction_error_power: FloatArray
    sample_rate: int
    frame_length: int
    hop_length: int
    order: int
    preemphasis: float


def levinson_durbin(
    autocorrelation: FloatArray,
    order: int,
    reflection_limit: float = 0.9999,
) -> tuple[FloatArray, float]:
    """Solve the autocorrelation LPC equations with Levinson-Durbin.

    Returns A=[1, a1, ..., ap] and the final prediction-error power.
    The sign convention is e[n] = x[n] + sum(a[k] * x[n-k]).
    """
    r = np.asarray(autocorrelation, dtype=np.float64)
    if r.ndim != 1 or r.size < order + 1:
        raise ValueError("autocorrelation must contain at least order + 1 values")
    if order < 1:
        raise ValueError("order must be at least 1")
    if not np.all(np.isfinite(r[: order + 1])):
        raise ValueError("autocorrelation contains non-finite values")

    a = np.zeros(order + 1, dtype=np.float64)
    a[0] = 1.0
    err = float(r[0])
    if err <= np.finfo(np.float64).tiny:
        return a, 0.0

    for i in range(1, order + 1):
        if err <= np.finfo(np.float64).eps * max(float(r[0]), 1.0e-300):
            break

        acc = float(r[i] + np.dot(a[1:i], r[i - 1 : 0 : -1]))
        reflection = -acc / err
        # Round-off or near-singular frames can otherwise produce an
        # unstable all-pole filter. Clipping keeps |reflection| < 1.
        reflection = float(np.clip(reflection, -reflection_limit, reflection_limit))

        old_a = a.copy()
        a[i] = reflection
        for j in range(1, i):
            a[j] = old_a[j] + reflection * old_a[i - j]

        err *= 1.0 - reflection * reflection
        err = max(err, 0.0)

    return a, err


def _autocorrelation(frame: FloatArray, order: int) -> FloatArray:
    """Biased, non-negative-lag autocorrelation for one windowed frame."""
    n = frame.size
    r = np.empty(order + 1, dtype=np.float64)
    for lag in range(order + 1):
        r[lag] = np.dot(frame[: n - lag], frame[lag:]) / n
    return r


def analyze_lpc(
    x: FloatArray,
    sample_rate: int,
    *,
    frame_ms: float = 40.0,
    hop_ms: float = 10.0,
    order: int | None = None,
    window: WindowSpec = "hamming",
    preemphasis: float = 0.0,
    diagonal_loading: float = 1.0e-8,
) -> LPCResult:
    """Estimate one LPC filter and one residual frame for every input frame.

    Parameters
    ----------
    x:
        Mono input audio. Integer PCM should first be converted to float,
        e.g. by soundfile.read(..., dtype='float64').
    sample_rate:
        Sampling rate in Hz.
    frame_ms, hop_ms:
        Frame duration and frame step in milliseconds. A 40 ms frame with a
        10 ms hop gives 75% overlap.
    order:
        LPC order. If omitted, uses round(2 + sample_rate / 1000), a common
        speech-oriented starting point. Set it explicitly when needed.
    window:
        Window passed to scipy.signal.get_window; default is Hamming.
    preemphasis:
        Optional pre-emphasis coefficient. 0.0 disables it. A typical speech
        value is around 0.95 to 0.97, but it should not be enabled by default.
        When enabled, E is the residual of the pre-emphasized signal.
    diagonal_loading:
        Small relative loading added to r[0] for numerical robustness.

    Returns
    -------
    LPCResult
        A and E are frame-major arrays. For frame i, the synthesis filter is
        H_i(z)=1/A[i](z), and E[i] is its prediction residual.
    """
    x = np.asarray(x, dtype=np.float64)
    if x.ndim != 1:
        raise ValueError("x must be mono (one-dimensional). Downmix stereo explicitly first.")
    if x.size == 0:
        raise ValueError("x must contain at least one sample")
    if not np.all(np.isfinite(x)):
        raise ValueError("x contains NaN or infinite values")
    if sample_rate <= 0:
        raise ValueError("sample_rate must be positive")
    if frame_ms <= 0 or hop_ms <= 0:
        raise ValueError("frame_ms and hop_ms must be positive")
    if diagonal_loading < 0:
        raise ValueError("diagonal_loading must be non-negative")

    frame_length = int(round(sample_rate * frame_ms / 1000.0))
    hop_length = int(round(sample_rate * hop_ms / 1000.0))
    if frame_length < 2:
        raise ValueError("frame length is too short")
    if hop_length < 1:
        raise ValueError("hop length is too short")

    if order is None:
        order = int(round(2.0 + sample_rate / 1000.0))
    if order < 1 or order >= frame_length:
        raise ValueError("order must be >= 1 and smaller than frame_length")

    win = np.asarray(get_window(window, frame_length, fftbins=False), dtype=np.float64)

    # Optional pre-emphasis is applied once to the complete signal so frame
    # boundaries do not introduce artificial filter resets.
    xp = x.copy()
    if preemphasis != 0.0:
        xp[1:] = x[1:] - preemphasis * x[:-1]

    starts = np.arange(0, xp.size, hop_length, dtype=np.int64)
    n_frames = starts.size
    A = np.zeros((n_frames, order + 1), dtype=np.float64)
    E = np.zeros((n_frames, frame_length), dtype=np.float64)
    valid_lengths = np.empty(n_frames, dtype=np.int64)
    error_power = np.zeros(n_frames, dtype=np.float64)

    # Add p samples of left context and enough right padding for the final
    # residual frame. This lets each frame's residual use the real preceding
    # samples rather than restarting the FIR analysis filter at frame start.
    padded = np.pad(xp, (order, frame_length), mode="constant")

    for i, start in enumerate(starts):
        end = min(int(start) + frame_length, xp.size)
        valid = end - int(start)
        valid_lengths[i] = valid

        segment = np.zeros(frame_length, dtype=np.float64)
        segment[:valid] = xp[start:end]
        analysis_frame = segment * win

        r = _autocorrelation(analysis_frame, order)
        if r[0] > 0.0:
            r[0] += diagonal_loading * r[0]
        a, err = levinson_durbin(r, order)
        A[i] = a
        error_power[i] = err

        # The padded index 'start' corresponds to original sample start-order.
        # Filtering p history samples plus the current frame gives the exact
        # residual for this frame under this frame's A. Discard history output.
        context = padded[start : start + order + frame_length]
        residual_context = lfilter(a, [1.0], context)
        E[i, :valid] = residual_context[order : order + valid]

    centers = starts.astype(np.float64) + (frame_length - 1) / 2.0
    return LPCResult(
        A=A,
        E=E,
        frame_starts=starts,
        frame_centers=centers,
        valid_lengths=valid_lengths,
        prediction_error_power=error_power,
        sample_rate=int(sample_rate),
        frame_length=frame_length,
        hop_length=hop_length,
        order=int(order),
        preemphasis=float(preemphasis),
    )


def synthesize_lpc_frame(
    excitation: FloatArray,
    A: FloatArray,
    previous_samples: FloatArray | None = None,
) -> FloatArray:
    """Synthesize one frame using its LPC filter and p samples of history.

    `previous_samples` must contain the p samples immediately preceding this
    frame from the signal being reconstructed. At the beginning of a signal,
    pass None (equivalent to zero history). With the matching history, this
    reconstructs the analysed frame up to floating-point round-off.
    """
    e = np.asarray(excitation, dtype=np.float64)
    a = np.asarray(A, dtype=np.float64)
    if e.ndim != 1 or a.ndim != 1:
        raise ValueError("excitation and A must be one-dimensional")
    if a.size < 2 or a[0] == 0.0:
        raise ValueError("A must contain a nonzero leading coefficient and at least one LPC coefficient")

    p = a.size - 1
    if previous_samples is None:
        history = np.zeros(p, dtype=np.float64)
    else:
        history_in = np.asarray(previous_samples, dtype=np.float64)
        if history_in.ndim != 1:
            raise ValueError("previous_samples must be one-dimensional")
        if history_in.size < p:
            history = np.pad(history_in, (p - history_in.size, 0))
        else:
            history = history_in[-p:].copy()

    out = np.empty_like(e)
    for n in range(e.size):
        # history is oldest-to-newest, so reverse it to align with a[1:].
        out[n] = (e[n] - np.dot(a[1:], history[::-1])) / a[0]
        if p > 1:
            history[:-1] = history[1:]
        history[-1] = out[n]
    return out


if __name__ == "__main__":
    import soundfile as sf

    input_path = "input.wav"
    audio, sr = sf.read(input_path, dtype="float64")
    if audio.ndim == 2:
        # Simple arithmetic downmix. For anti-phase stereo, choose a channel
        # or use a more appropriate downmix instead.
        audio = np.mean(audio, axis=1)

    result = analyze_lpc(audio, sr, frame_ms=40, hop_ms=10, order=None)
    np.savez(
        "lpc_analysis.npz",
        A=result.A,
        E=result.E,
        frame_starts=result.frame_starts,
        frame_centers=result.frame_centers,
        valid_lengths=result.valid_lengths,
        prediction_error_power=result.prediction_error_power,
        sample_rate=result.sample_rate,
        frame_length=result.frame_length,
        hop_length=result.hop_length,
        order=result.order,
    )
    print(f"Analysed {len(result.frame_starts)} frames")
    print(f"A shape: {result.A.shape}; E shape: {result.E.shape}")
    print("Saved results to lpc_analysis.npz")
