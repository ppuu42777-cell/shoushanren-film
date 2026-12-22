# -*- coding: utf-8 -*-
"""
《守山人的第二双眼睛》原创五声音阶配乐合成器
纯 Python + NumPy + SciPy 本地离线合成，无任何第三方采样或版权音频。
输出 44.1kHz 16-bit 立体声 WAV（精确 1200.0 秒 = 20分00秒）。
"""

import os
import time
import wave
import numpy as np
from scipy.signal import butter, lfilter

from script_data import FILM_META, EPISODES

SR = 44100


def midi_to_hz(m: float) -> float:
    return 440.0 * (2.0 ** ((m - 69.0) / 12.0))


def lowpass(sig: np.ndarray, cutoff: float, order: int = 2) -> np.ndarray:
    nyq = 0.5 * SR
    wn = min(0.95, max(0.001, cutoff / nyq))
    b, a = butter(order, wn, btype="low")
    return lfilter(b, a, sig).astype(np.float32)


def bandpass(sig: np.ndarray, lo: float, hi: float, order: int = 2) -> np.ndarray:
    nyq = 0.5 * SR
    b, a = butter(order, [max(0.001, lo / nyq), min(0.95, hi / nyq)], btype="band")
    return lfilter(b, a, sig).astype(np.float32)


def synth_pluck(freq: float, dur: float, amp: float = 0.25, bright: float = 1.0) -> np.ndarray:
    """Warm pentatonic plucked string (guzheng / celesta character)."""
    n = int(dur * SR)
    t = np.arange(n, dtype=np.float32) / SR
    # Soft attack + natural dual-stage decay
    attack = np.minimum(1.0, t / 0.009)
    env1 = np.exp(-t * (2.2 + 0.5 * bright))
    env2 = np.exp(-t * (6.5 + 1.5 * bright))
    vib = 1.0 + 0.0018 * np.sin(2.0 * np.pi * 5.2 * t) * np.minimum(1.0, t / 0.35)
    phase = 2.0 * np.pi * freq * np.cumsum(vib) / SR
    wave_sig = (
        1.00 * np.sin(phase) * env1
        + 0.42 * bright * np.sin(2.0 * phase + 0.2) * env2
        + 0.18 * bright * np.sin(3.0 * phase + 0.5) * np.exp(-t * 10.0)
        + 0.07 * bright * np.sin(4.0 * phase) * np.exp(-t * 15.0)
    )
    fade_end = max(1, int(0.03 * SR))
    if n > fade_end:
        wave_sig[-fade_end:] *= np.linspace(1.0, 0.0, fade_end, dtype=np.float32)
    return (amp * attack * wave_sig).astype(np.float32)


def synth_flute_note(freq: float, dur: float, amp: float = 0.14) -> np.ndarray:
    """Airy pentatonic bamboo-flute-inspired sustained note."""
    n = int(dur * SR)
    t = np.arange(n, dtype=np.float32) / SR
    att = np.minimum(1.0, t / 0.14)
    rel = np.minimum(1.0, (dur - t) / 0.22)
    env = np.clip(att * rel, 0.0, 1.0) ** 1.2
    vib = 1.0 + 0.004 * np.sin(2.0 * np.pi * 4.8 * t) * np.clip((t - 0.15) / 0.3, 0.0, 1.0)
    phase = 2.0 * np.pi * freq * np.cumsum(vib) / SR
    sig = (
        0.85 * np.sin(phase)
        + 0.22 * np.sin(2.0 * phase)
        + 0.08 * np.sin(3.0 * phase)
    )
    return (amp * env * sig).astype(np.float32)


def synth_drum(dur: float = 0.32, freq_start: float = 110.0, freq_end: float = 46.0, amp: float = 0.20) -> np.ndarray:
    n = int(dur * SR)
    t = np.arange(n, dtype=np.float32) / SR
    freqs = freq_end + (freq_start - freq_end) * np.exp(-t * 24.0)
    phase = 2.0 * np.pi * np.cumsum(freqs) / SR
    env = np.exp(-t * 10.5) * np.minimum(1.0, t / 0.005)
    return (amp * env * np.sin(phase)).astype(np.float32)


# Pentatonic scales (MIDI intervals from root)
MAJOR_PENTA = [0, 2, 4, 7, 9, 12, 14, 16, 19, 21, 24]  # 宫商角徵羽
MINOR_PENTA = [0, 3, 5, 7, 10, 12, 15, 17, 19, 22, 24] # 羽调五声

MOOD_CONFIGS = {
    "opening": {
        "root": 62, "scale": MAJOR_PENTA, "bpm": 74, "pad_amp": 0.17, "pluck_amp": 0.20,
        "flute_amp": 0.10, "pulse": 0.0, "ambience": "wind_light", "amb_amp": 0.045, "bright": 1.15,
        "melody_pattern": [0, 2, 4, 5, 7, 5, 4, 2, 4, 5, 7, 9, 7, 5, 4, 0],
    },
    "lab_warm": {
        "root": 60, "scale": MAJOR_PENTA, "bpm": 82, "pad_amp": 0.14, "pluck_amp": 0.19,
        "flute_amp": 0.09, "pulse": 0.05, "ambience": "lab_hum", "amb_amp": 0.025, "bright": 1.05,
        "melody_pattern": [0, 2, 3, 5, 4, 2, 3, 1, 2, 4, 5, 7, 5, 4, 2, 0],
    },
    "forest_crisp": {
        "root": 62, "scale": MAJOR_PENTA, "bpm": 86, "pad_amp": 0.15, "pluck_amp": 0.21,
        "flute_amp": 0.12, "pulse": 0.06, "ambience": "wind_light", "amb_amp": 0.04, "bright": 1.2,
        "melody_pattern": [0, 1, 2, 4, 5, 4, 2, 1, 2, 4, 6, 5, 4, 2, 1, 0],
    },
    "ice_tension": {
        "root": 57, "scale": MINOR_PENTA, "bpm": 92, "pad_amp": 0.16, "pluck_amp": 0.18,
        "flute_amp": 0.08, "pulse": 0.12, "ambience": "wind_cold", "amb_amp": 0.055, "bright": 1.35,
        "melody_pattern": [0, 2, 3, 2, 0, 4, 3, 2, 1, 3, 5, 4, 3, 2, 1, 0],
    },
    "cabin_intimate": {
        "root": 55, "scale": MAJOR_PENTA, "bpm": 68, "pad_amp": 0.18, "pluck_amp": 0.20,
        "flute_amp": 0.12, "pulse": 0.0, "ambience": "hearth", "amb_amp": 0.03, "bright": 0.85,
        "melody_pattern": [2, 4, 5, 4, 2, 1, 0, 2, 3, 5, 6, 5, 4, 2, 1, 0],
    },
    "hope_rising": {
        "root": 64, "scale": MAJOR_PENTA, "bpm": 90, "pad_amp": 0.16, "pluck_amp": 0.22,
        "flute_amp": 0.13, "pulse": 0.08, "ambience": "wind_light", "amb_amp": 0.035, "bright": 1.15,
        "melody_pattern": [0, 2, 4, 5, 6, 7, 5, 4, 5, 7, 8, 7, 5, 4, 2, 0],
    },
    "storm_urgent": {
        "root": 59, "scale": MINOR_PENTA, "bpm": 108, "pad_amp": 0.16, "pluck_amp": 0.20,
        "flute_amp": 0.09, "pulse": 0.18, "ambience": "blizzard", "amb_amp": 0.085, "bright": 1.3,
        "melody_pattern": [0, 3, 2, 4, 5, 4, 3, 2, 3, 5, 7, 5, 4, 3, 2, 0],
    },
    "rescue_warmth": {
        "root": 60, "scale": MAJOR_PENTA, "bpm": 80, "pad_amp": 0.18, "pluck_amp": 0.21,
        "flute_amp": 0.13, "pulse": 0.09, "ambience": "wind_cold", "amb_amp": 0.05, "bright": 1.0,
        "melody_pattern": [0, 2, 4, 7, 5, 4, 2, 3, 4, 5, 7, 8, 7, 5, 4, 2],
    },
    "spring_awakening": {
        "root": 65, "scale": MAJOR_PENTA, "bpm": 84, "pad_amp": 0.15, "pluck_amp": 0.21,
        "flute_amp": 0.12, "pulse": 0.05, "ambience": "brook", "amb_amp": 0.045, "bright": 1.1,
        "melody_pattern": [2, 3, 5, 4, 2, 0, 2, 4, 5, 7, 6, 5, 4, 2, 1, 0],
    },
    "flood_pulse": {
        "root": 57, "scale": MINOR_PENTA, "bpm": 104, "pad_amp": 0.16, "pluck_amp": 0.19,
        "flute_amp": 0.09, "pulse": 0.17, "ambience": "rain", "amb_amp": 0.08, "bright": 1.2,
        "melody_pattern": [0, 1, 3, 2, 4, 3, 1, 0, 2, 4, 5, 4, 3, 2, 1, 0],
    },
    "sunrise_finale": {
        "root": 62, "scale": MAJOR_PENTA, "bpm": 78, "pad_amp": 0.20, "pluck_amp": 0.22,
        "flute_amp": 0.15, "pulse": 0.04, "ambience": "breeze", "amb_amp": 0.03, "bright": 1.05,
        "melody_pattern": [0, 2, 4, 5, 7, 9, 7, 5, 4, 5, 7, 9, 10, 9, 7, 5],
    },
    "credits": {
        "root": 62, "scale": MAJOR_PENTA, "bpm": 66, "pad_amp": 0.19, "pluck_amp": 0.18,
        "flute_amp": 0.11, "pulse": 0.0, "ambience": "breeze", "amb_amp": 0.025, "bright": 0.95,
        "melody_pattern": [4, 2, 0, 2, 4, 5, 4, 2, 0, 4, 5, 7, 5, 4, 2, 0],
    },
}


def make_ambience(kind: str, n: int, amp: float, rng: np.random.Generator) -> np.ndarray:
    if amp <= 0.0:
        return np.zeros((n, 2), dtype=np.float32)
    t = np.arange(n, dtype=np.float32) / SR
    noise_l = rng.standard_normal(n).astype(np.float32)
    noise_r = rng.standard_normal(n).astype(np.float32)
    if kind == "blizzard":
        l = bandpass(noise_l, 160.0, 1300.0, 2)
        r = bandpass(noise_r, 180.0, 1450.0, 2)
        swell = 0.65 + 0.35 * np.sin(2.0 * np.pi * 0.13 * t + 0.4) * np.sin(2.0 * np.pi * 0.05 * t)
    elif kind == "wind_cold":
        l = bandpass(noise_l, 130.0, 900.0, 2)
        r = bandpass(noise_r, 140.0, 960.0, 2)
        swell = 0.65 + 0.35 * np.sin(2.0 * np.pi * 0.09 * t)
    elif kind == "rain":
        l = bandpass(noise_l, 700.0, 4200.0, 2) + 0.4 * lowpass(noise_l, 220.0, 2)
        r = bandpass(noise_r, 750.0, 4400.0, 2) + 0.4 * lowpass(noise_r, 220.0, 2)
        swell = 0.8 + 0.2 * np.sin(2.0 * np.pi * 0.11 * t)
    elif kind == "brook":
        l = bandpass(noise_l, 320.0, 2200.0, 2)
        r = bandpass(noise_r, 340.0, 2300.0, 2)
        swell = 0.75 + 0.25 * np.sin(2.0 * np.pi * 0.21 * t)
    elif kind == "hearth":
        l = lowpass(noise_l, 260.0, 2)
        r = lowpass(noise_r, 270.0, 2)
        swell = 0.7 + 0.3 * np.sin(2.0 * np.pi * 0.16 * t)
    elif kind == "lab_hum":
        l = lowpass(noise_l, 180.0, 2)
        r = lowpass(noise_r, 180.0, 2)
        swell = np.ones(n, dtype=np.float32) * 0.7
    else:  # wind_light / breeze
        l = bandpass(noise_l, 180.0, 1100.0, 2)
        r = bandpass(noise_r, 200.0, 1150.0, 2)
        swell = 0.6 + 0.4 * np.sin(2.0 * np.pi * 0.08 * t)

    # Normalize ambience rms
    rms = np.sqrt(np.mean(l * l) + 1e-9)
    scale = (amp / rms) * swell
    return np.stack([l * scale, r * scale], axis=1).astype(np.float32)


def render_segment(mood_name: str, duration_sec: float, seed: int) -> np.ndarray:
    cfg = MOOD_CONFIGS[mood_name]
    rng = np.random.default_rng(seed)
    n = int(round(duration_sec * SR))
    buf = np.zeros((n, 2), dtype=np.float32)
    t = np.arange(n, dtype=np.float32) / SR

    root = cfg["root"]
    scale = cfg["scale"]
    beat_sec = 60.0 / cfg["bpm"]

    # 1. Warm evolving stereo pentatonic pad (root -12, fifth -5, ninth +2 shifting over bars)
    bar_sec = beat_sec * 4.0
    # Soft chord progression in pentatonic degrees: I -> V -> vi/IV -> I
    prog_offsets = [0, 7, 9, 4] if scale is MAJOR_PENTA else [0, 5, 7, 3]
    num_bars = int(np.ceil(duration_sec / bar_sec))
    pad_l = np.zeros(n, dtype=np.float32)
    pad_r = np.zeros(n, dtype=np.float32)
    for b_idx in range(num_bars):
        b_start = int(b_idx * bar_sec * SR)
        b_end = min(n, int((b_idx + 1) * bar_sec * SR))
        blen = b_end - b_start
        if blen <= 0:
            continue
        bt = np.arange(blen, dtype=np.float32) / SR
        # Smooth crossfade window per bar
        fade = min(blen // 3, int(0.45 * SR))
        win = np.ones(blen, dtype=np.float32)
        if fade > 0:
            win[:fade] = np.linspace(0.0, 1.0, fade, dtype=np.float32)
            win[-fade:] = np.linspace(1.0, 0.0, fade, dtype=np.float32)
        bass_midi = root - 12 + prog_offsets[b_idx % len(prog_offsets)]
        f1 = midi_to_hz(bass_midi)
        f2 = midi_to_hz(bass_midi + 7)
        f3 = midi_to_hz(root + (4 if scale is MAJOR_PENTA else 3))
        lfo = 0.85 + 0.15 * np.sin(2.0 * np.pi * 0.22 * bt)
        sig_l = (
            0.50 * np.sin(2.0 * np.pi * f1 * bt)
            + 0.30 * np.sin(2.0 * np.pi * (f2 * 1.0015) * bt + 0.4)
            + 0.20 * np.sin(2.0 * np.pi * f3 * bt + 1.1)
        ) * win * lfo
        sig_r = (
            0.50 * np.sin(2.0 * np.pi * (f1 * 0.9992) * bt + 0.3)
            + 0.30 * np.sin(2.0 * np.pi * (f2 * 0.9985) * bt + 1.2)
            + 0.20 * np.sin(2.0 * np.pi * (f3 * 1.0018) * bt + 0.2)
        ) * win * lfo
        pad_l[b_start:b_end] += sig_l * cfg["pad_amp"]
        pad_r[b_start:b_end] += sig_r * cfg["pad_amp"]

    buf[:, 0] += pad_l
    buf[:, 1] += pad_r

    # 2. Plucked pentatonic arpeggio / motif (eighth or quarter grid)
    pattern = cfg["melody_pattern"]
    step_sec = beat_sec * 0.5
    num_steps = int(duration_sec / step_sec)
    # Cache plucked notes by (midi, dur_bucket) for speed
    pluck_cache = {}
    for s_idx in range(num_steps):
        # Leave natural musical breathing spaces
        mod = s_idx % 16
        if mod in (3, 7, 11, 15) and rng.random() < 0.45:
            continue
        if s_idx % 2 == 1 and rng.random() < 0.32:
            continue
        pos = int(s_idx * step_sec * SR)
        if pos >= n - 100:
            break
        # Variation every 4 bars
        section = (s_idx // 32) % 3
        deg = pattern[mod]
        if section == 1:
            deg = min(len(scale) - 1, deg + 2)
        elif section == 2 and mod % 4 == 0:
            deg = max(0, deg - 1)
        midi = root + scale[deg % len(scale)]
        if mod in (0, 8) and rng.random() < 0.35:
            midi -= 12  # low resonant anchor string
        dur_n = min(1.85, (n - pos) / SR)
        dur_key = round(dur_n, 1)
        key = (midi, dur_key)
        if key not in pluck_cache:
            pluck_cache[key] = synth_pluck(midi_to_hz(midi), dur_key, amp=cfg["pluck_amp"], bright=cfg["bright"])
        note = pluck_cache[key]
        end = min(n, pos + len(note))
        seg = note[: end - pos]
        # Dynamic accent & stereo spread
        accent = 1.0 if mod in (0, 4, 8, 12) else 0.72
        pan = 0.5 + 0.28 * np.sin(s_idx * 0.85)
        buf[pos:end, 0] += seg * accent * (1.0 - pan * 0.4)
        buf[pos:end, 1] += seg * accent * (0.6 + pan * 0.4)

    # 3. Expressive pentatonic flute phrase (plays gently on alternating phrases)
    flute_step = beat_sec * 2.0
    num_f = int(duration_sec / flute_step)
    flute_cache = {}
    for f_idx in range(num_f):
        phrase_bar = (f_idx // 4) % 4
        if phrase_bar == 3:  # breathing rest every 4th phrase
            continue
        if f_idx % 4 == 3 and rng.random() < 0.5:
            continue
        pos = int(f_idx * flute_step * SR)
        if pos >= n - 200:
            break
        deg = pattern[(f_idx * 2) % len(pattern)]
        midi = root + 12 + scale[deg % 6]
        dur_f = min(flute_step * 0.92, (n - pos) / SR)
        key = (midi, round(dur_f, 2))
        if key not in flute_cache:
            flute_cache[key] = synth_flute_note(midi_to_hz(midi), key[1], amp=cfg["flute_amp"])
        note = flute_cache[key]
        end = min(n, pos + len(note))
        seg = note[: end - pos]
        pan_l = 0.82 if (f_idx % 2 == 0) else 0.68
        pan_r = 1.5 - pan_l
        buf[pos:end, 0] += seg * pan_l
        buf[pos:end, 1] += seg * pan_r

    # 4. Soft low rhythmic pulse for patrol/storm tension
    if cfg["pulse"] > 0.0:
        drum_hi = synth_drum(0.28, 105.0, 48.0, amp=cfg["pulse"])
        drum_lo = synth_drum(0.22, 85.0, 42.0, amp=cfg["pulse"] * 0.62)
        num_beats = int(duration_sec / beat_sec)
        for b in range(num_beats):
            pos = int(b * beat_sec * SR)
            if pos >= n - 100:
                break
            if b % 4 == 0:
                d = drum_hi
            elif b % 4 == 2 or (cfg["pulse"] > 0.13 and b % 2 == 1):
                d = drum_lo
            else:
                continue
            end = min(n, pos + len(d))
            buf[pos:end, 0] += d[: end - pos]
            buf[pos:end, 1] += d[: end - pos]

    # 5. Subtle nature ambience bed
    buf += make_ambience(cfg["ambience"], n, cfg["amb_amp"], rng)

    # Smooth 1.5s fade in & fade out on segment boundaries
    f_in = min(n // 4, int(1.4 * SR))
    f_out = min(n // 4, int(1.8 * SR))
    buf[:f_in] *= np.linspace(0.0, 1.0, f_in, dtype=np.float32)[:, None]
    buf[-f_out:] *= np.linspace(1.0, 0.0, f_out, dtype=np.float32)[:, None]
    return buf


def generate_full_bgm(out_wav_path: str) -> float:
    t0 = time.time()
    segments = []

    # Opening (15s)
    segments.append(render_segment("opening", FILM_META["opening_sec"], seed=100))

    # 10 Episodes (116s each)
    for ep in EPISODES:
        segments.append(render_segment(ep["music_mood"], FILM_META["episode_sec"], seed=200 + ep["num"]))

    # Credits (25s)
    segments.append(render_segment("credits", FILM_META["credits_sec"], seed=999))

    full = np.concatenate(segments, axis=0)
    expected_n = int(FILM_META["total_sec"] * SR)
    if len(full) > expected_n:
        full = full[:expected_n]
    elif len(full) < expected_n:
        pad = np.zeros((expected_n - len(full), 2), dtype=np.float32)
        full = np.concatenate([full, pad], axis=0)

    # Gentle soft limiter + normalize to -2.2 dBFS peak (~0.77)
    full = np.tanh(full * 1.15)
    peak = float(np.max(np.abs(full))) + 1e-9
    full = (full / peak) * 0.78

    # Global 3s ending fade to zero
    end_fade = int(3.0 * SR)
    full[-end_fade:] *= np.linspace(1.0, 0.0, end_fade, dtype=np.float32)[:, None]

    pcm = np.clip(full * 32767.0, -32768, 32767).astype(np.int16)
    with wave.open(out_wav_path, "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(SR)
        wf.writeframes(pcm.tobytes())

    elapsed = time.time() - t0
    print(f"Generated BGM: {out_wav_path} ({len(pcm)/SR:.2f}s stereo 44.1kHz) in {elapsed:.1f}s")
    return elapsed


if __name__ == "__main__":
    here = os.path.dirname(os.path.abspath(__file__))
    generate_full_bgm(os.path.join(here, "bgm_original.wav"))
