import numpy as np
from scipy import signal
from scipy.interpolate import PchipInterpolator

SR = 48000
TAU = 2 * np.pi


def smooth(x):
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3.0 - 2.0 * x)


def drift(rng, t, rate):
    count = int(t[-1] * rate) + 3
    return PchipInterpolator(np.arange(count) / rate, rng.normal(size=count))(t)


def rms(x):
    return np.sqrt(np.mean(x * x))


def play(line, sa, rng):
    length = line["end_s"] - line["start_s"]
    t = np.arange(round(length * SR)) / SR
    knots = []
    speed = np.zeros_like(t)
    pressure = np.zeros_like(t)
    grit = np.zeros_like(t)
    vibrato = np.zeros_like(t)
    for i, bow in enumerate(line["bows"]):
        notes = bow["notes"]
        start = notes[0]["start_s"] - line["start_s"]
        stop = (
            notes[-1]["start_s"] - line["start_s"] + notes[-1]["knots_s_cents"][-1][0]
        )
        span = stop - start
        x = t - start
        attack = rng.uniform(0.028, 0.095) if i == 0 else rng.uniform(0.021, 0.089)
        release = rng.uniform(0.135, 0.275) if i == len(line["bows"]) - 1 else 0.071
        level = smooth((x + (0.0 if i == 0 else 0.018)) / attack) * smooth(
            (span - x + 0.008) / release
        )
        swell = np.sin(np.pi * np.clip(x / span, 0, 1) ** rng.uniform(0.39, 2.06))
        dynamic = 0.38 + 0.65 * swell
        dynamic *= 1 - 0.21 * smooth((x - 1.1) / 0.65)
        speed += bow["energy"] * level * dynamic
        pressure += level * (
            bow["energy"] * 0.72 + rng.uniform(0.04, 0.33) + 0.14 * swell
        )
        grit += np.exp(-(((x - 0.5 * attack) / 0.025) ** 2))
        for j, note in enumerate(notes):
            a = note["start_s"] - line["start_s"]
            points = note["knots_s_cents"]
            knots.extend((a + u, v) for u, v in points[:-1])
            end = a + points[-1][0]
            sl = slice(round(a * SR), round(end * SR))
            u = t[sl] - a
            vibrato[sl] = (
                rng.uniform(7, 21) * smooth(u / 0.23) * smooth((end - t[sl]) / 0.08)
            )
            if note["swara"] in "pSPs":
                vibrato[sl] *= 0.41
            if j:
                accent = rng.uniform(0.11, 0.58)
                cut = np.exp(-(((t - a) / 0.024) ** 2))
                speed *= 1 - accent * cut
                grit += 0.48 * cut * accent
    knots.append((length, points[-1][1]))
    cents = PchipInterpolator(*zip(*knots))(t)
    vibrato_phase = TAU * np.cumsum(5.32 + 0.48 * drift(rng, t, 3)) / SR
    cents += vibrato * np.sin(vibrato_phase) + 5.7 * drift(rng, t, 8)
    cents += 1.7 * drift(rng, t, 83) + grit * 16 * drift(rng, t, 97)
    speed *= 1 + 0.145 * drift(rng, t, 6) + 0.04 * drift(rng, t, 33)
    speed *= 1 - 0.21 * np.tanh(np.gradient(cents) * 11)
    pressure += 0.142 * drift(rng, t, 6)
    speed *= 1 + 0.064 * drift(rng, t, 15)
    speed *= 1 - 0.17 * np.tanh((cents - 752) / 239)
    speed *= 1 - 0.095 * np.sin((cents + 110) * TAU / 980)
    freq = sa * np.exp2(cents / 1200)
    return excite(t, freq, speed, pressure, grit, rng)


def excite(t, freq, speed, pressure, grit, rng):
    phase = TAU * np.cumsum(freq) / SR
    phase += 0.023 * drift(rng, t, 630) + 0.09 * grit * drift(rng, t, 716)
    position = 0.133 + 0.017 * drift(rng, t, 3) + 0.022 * np.log2(freq / 330.0)
    corner = 1370.0 + 5420.0 * np.clip(0.69 * pressure + 0.31 * speed, 0, 1.2) ** 2
    radius = np.exp(-freq / corner)

    def slip(angle):
        return np.arctan2(radius * np.sin(angle), 1 - radius * np.cos(angle))

    scatter = 0.09 * drift(rng, t, 47)
    force = slip(phase) - (0.37 + scatter) * slip(phase - TAU * position)
    force += 0.21 * slip(phase + 2.3 * TAU * position)
    force += 0.33 * grit * slip(phase * 0.5)
    force += 0.057 * slip(phase * 1.003 + 1.6 * drift(rng, t, 7))
    force += 0.094 * slip(phase - 4.1 * TAU * position)
    noise = signal.sosfilt(
        signal.butter(2, [240, 8900], "bandpass", fs=SR, output="sos"),
        rng.standard_normal(len(t)),
    )
    scratch = noise * (0.136 + 0.67 * grit) * (1 + 0.32 * np.sin(phase))
    return (force + scratch) * speed + noise * 0.027 * grit


def body(sa):
    t = np.arange(int(0.45 * SR)) / SR
    rng = np.random.default_rng(930)
    ir = np.zeros_like(t)
    modes = [
        (274, 16, 1.14),
        (402, 20, -0.89),
        (460, 20, 1.29),
        (542, 26, 1.38),
        (630, 18, -0.83),
        (694, 30, 0.62),
        (744, 19, -1.32),
        (832, 28, 1.18),
        (924, 31, -1.09),
    ]
    for f in np.arange(990.0, 7700.0, 76.0):
        gain = (
            0.34
            + 1.01 * np.exp(-(((f - 2450) / 820) ** 2))
            + 0.42 * np.exp(-(((f - 1250) / 400) ** 2))
        )
        modes.append(
            (
                f + rng.uniform(-32, 32),
                rng.uniform(18, 52),
                gain * rng.choice([-1, 1]) * rng.uniform(0.52, 1.37),
            )
        )
    for base in (sa * 0.5, sa * 0.75, sa, sa * 1.5):
        modes.extend((base * h, 198 + h * 9, 0.42 / h) for h in range(1, 5))
    for hz, q, gain in modes:
        decay = np.pi * hz / q
        ir += (gain * 2 * decay / SR) * np.cos(TAU * hz * t) * np.exp(-decay * t)
    ir[0] += 0.205
    return signal.sosfilt(
        signal.butter(2, [150, 5600], "bandpass", fs=SR, output="sos"), ir
    )


def drone(size, sa, rng):
    x = np.zeros(size)
    onset = -5.0
    i = 0
    while onset < size / SR:
        ratio, gap, energy = [
            (0.75, 1.04, 0.76),
            (1.0, 0.64, 0.60),
            (1.0018, 0.71, 0.48),
            (0.5, 1.96, 0.93),
        ][i % 4]
        start = round(onset * SR)
        sl = slice(max(start, 0), min(start + 6 * SR, size))
        t = np.arange(sl.start - start, sl.stop - start) / SR
        f = sa * ratio * rng.uniform(0.9996, 1.0004)
        w = TAU * f * (t + 0.00088 * (1 - np.exp(-t * 4.7)))
        y = np.zeros_like(t)
        for h in range(1, 24):
            bloom = 0.62 + 0.36 * np.sin(2.9 * t + h * 0.85 + 0.54 * np.sin(4 * t))
            sweep = np.sin(h * (0.6 + 0.94 * np.exp(-2.33 * t))) ** 2
            strength = (0.65 if h < 3 else 2.32 * bloom * (0.18 + sweep)) / h**0.99
            partial = h * w * (1 + h * h * 1.6e-6)
            y += (
                strength
                * np.sin(partial + 0.14 * h * np.sin(0.77 * t) + rng.uniform(0, TAU))
                * np.exp(-(0.49 + 0.032 * h) * t)
            )
        x[sl] += energy * y * smooth(t / 0.083) * smooth((6.0 - t) / 0.4)
        onset += gap * rng.uniform(0.91, 1.14)
        i += 1
    return x


def space(x, rng):
    t = np.arange(int(SR * 1.55)) / SR
    wet = []
    for side in (-1, 1):
        tail = rng.normal(size=len(t)) * smooth((t - 0.019) / 0.045) * np.exp(-3.7 * t)
        tail = signal.sosfilt(signal.butter(1, 3320, fs=SR, output="sos"), tail)
        for delay, strength in [
            (0.011, 0.125),
            (0.024, -0.106),
            (0.039, 0.071),
            (0.052, 0.045),
        ]:
            tail[round((delay + side * rng.uniform(-0.0018, 0.0018)) * SR)] += (
                strength * 28
            )
        wet.append(signal.oaconvolve(x, tail)[: len(x)])
    reflections = np.stack(wet, axis=1)
    return x[:, None] + 0.485 * rms(x) / rms(reflections) * reflections


def render(score):
    streams = np.random.SeedSequence(score["seed"] % (1 << 128)).spawn(3)
    bow, strings, room = map(np.random.default_rng, streams)
    sa = score["sa_hz"]
    dry = np.zeros(score["duration_s"] * SR)
    for line in score["phrases"]:
        start = round(line["start_s"] * SR)
        samples = play(line, sa, bow)
        dry[start : start + len(samples)] = samples
    violin = signal.oaconvolve(dry, body(sa))[: len(dry)]
    bed = drone(len(dry), sa, strings)
    violin /= rms(violin)
    violin = signal.sosfilt(signal.butter(1, 4810, fs=SR, output="sos"), violin)
    violin = 4.9 * np.tanh(violin / 4.9)
    mix = space(violin + 0.117 * bed / rms(bed), room)
    t = np.arange(len(dry)) / SR
    mix *= (smooth(t / 0.33) * smooth((score["duration_s"] - t) / 0.91))[:, None]
    return 0.88 * mix / np.max(np.abs(mix))
