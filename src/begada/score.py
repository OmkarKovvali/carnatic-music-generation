import random

CENTS = {
    "p": -498,
    "d": -316,
    "n": -112,
    "S": 0,
    "R": 204,
    "G": 386,
    "M": 498,
    "P": 702,
    "D": 884,
    "N": 1088,
    "s": 1200,
    "r": 1404,
    "g": 1586,
}
DURATION = {"'": 0.099, "": 0.178, "-": 0.324, "~": 0.446, ":": 0.685, "_": 1.04}

PACE = {"flourish": 0.66, "reply": 0.74, "call": 1.18, "summit": 0.90, "eddy": 0.59}

CELLS = {
    "invocation": (
        "G: R G- M~",
        "S- G R' G~ M-",
        "G- M P- / D P M:",
        "P- M~ G: R G-",
    ),
    "answer": (
        "G- R' S-",
        "G~ R S:",
        "P' M G- R' G~",
        "G R G M- P:",
    ),
    "root": (
        "S- n~ d p-",
        "S: / n d n~ d p-",
        "G R S- n~ d p",
        "n~ d p:",
    ),
    "lift": (
        "d' p S: / G- R G~",
        "d p' S- G' R' G:",
        "n d' p' S~ / G R' G- M~",
    ),
    "hinge": (
        "G- M D P:",
        "G~ M P- D' P-",
        "G M- P: / G P' M P-",
        "G' R' G M~ P-",
        "P- G P' M P:",
    ),
    "shadow": (
        "D N~ D P-",
        "D' N: D P:",
        "D N D' P- / D' P-",
        "N- D' N~ D P-",
    ),
    "curl": (
        "M: G-",
        "D' M~ G:",
        "M- P' M~ G-",
        "M~ G- R' G:",
    ),
    "reach": (
        "P- D P s:",
        "G M D' P- / D' P s_",
        "P- D r s:",
        "P D N' D' P s-",
    ),
    "crown": (
        "g- r' g~ r s-",
        "r- N~ D P-",
        "N- s~ / g' r' s:",
        "r s- / N' s- r s~",
        "g r' s- r N~ D P-",
    ),
    "fall": (
        "s- N: D P-",
        "s: N~ D' P:",
        "r s- N s' D P-",
        "s- r' N: D P-",
    ),
    "flourish": (
        "M G' R' G M' D' P-",
        "G' P' M P' D' N~ D P-",
        "D M G' R' G' M P-",
        "D' P' s- N' s' D P-",
        "M~ G R' S' G' R' G M' P-",
    ),
    "call": (
        "G R' G M:",
        "P M: G-",
        "G: R' G~",
        "G M D P:",
    ),
    "reply": (
        "G' R' G M' D P- / M~ G-",
        "G' M' P- G' P' M P-",
        "G~ M P' D' M: G",
        "G M' D' P M~ G' R' G-",
    ),
    "summit": (
        "r s- / g r' s~",
        "g- r g~ r s:",
        "r s' N s: / r' g r s-",
    ),
    "eddy": (
        "P' D' N D' P M' G' R' G M-",
        "G' R' S G' R' G M- P-",
        "M' G' R' G M D' P- / D P' M~ G",
    ),
    "cadence": (
        "R S_",
        "R G~ R S_",
        "M' G- R' S_",
        "R S- / n~ d' p S_",
    ),
}

ARCS = (
    (
        "call",
        "reply answer",
        "hinge shadow",
        "reach summit",
        "fall flourish",
        "curl cadence",
    ),
    (
        "root lift",
        "call",
        "reply",
        "hinge shadow reach",
        "fall flourish curl",
        "cadence",
    ),
    (
        "call",
        "reply",
        "hinge shadow curl",
        "reach summit",
        "fall",
        "flourish curl cadence",
    ),
    (
        "invocation answer",
        "root lift",
        "hinge shadow",
        "reach crown",
        "fall flourish curl",
        "cadence",
    ),
    (
        "root lift",
        "hinge curl",
        "hinge shadow curl",
        "reach",
        "fall flourish",
        "curl cadence",
    ),
    (
        "hinge shadow",
        "curl cadence",
        "invocation answer",
        "reach crown",
        "fall",
        "flourish curl cadence",
    ),
    (
        "invocation answer",
        "hinge shadow curl",
        "reach",
        "crown fall",
        "flourish",
        "curl cadence",
    ),
)


def shape(note, mark, prev, duration, rng):
    center = CENTS[note]
    offset = rng.uniform(-5, 5) if note not in "pSPs" else 0
    target = center + offset
    delta = target - prev
    gap = abs(delta)
    bend = rng.uniform(0.056, 0.113) if gap < 350 else rng.uniform(0.08, 0.164)
    if mark == "'" or (gap > 355 and rng.random() < 0.4):
        bend = rng.uniform(0.021, 0.055)
    if gap < 40:
        bend = 0.023
    bend = min(0.73 * duration, bend)
    knots = [(0.0, prev)]
    name = "slide" if bend > 0.044 else "touch"

    def point(t, c):
        knots.append((t, c))

    if note in "MnN" and (mark in {"~", ":", "-"} or duration > 0.22):
        is_ma = note == "M"
        upper = center + (204 if is_ma else 112)
        floor = center - (112 if is_ma else 204)
        name = "Begada Ma" if is_ma else "Begada Ni"
        wide = mark in {"~", ":"} and prev > center - 45
        bottom = floor + rng.uniform(5, 55) if wide else center - rng.uniform(15, 66)
        top = (
            upper - rng.uniform(2, 33)
            if wide or not is_ma
            else center + rng.uniform(43, 98)
        )
        if prev > center:
            point(bend, bottom + rng.uniform(10, 56))
            first, second = top, bottom
        else:
            point(bend, top)
            first, second = bottom, top
        turns = max(1, round((duration - bend) * rng.uniform(3.8, 5.9)))
        if is_ma and wide and duration > 0.45:
            shade = rng.uniform(508, 532)
            knots[-1] = (bend, shade)
            point(bend + 0.21 * (duration - bend), shade + rng.uniform(-15, 8))
            bend = knots[-1][0]
            turns = max(1, turns - 1)
        weights = [rng.uniform(0.71, 1.29) for _ in range(turns)]
        start = bend
        for index, weight in enumerate(weights):
            span = (duration - bend) * weight / sum(weights)
            travel = min(span, rng.uniform(0.155, 0.251))
            depth = rng.uniform(0.67, 1.02)
            apex = first * depth + center * (1 - depth)
            point(start + rng.uniform(0.34, 0.56) * travel, apex)
            release = second
            if is_ma and wide and index == turns - 1:
                release = rng.uniform(463, 524)
            point(start + 0.91 * travel, release + rng.uniform(-7, 22))
            start += span
    elif note in "Gg" and mark == "-" and duration >= 0.24 and gap > 98:
        name = "single turn"
        point(0.44 * bend, target + 8)
        point(bend, target - rng.uniform(65, 142))
        point(min(0.9 * duration, bend + 0.092), target)
    elif note in "RrD" and prev > center + 43 and mark != "'" and duration > 0.145:
        name = "nokku"
        point(bend * 0.7, target - rng.uniform(16, 56))
        point(0.88 * duration, target + rng.uniform(35, 97))
    elif note in "GgRDr" and (mark == "~" or (duration > 0.45 and rng.random() < 0.63)):
        name = "kampita"
        depth = rng.uniform(108, 187) if note in "Gg" else rng.uniform(70, 138)
        point(bend, target + rng.uniform(0, 17))
        count = max(1, round((duration - bend) * rng.uniform(2.1, 3.9)))
        window = min((duration - bend) / count, 0.234)
        for k in range(count):
            start = bend + k * window
            point(start + 0.47 * window, target - depth * rng.uniform(0.41, 1.11))
            point(start + 0.88 * window, target + rng.uniform(-5, 12))
    elif mark == "~":
        name = "upper grace"
        point(bend, target + rng.uniform(95, 163))
        point(min(0.93 * duration, bend + 0.078), target)
    else:
        if bend > 0.09 and gap > 245:
            name = "jaru"
            point(0.50 * bend, prev + rng.uniform(0.18, 0.83) * delta)
        point(bend, target)
        if duration > 0.34 and gap > 65 and rng.random() < 0.62:
            name = "lean"
            knots[-1] = (bend, target + (1 if delta > 0 else -1) * rng.uniform(13, 31))
            point(bend + 0.062, target)
    if duration > 0.72 and note in "GgP" and knots[-1][0] < duration - 0.23:
        name += " + lower flick"
        point(duration - 0.21, target)
        point(duration - 0.127, target - rng.uniform(102, 163))
        point(duration - 0.053, target)
    point(duration, knots[-1][1])
    return name, [[round(t, 6), round(c, 2)] for t, c in knots]


def plan(seed, rng):
    arc = list(rng.choice(ARCS))
    if random.Random(seed ^ 115).random() < 0.68:
        where = next(i for i, stage in enumerate(arc) if "shadow" in stage)
        arc[where] = arc[where].replace("shadow", "shadow eddy")
    gaps = [
        rng.uniform(0.23, 0.54) if stage == "call" else rng.uniform(0.35, 1.08)
        for stage in arc[:-1]
    ]
    phrases = []
    used = {}
    for stage in arc:
        strokes = []
        length = 0.0
        for cell in stage.split():
            choices = [s for s in CELLS[cell] if s != used.get(cell)]
            figure = used[cell] = rng.choice(choices)
            speed = rng.uniform(0.81, 1.19) * PACE.get(cell, 1.0)
            for group in figure.split(" / "):
                notes = []
                for token in group.split():
                    duration = DURATION[token[1:]] * speed * rng.uniform(0.73, 1.22)
                    notes.append((token, duration))
                    length += duration
                strokes.append((cell, notes))
        phrases.append((length, strokes))

    return arc, phrases, gaps


def compose(seed: int) -> dict:
    rng = random.Random(seed % (1 << 128))
    arc, phrases, gaps = plan(seed, rng)
    start = rng.uniform(0.32, 0.67)
    scale = (29.08 - start - sum(gaps)) / sum(p[0] for p in phrases)
    score = {
        "raga": "Begada",
        "seed": seed,
        "sa_hz": 329.627557,
        "duration_s": 30,
        "phrases": [],
    }
    for i, (_, strokes) in enumerate(phrases):
        line = {"start_s": round(start, 6), "gesture": arc[i], "bows": []}
        power = (0.81, 0.70, 0.91, 1.0, 0.86, 0.68)[i] * rng.uniform(0.93, 1.08)
        first_note = strokes[0][1][0][0][0]
        prev = CENTS[first_note] - rng.choice([0, 34, 71, 143])
        for cell, notes in strokes:
            bow = {
                "cell": cell,
                "energy": round(power * rng.uniform(0.67, 1.19), 4),
                "notes": [],
            }
            for token, length in notes:
                dur = round(scale * length, 6)
                name, knots = shape(token[0], token[1:], prev, dur, rng)
                bow["notes"].append(
                    {
                        "swara": token[0],
                        "start_s": round(start, 6),
                        "gamaka": name,
                        "knots_s_cents": knots,
                    }
                )
                start += dur
                prev = knots[-1][1]
            line["bows"].append(bow)
        line["end_s"] = round(start, 6)
        score["phrases"].append(line)
        if i < len(gaps):
            start += gaps[i]
    return score
