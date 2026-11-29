"""Mécanique 10 : prise de couleurs en cycle (pierre-feuille-ciseaux, version couleurs).

Trois couleurs en cycle : A capture B, B capture C, C capture A. Quand deux balles de couleurs différentes
se touchent, celle qui gagne la paire convertit l'autre (aucun hasard). La dernière couleur debout gagne.
Fin : la dernière balle adverse change de couleur. Durée réglée en relançant avec d'autres sous-graines
et une vitesse corrigée (plus vite si la partie traîne, plus lent si elle finit trop tôt).
"""
import numpy as np

from ..palettes import NAMED, bgr, pick_theme
from ..physics import Balls, collide_balls, collide_ring
from ..scene import RING_R, Timeline
from .common import CENTER, MAX_FINALE, MIN_FINALE, SIM_FPS, TAIL, Event, duration_score, snapshot, wall_point

NAME = "color_takeover"
SUB = 4

TITLES = ["Which color takes over?", "Pick a color. Who takes over?", "Last color standing wins",
          "Every touch converts. Who wins?"]
DESCRIPTIONS = ["Each color captures the next one on contact. Last color standing wins.",
                "Three colors, one rule: touch the color you beat and it joins your team.",
                "A color war in a circle. Which one did you pick?"]
HASHTAGS = ["#shorts", "#satisfying", "#simulation", "#colorwar", "#oddlysatisfying"]
OVERLAYS = ["", "", "Pick one", ""]


def sample(rng):
    groups = [("RED", "PINK"), ("BLUE", "CYAN"), ("GREEN",), ("YELLOW",), ("PURPLE",)]   # orange trop proche du jaune une fois rendu
    names = [str(rng.choice(groups[g])) for g in rng.choice(len(groups), 3, replace=False)]
    return dict(
        theme=pick_theme(rng),
        colors=names,
        root=int(rng.integers(52, 64)),
        per=int(rng.integers(7, 13)),
        rad=float(rng.uniform(15, 22)),
        speed=float(rng.uniform(380, 620)),
        gravity=float(rng.choice([0.0, 0.0, 0.0, 400.0])),
        trails=int(rng.integers(3, 6)),
        title_idx=int(rng.integers(len(TITLES))),
        overlay_idx=int(rng.integers(len(OVERLAYS))),
    )


def _run(seed, p, speed):
    rng = np.random.default_rng(seed)
    cols = [bgr(NAMED[c]) for c in p["colors"]]
    ring_col = bgr(p["theme"]["ring"])
    b = Balls()
    # Trois camps répartis en secteurs, pour un début lisible.
    for c in range(3):
        for _ in range(p["per"]):
            for _try in range(40):
                a = rng.uniform(0, 2 * np.pi / 3) + c * 2 * np.pi / 3
                r = rng.uniform(40, RING_R - p["rad"] - 10)
                pos = CENTER + r * np.array([np.cos(a), np.sin(a)])
                if not len(b) or (np.linalg.norm(b.pos - pos, axis=1) > 2.2 * p["rad"]).all():
                    break
            v = rng.uniform(0, 2 * np.pi)
            b.add(pos, [np.cos(v) * speed, np.sin(v) * speed], p["rad"], c)
    dt = 1 / SIM_FPS / SUB
    frames, events, hist = [], [], []
    fin = None
    conv = 0
    max_frames = int((MAX_FINALE + TAIL + 0.3) * SIM_FPS)
    for f in range(max_frames):
        if fin is None:
            for _ in range(SUB):
                b.vel[:, 1] += p["gravity"] * dt
                b.pos += b.vel * dt
                i, j, rv = collide_balls(b, 1.0, 0.8, 0.0)
                for a_, c_ in zip(i, j):
                    ka, kc = int(b.kind[a_]), int(b.kind[c_])
                    if ka == kc:
                        continue
                    # ka capture kc si kc == ka + 1 (mod 3)
                    win, lose = (a_, c_) if (ka + 1) % 3 == kc else (c_, a_)
                    w = int(b.kind[win])
                    b.kind[lose] = w
                    conv += 1
                    events.append(Event(f, "pop", *b.pos[lose], cols[w], 0.8, w * 2 + conv % 5))
                hit, vn, _ = collide_ring(b, CENTER, RING_R, 1.0)
                for h in hit[:1]:
                    x, y = wall_point(b.pos[h], b.rad[h])
                    events.append(Event(f, "bounce", x, y, cols[b.kind[h]], 0.35, int(b.kind[h]) * 2 + (f // 30) % 3))
                counts = np.bincount(b.kind, minlength=3)
                if (counts > 0).sum() == 1:
                    fin = f
                    w = int(np.argmax(counts))
                    events.append(Event(f, "boom", *CENTER, cols[w], 1.0, 6))
                    events.append(Event(f, "win", *CENTER, cols[w], 1.0, 0))
                    break
            sp = np.linalg.norm(b.vel, axis=1) + 1e-9
            b.vel *= (1 + 0.05 * (speed / sp - 1))[:, None]
        hist.append(np.bincount(b.kind, minlength=3))
        frames.append(snapshot(b, [cols[c] for c in b.kind], [(RING_R, None, 0.0, ring_col)]))
        if fin is not None and f >= fin + int(TAIL * SIM_FPS):
            break
    return frames, events, fin, np.array(hist)


def simulate(seed, p):
    speed = p["speed"]
    for tr in range(24):
        frames, events, fin, hist = _run(seed + 104729 * tr, p, speed)
        t = fin / SIM_FPS if fin is not None else None
        if t is not None and MIN_FINALE <= t <= MAX_FINALE:
            break
        speed *= 1.12 if t is None or t > MAX_FINALE else 0.9
        speed = float(np.clip(speed, 250, 1100))
    else:
        return None
    p["speed_used"], p["sub_seed"] = speed, seed + 104729 * tr
    cols = [bgr(NAMED[c]) for c in p["colors"]]
    w = int(np.argmax(hist[fin]))
    # Suspense : à quel moment une couleur a disparu, et changements de leader.
    alive = (hist > 0).sum(1)
    first_out = int(np.nonzero(alive < 3)[0][0]) if (alive < 3).any() else fin
    lead = np.argmax(hist[: fin + 1], 1)
    changes = int((np.diff(lead) != 0).sum())
    xs = np.linspace(520 - 140, 520 + 140, 3)
    for fi, fr in enumerate(frames):
        sc = hist[min(fi, fin)]
        ld = int(np.argmax(sc))
        hud = []
        for ci in range(3):
            big = ci == ld
            hud.append(("circle", xs[ci], 490, 26 if big else 20, cols[ci], True))
            hud.append(("text", str(int(sc[ci])), xs[ci], 560, 64 if big else 52, cols[ci], "c"))
        fr.hud = hud
    name = str(p["colors"][w])
    return Timeline(
        mechanic=NAME, seed=seed, params=p, title=TITLES[p["title_idx"]], frames=frames, events=events,
        finale_frame=fin, finale_text=f"{name}!", finale_color=cols[w], end_sub="",
        overlay=OVERLAYS[p["overlay_idx"]], palette=p["theme"], trails=p["trails"],
        metrics=dict(finale_s=round(fin / SIM_FPS, 2), winner=name, leader_changes=changes,
                     first_out=round(first_out / max(fin, 1), 2), balls=3 * p["per"]),
    )


def score(tl):
    m = tl.metrics
    # Une couleur qui tombe tard et des changements de leader = suspense jusqu'au bout.
    return (0.4 * duration_score(m["finale_s"]) + 0.35 * min(1.0, max(0.0, (m["first_out"] - 0.3) / 0.5))
            + 0.25 * min(m["leader_changes"], 8) / 8)


def comment(tl, rng):
    opts = ["Which color did you pick? 👇", f"Team {tl.metrics['winner'].title()} or not? 👇",
            "Did you see that comeback coming? 👀👇", "Pick a color for the next war in the comments! 👇"]
    return str(rng.choice(opts))
