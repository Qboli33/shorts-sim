"""Génère un lot de Shorts : simulation des candidates -> sélection -> rendu -> contrôle -> log.

Exemple :
    python3 -m generator.batch --date 2026-12-21 --count 6 --candidates 15
    python3 -m generator.batch --date 2026-10-27 --count 10 --weights grow_ball=2,merge_balls=1
"""
import argparse
import hashlib
import json
import math
import os
import time
from multiprocessing import Pool

import numpy as np

from . import audio, qc, retention as ret
from .mechanics import MECHANICS
from .render import END_CARD, SLOW_SIM, SLOW_SPEED, render

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LOG = os.path.join(ROOT, "state", "log.json")
RAW = "https://raw.githubusercontent.com/Qboli33/shorts-sim/main/"
MAX_SHARE = 0.3      # une mécanique ne dépasse jamais 3 vidéos sur 10

# Mix par défaut (bilan du 14/12 sur 334 Shorts publiés du 09/11 au 10/12, vues publiques de la chaîne) :
# 12 % des vidéos (plus de 5 000 vues) font 65 % des vues, et elles viennent presque toutes de lane_race
# (moyenne 8 800 vues), strings (7 400, surtout les chats) et crusher (3 600, très inégal). grow_ball suit
# (2 200) ; les autres plafonnent vers 1 000 vues sans aucun Short au-dessus de 5 000.
# 29/12 : crusher retiré du mix. Depuis le 23/12, les 7 presses publiées restent à 2-19 vues, 0 % du flux Shorts
# (YouTube ne les montre plus, sans restriction dans Studio : probablement jugées en doublon, même titre, fond noir,
# même déroulé). Toujours disponible avec --weights crusher=1, mais à garder rare.
# Avec --count 6 : 2 lane_race, 2 strings + 2 tests. Avec --count 10 : 3, 3, 2 grow_ball + 2 tests.
DEFAULT_WEIGHTS = {"lane_race": 3, "strings": 3, "grow_ball": 1}
# Un titre (sans le suffixe « | Simulation ») déjà utilisé dans les RECENT_TITLES dernières vidéos du journal
# n'est repris que s'il n'y a pas d'autre candidate : des titres identiques d'un jour à l'autre font passer
# les Shorts pour des doublons.
RECENT_TITLES = int(os.environ.get("RECENT_TITLES", 18))
# Créneau « test » (1 par jour par défaut) : une mécanique qui ne marche pas encore, ou une nouveauté,
# tournante d'un jour à l'autre pour garder de la variété sans tirer le lot vers le bas.
TEST_POOL = ["rings_escape", "merge_balls", "color_escape", "grow_ball", "bounce_spawn", "melody_bounce"]


def base_title(t):
    """Titre sans le suffixe ajouté par retention.short_title (« | Simulation »…)."""
    return (t or "").split(" | ")[0].strip().lower()


def _jsonable(o):
    if hasattr(o, "item"):
        return o.item()
    if isinstance(o, (set, tuple)):
        return list(o)
    return str(o)


def load_log():
    if os.path.exists(LOG):
        with open(LOG) as f:
            return json.load(f)
    return []


def save_log(entries):
    os.makedirs(os.path.dirname(LOG), exist_ok=True)
    with open(LOG, "w") as f:
        json.dump(entries, f, indent=1, default=_jsonable, ensure_ascii=False)


def quotas(count, weights, cap_count=None):
    """Répartit `count` vidéos selon les poids, chaque mécanique plafonnée à MAX_SHARE de `cap_count` (le lot entier)."""
    n_all = cap_count or count
    cap = max(1, math.floor(n_all * MAX_SHARE)) if n_all >= 10 else max(1, math.ceil(n_all * 0.4))
    names = [n for n in weights if weights[n] > 0]
    if cap * len(names) < count:
        raise SystemExit(f"Impossible : {len(names)} mécaniques x {cap} max < {count} vidéos. Ajouter des mécaniques.")
    total = sum(weights[n] for n in names)
    q = {n: min(cap, int(count * weights[n] / total)) for n in names}
    while sum(q.values()) < count:
        n = max((n for n in names if q[n] < cap), key=lambda n: weights[n] / total * count - q[n])
        q[n] += 1
    return q


RET = dict(on=True)        # mode rétention (consignes du 2026-11-03), par défaut ; --classic pour l'ancien format


def _setup():
    if RET["on"]:
        lo, hi = ret.BATCH_WINDOW
        ret.apply_window(lo, hi, (lo + hi) / 2)


def _params(name, seed, theme=None):
    p = MECHANICS[name].sample(np.random.default_rng(seed))
    if RET["on"]:
        ret.patch_params(p, *ret.BATCH_WINDOW)
        if theme and not p["theme"].get("flat"):      # la presse garde son fond noir
            p["theme"] = dict(next(t for t in ret.THEMES if t["name"] == theme))
    return p


def _simulate(job):
    name, seed = job
    _setup()
    m = MECHANICS[name]
    try:
        tl = m.simulate(seed, _params(name, seed))
    except Exception as e:     # une candidate cassée ne bloque pas le lot
        return dict(mechanic=name, seed=seed, ok=False, error=repr(e))
    if tl is None:
        return dict(mechanic=name, seed=seed, ok=False)
    return dict(mechanic=name, seed=seed, ok=True, score=float(m.score(tl)), title=tl.title,
                duration=(tl.duration + ret.SLOW_SIM * (1 / ret.SLOW_SPEED - 1)) if RET["on"] else
                tl.duration + END_CARD + SLOW_SIM * (1 / SLOW_SPEED - 1), metrics=tl.metrics)


def _init(on):
    RET["on"] = on


def _render(job):
    name, seed, path, fps, sfx, theme, hook_type, k = job
    _setup()
    m = MECHANICS[name]
    p = _params(name, seed, theme)
    if sfx:
        p["sfx"] = sfx
    tl = m.simulate(seed, p)
    hook = None
    if RET["on"]:
        hook = ret.hook_for(tl, hook_type)
        el = render(tl, path, fps=fps, log=lambda *_: None,
                    retention=dict(hook=hook, zoom=0.07, bed=True, slow_sim=ret.SLOW_SIM, slow_speed=ret.SLOW_SPEED))
    else:
        el = render(tl, path, fps=fps, log=lambda *_: None)
    rng = np.random.default_rng(seed + 3)
    descs, tags = m.DESCRIPTIONS, m.HASHTAGS
    if isinstance(descs, dict):          # textes propres à la série d'objets (planètes, chats…)
        descs = descs[tl.params["objects"]]
    if isinstance(tags, dict):
        tags = tags[tl.params["objects"]]
    desc = descs[rng.integers(len(descs))].format(**tl.params)
    desc = ret.short_description(desc, tags) if RET["on"] else f"{desc} {' '.join(tags)}"
    first_comment = m.comment(tl, rng) if hasattr(m, "comment") else ""
    slow = ret.SLOW_SIM * (1 / ret.SLOW_SPEED - 1) if RET["on"] else SLOW_SIM * (1 / SLOW_SPEED - 1)
    return dict(render_s=round(el, 1), params=tl.params, description=desc, first_comment=first_comment,
                finale_s=tl.finale_frame / 60 + slow, hook=hook, hook_type=hook_type,
                title=ret.short_title(tl.title, k) if RET["on"] else tl.title)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--date", required=True)
    ap.add_argument("--count", type=int, default=6)   # 6 par jour depuis le lot du 21/12 (choix de vassili du 14/12)
    ap.add_argument("--candidates", type=int, default=15)
    ap.add_argument("--fps", type=int, default=60)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) // 2))
    ap.add_argument("--weights", default="", help="poids des mécaniques ; vide = DEFAULT_WEIGHTS (les autres à 0)")
    ap.add_argument("--tests", type=int, default=2, help="vidéos « test » par lot, tirées dans TEST_POOL selon la date")
    ap.add_argument("--test-pool", default="", help="mécaniques du créneau test (ex. color_takeover,rings_escape)")
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--index-start", type=int, default=1)
    ap.add_argument("--sfx", default="", help="packs sonores imposés, en cycle (ex. meow,boing,classic)")
    ap.add_argument("--classic", action="store_true", help="ancien format (28-38 s, carton de fin, pas d'accroche)")
    args = ap.parse_args()
    RET["on"] = not args.classic
    _setup()

    if args.weights:
        weights = {n: 1.0 for n in MECHANICS}
        for kv in filter(None, args.weights.split(",")):
            k, v = kv.split("=")
            weights[k] = float(v)
    else:
        weights = {n: float(DEFAULT_WEIGHTS.get(n, 0)) for n in MECHANICS}
    n_tests = min(max(0, args.tests), max(0, args.count - 1))
    q = quotas(args.count - n_tests, weights, cap_count=args.count) if args.count - n_tests > 0 else {}
    if n_tests:
        pool = [m for m in (args.test_pool.split(",") if args.test_pool else TEST_POOL) if m in MECHANICS]
        day = int(np.datetime64(args.date, "D").astype(int))
        # rotation par date : chaque mécanique du pool revient tous les len(pool) jours
        for t in range(n_tests):
            m = pool[(day * n_tests + t) % len(pool)]
            q[m] = q.get(m, 0) + 1
    print("Mix :", ", ".join(f"{n}={k}" for n, k in q.items() if k))
    base = args.seed if args.seed is not None else int(hashlib.sha1(args.date.encode()).hexdigest()[:7], 16)
    ratio = args.candidates / args.count * (3 if RET["on"] else 1)   # fenêtre courte : 2 à 4 fois moins de candidates valides
    jobs = []
    for i, (n, k) in enumerate(q.items()):
        for j in range(max(k + 1, math.ceil(k * ratio))):
            jobs.append((n, base + 1000 * i + j))
    t0 = time.time()
    with Pool(os.cpu_count() or 2, initializer=_init, initargs=(RET["on"],)) as pool:
        res = pool.map(_simulate, jobs)
    print(f"{len(jobs)} candidates simulées en {time.time() - t0:.0f}s ; {sum(r['ok'] for r in res)} valides")
    for r in res:
        if r.get("error"):
            print("  erreur :", r["mechanic"], r["seed"], r["error"])

    chosen = []
    used_titles = {base_title(e.get("title")) for e in load_log()[-RECENT_TITLES:]}
    for n, k in q.items():
        ok = sorted((r for r in res if r["ok"] and r["mechanic"] == n), key=lambda r: -r["score"])
        # Éviter un titre identique dans le lot ou dans les derniers jours quand c'est possible.
        pick = []
        for r in ok:
            if len(pick) < k and base_title(r["title"]) not in used_titles:
                pick.append(r)
                used_titles.add(base_title(r["title"]))
        pick += [r for r in ok if r not in pick][: k - len(pick)]
        chosen += pick
    if len(chosen) < args.count:
        print(f"Attention : seulement {len(chosen)} candidates valides pour {args.count} demandées.")
    # Mélanger l'ordre pour ne jamais enchaîner deux fois la même mécanique si possible.
    rng = np.random.default_rng(base)
    order = []
    pool_ = list(rng.permutation(len(chosen)))
    while pool_:
        idx = next((i for i in pool_ if not order or chosen[i]["mechanic"] != chosen[order[-1]]["mechanic"]), pool_[0])
        order.append(idx)
        pool_.remove(idx)
    chosen = [chosen[i] for i in order]

    sfx_cycle = [x for x in args.sfx.split(",") if x]
    if not sfx_cycle:     # sons doux : chaque instrument revient le moins souvent possible dans le lot, ordre mélangé
        sfx_cycle = ["soft:" + i for i in rng.permutation(sorted(audio.SOFT) + ["bloop"])]   # bloop validé par vassili le 29/10 : 2 fois dans le cycle
    out_dir = os.path.join(ROOT, "out", args.date)
    os.makedirs(out_dir, exist_ok=True)
    # Variété (consignes du 03/11) : palette, type d'accroche et son changent d'une vidéo à l'autre (cycles décalés).
    themes = [t["name"] for t in ret.THEMES]
    themes = [themes[i] for i in rng.permutation(len(themes))]
    hooks = [ret.HOOK_TYPES[i] for i in rng.permutation(len(ret.HOOK_TYPES))]
    rjobs = []
    for k, r in enumerate(chosen):
        r["id"] = f"{args.date}-{args.index_start + k:02d}-{r['mechanic']}"
        r["file"] = f"out/{args.date}/{r['id']}.mp4"
        sfx = sfx_cycle[k % len(sfx_cycle)] if sfx_cycle else None
        rjobs.append((r["mechanic"], r["seed"], os.path.join(ROOT, r["file"]), args.fps, sfx,
                      themes[k % len(themes)] if RET["on"] else None, hooks[k % len(hooks)], k))
    t0 = time.time()
    with Pool(args.workers, initializer=_init, initargs=(RET["on"],)) as pool:
        rres = pool.map(_render, rjobs)
    total = time.time() - t0
    print(f"{len(rjobs)} vidéos rendues en {total:.0f}s ({total / max(1, len(rjobs)):.0f}s par vidéo en moyenne, {args.workers} en parallèle)")

    log = load_log()
    recent = {ret.combo(e) for e in log[-30:]}
    qc_dir = os.path.join(out_dir, "qc")
    for r, rr in zip(chosen, rres):
        path = os.path.join(ROOT, r["file"])
        if RET["on"]:
            ok, d = ret.check(path, rr["finale_s"])
            check = dict(ok=ok, problems=[k for k, v in d.items() if v is False], duration=d["duration"],
                         size_mb=d["size_mb"], size_bytes=os.path.getsize(path), details=d)
            r["title"] = rr["title"]
        else:
            check = qc.probe(path)
        sheet = qc.contact_sheet(path, os.path.join(qc_dir, r["id"] + ".jpg"), rr["finale_s"])
        status = "rendered" if check["ok"] else "qc_failed"
        print(f"  {r['id']}  {check['duration']:.1f}s  {check['size_mb']:.1f} Mo  score {r['score']:.2f}  {status}  « {r['title']} »"
              + ("" if check["ok"] else f"  PROBLÈME: {check['problems']}"))
        log.append(dict(
            id=r["id"], mechanic=r["mechanic"], seed=r["seed"], params=rr["params"], title=r["title"],
            description=rr["description"], first_comment=rr["first_comment"], duration=round(check["duration"], 2), file=r["file"],
            url=RAW + r["file"], size_bytes=check["size_bytes"], score=round(r["score"], 3), metrics=r["metrics"],
            render_s=rr["render_s"], fps=args.fps, scheduled_at=None, metricool_id=None, status=status,
            qc_sheet=os.path.relpath(sheet, ROOT) if sheet else None, created=args.date,
        ))
        if RET["on"]:
            log[-1]["retention"] = dict(hook=rr["hook"], hook_type=rr["hook_type"], checks=check["details"])
            if ret.combo(log[-1]) in recent:
                print(f"  attention : {r['id']} reprend une combinaison des 30 dernières vidéos")
    save_log(log)


if __name__ == "__main__":
    main()
