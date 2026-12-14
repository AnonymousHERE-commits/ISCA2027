"""Campaign report: the decision chain of every run taken apart link by link and set beside the
theory -- the instrument for reading a campaign precisely.

For every run of the occluded-crossing family, on the simulation clock relative to the hazard
pedestrian's emergence (measured trigger + the geometry's emergence time)::

    emergence -vis-> first visible -det-> first reliable -lat-> result usable -ctl-> brake onset
    |<------------------------------- decision delay  delta ------------------------------->|

=====  =====================================================================  ===========
link   interval                                                               owner
=====  =====================================================================  ===========
vis    emergence -> first frame with visible share >= ``vis_min`` (truth)      the scene
det    first visible -> k-of-n confirmation on the detector's own outputs      detector
lat    capture of the confirming frame -> its result usable (B4, sim clock)    perception
ctl    result usable -> first BRAKE tick (tracker verdict, trigger, tick)      controller
=====  =====================================================================  ===========

Beside them, from :mod:`splicev_hil.theory` (labelled *theory*; never a measurement):
``delta*``, the latest brake onset after emergence without contact for the controller's braking
at its 50 Hz rate; ``budget = delta* - delta``; and the margin the theory predicts for the
measured onset with full braking.  ``residual`` = measured minimum separation - prediction:
where the budget is small the controller brakes fully and the residual is the plant's share
(vehicle model vs Gazebo); with budget to spare the controller plans a gentler stop at its buffer
distance, and the residual is negative by design.

Per comparator and timing mode, detection quality is recomputed on the pooled frames of all its
runs (AP50, MR-2, recall by visibility) and latency percentiles on the pooled per-frame
intervals, so they are exact for the campaign, not averages of per-run percentiles.
"""
from __future__ import annotations

import csv
import json
import math
from collections import OrderedDict, defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

from .. import theory as th
from .detection_metrics import summarize
from .report import DEFAULT_EVAL, evaluate_run
from .statistics import wilson
from .timing import interval_values, stats
from .trace import load

LINKS = ("vis", "det", "lat", "ctl")
CELL_KEYS = ("comparator", "latency_mode", "v_kmh", "ttc_s", "scene", "lighting")
THEORY_FAMILIES = ("occluded_crossing", "crowd_crossing")


def scene_label(family: Optional[str], f: Dict[str, Any]) -> Optional[str]:
    """The scene factor of a cell: the overlap level of an occluded crossing; the group, the
    counter-flow and the spacing of a crowd."""
    if family == "crowd_crossing":
        return f"crowd {f.get('group')}+{f.get('counter')} {f.get('spacing')}"
    return f.get("overlap")
LATENCY = (("sim_resolution", "B4"), ("host_infer", "inference"), ("host_callback_result", "B3"),
           ("device_service", "B1"), ("board_response", "B2"))
SUMMARY = ("vis", "det", "lat", "ctl", "delta", "delta_star", "budget", "min_sep_m", "margin_pred_m", "residual_m")


def find_runs(paths: Iterable[str]) -> List[Path]:
    """Run directories among ``paths``: run directories themselves, or directories holding them."""
    out: List[Path] = []
    for p in map(Path, paths):
        if (p / "run_manifest.json").exists():
            out.append(p)
        elif p.is_dir():
            out += sorted(d for d in p.iterdir() if (d / "run_manifest.json").exists())
    return out


def _sub(a: Optional[float], b: Optional[float]) -> Optional[float]:
    return None if a is None or b is None else float(a) - float(b)


class TheoryCache:
    """Theory quantities per scenario (comparators share scenarios, so each is computed once)."""

    def __init__(self, braking: Optional[th.BrakingModel] = None):
        self.braking = braking or th.BrakingModel(control_hz=50.0)
        self._cache: Dict[str, Optional[Dict[str, Any]]] = {}

    def get(self, run_dir: Path, scenario_id: str) -> Optional[Dict[str, Any]]:
        if scenario_id not in self._cache:
            self._cache[scenario_id] = self._compute(run_dir)
        return self._cache[scenario_id]

    def _compute(self, run_dir: Path) -> Optional[Dict[str, Any]]:
        f = run_dir / "scenario.json"
        if not f.exists():
            return None
        d = json.loads(f.read_text())
        if d.get("family") not in THEORY_FAMILIES:
            return None
        from ..scenarios.spec import ScenarioSpec
        spec = ScenarioSpec.from_dict(d)
        try:
            cr = th.Crossing.from_spec(spec, "ped_1")
            em = th.emergence(spec, "ped_1")
            if d.get("family") == "crowd_crossing":    # every hazard, on ped_1's clock
                crossings = th.hazard_crossings(spec, "ped_1")
                ds, binding = th.critical_delay_hazards(spec, self.braking, "ped_1")
            else:                                      # the declared crossing of ped_1
                crossings = {"ped_1": cr}
                ds, binding = th.critical_delay(cr, self.braking), "ped_1"
        except (StopIteration, ValueError):
            return None
        return {"crossing": cr, "crossings": crossings, "profile": self.braking.profile(cr.v), "t_emerge": em.t_emerge,
                "vis_theory": em.t_visible - em.t_emerge, "delta_star": ds, "binding": binding, "seed": d.get("seed")}


def run_row(run_dir: str, eval_cfg: Optional[Dict[str, Any]] = None, theory: Optional[TheoryCache] = None,
            cached: bool = False) -> Dict[str, Any]:
    """One run: identity, measured event times, the four links, outcome, theory, latency medians.
    The run is evaluated afresh (``metrics.json`` rewritten) unless ``cached`` and present."""
    d = Path(run_dir)
    theory = theory or TheoryCache()
    mp = d / "metrics.json"
    m = json.loads(mp.read_text()) if cached and mp.exists() else evaluate_run(str(d), eval_cfg)
    man = json.loads((d / "run_manifest.json").read_text())
    p = (m.get("events") or {}).get("primary") or {}
    f = m.get("factors") or {}
    tm = m.get("timing") or {}
    row: Dict[str, Any] = OrderedDict(
        run_id=m.get("run_id"), comparator=m.get("comparator"), latency_mode=man.get("latency_mode") or m.get("mode"),
        scenario_id=m.get("scenario_id"), v_kmh=f.get("ego_speed_kmh"), ttc_s=f.get("ttc_s"),
        overlap=f.get("overlap"), scene=scene_label(m.get("family"), f), lighting=f.get("lighting"), seed=None)
    for k in ("trigger_s", "first_visible_s", "first_reliable_s", "reliable_available_s", "brake_onset_s"):
        row[k] = p.get(k)
    th_s = theory.get(d, str(m.get("scenario_id"))) if m.get("family") in THEORY_FAMILIES else None
    emerge = None
    if th_s is not None:
        row["seed"] = th_s["seed"]
        if p.get("trigger_s") is not None:
            emerge = p["trigger_s"] + th_s["t_emerge"]
    row["emergence_s"] = emerge
    row["vis"] = _sub(p.get("first_visible_s"), emerge)
    row["det"] = _sub(p.get("first_reliable_s"), p.get("first_visible_s"))
    row["lat"] = _sub(p.get("reliable_available_s"), p.get("first_reliable_s"))
    row["ctl"] = _sub(p.get("brake_onset_s"), p.get("reliable_available_s"))
    row["delta"] = _sub(p.get("brake_onset_s"), emerge)
    # the outcome over every hazard pedestrian (occluded_crossing: ped_2 walks behind ped_1)
    allh = (m.get("events") or {}).get("all_hazards") or {}
    row["min_sep_m"] = allh.get("min_separation_m", p.get("min_separation_m"))
    row["contact"] = allh.get("collision", p.get("collision"))
    row["impact_mps"] = allh.get("impact_speed_mps", p.get("impact_speed_mps"))
    row["nearest"] = allh.get("nearest")
    row["false_brakes"] = (m.get("events") or {}).get("false_brakes")
    row["coverage"] = tm.get("coverage")
    row["vis_theory"] = th_s["vis_theory"] if th_s else None
    ds = th_s["delta_star"] if th_s else None
    row["delta_star"] = ds if ds is not None and math.isfinite(ds) else None
    row["binding"] = th_s["binding"] if th_s else None
    row["budget"] = _sub(row["delta_star"], row["delta"])
    pred = None
    if th_s and row["delta"] is not None and th_s["crossings"]:
        pred = min(th.outcome(c, theory.braking, row["delta"], th_s["profile"])["margin_m"]
                   for c in th_s["crossings"].values())
    row["margin_pred_m"] = pred
    row["residual_m"] = _sub(row["min_sep_m"], pred)
    iv = tm.get("intervals_ms") or {}
    for key, label in LATENCY:
        row[f"{label}_p50_ms"] = (iv.get(key) or {}).get("p50")
    row["usable_p50_ms"] = (iv.get("usable") or {}).get("p50")
    row["visible_before_trigger"] = p.get("visible_before_trigger")
    row["detected_before_trigger"] = p.get("detected_before_trigger")
    return row


def _agg(x: Sequence[Optional[float]]) -> Optional[Dict[str, float]]:
    a = np.array([v for v in x if v is not None], dtype=np.float64)
    if a.size == 0:
        return None
    return {"n": int(a.size), "mean": float(a.mean()), "sd": float(a.std(ddof=1)) if a.size > 1 else 0.0,
            "min": float(a.min()), "max": float(a.max())}


def _key(row: Dict[str, Any], keys: Sequence[str]) -> Tuple:
    return tuple(row.get(k) for k in keys)


def cells(rows: Sequence[Dict[str, Any]], keys: Sequence[str] = CELL_KEYS) -> List[Dict[str, Any]]:
    """Rows grouped by comparator, timing mode and scenario cell (the seeds of a cell together)."""
    groups: Dict[Tuple, List[Dict[str, Any]]] = defaultdict(list)
    for r in rows:
        groups[_key(r, keys)].append(r)
    out = []
    for k in sorted(groups, key=lambda t: tuple("" if v is None else str(v) for v in t)):
        g = groups[k]
        contacts = [bool(r["contact"]) for r in g if r["contact"] is not None]
        c: Dict[str, Any] = OrderedDict(zip(keys, k))
        c["n"] = len(g)
        c["contacts"] = sum(contacts)
        c["contact_ci"] = wilson(sum(contacts), len(contacts)) if contacts else (None, None)
        for f in SUMMARY:
            c[f] = _agg([r.get(f) for r in g])
        out.append(c)
    return out


def pooled(run_dirs: Sequence[Path], rows: Sequence[Dict[str, Any]], eval_cfg: Optional[Dict[str, Any]] = None
           ) -> List[Dict[str, Any]]:
    """Per comparator and timing mode: contacts, detection on the pooled frames, pooled latency."""
    c = dict(DEFAULT_EVAL)
    c.update(eval_cfg or {})
    by: Dict[Tuple, List[int]] = defaultdict(list)
    for i, r in enumerate(rows):
        by[(r["comparator"], r["latency_mode"])].append(i)
    out = []
    for (comp, lm), idx in sorted(by.items(), key=lambda kv: (str(kv[0][0]), str(kv[0][1]))):
        frames, lat = [], defaultdict(list)
        for i in idx:
            run = load(str(run_dirs[i]))
            frames += run.eval_frames(0)
            for k, v in interval_values(run).items():
                lat[k] += v
        det = summarize(frames, score_thr=c["score_thr"], vis_min=c["vis_min"], iou_thr=c["iou_thr"],
                        target=c["target"], min_visible_height=c["h_min"]) if frames else None
        contacts = [bool(rows[i]["contact"]) for i in idx if rows[i]["contact"] is not None]
        out.append({"comparator": comp, "latency_mode": lm, "runs": len(idx), "contacts": sum(contacts),
                    "contact_ci": wilson(sum(contacts), len(contacts)) if contacts else (None, None),
                    "detection": det, "latency_ms": {k: stats(v) for k, v in lat.items() if v}})
    return out


# --------------------------------------------------------------------------- formatting

def _ms(x: Optional[float]) -> str:
    return "–" if x is None else f"{1e3 * x:.0f}"


def _m(x: Optional[float]) -> str:
    return "–" if x is None else f"{x:.3f}"


def _ms_agg(a: Optional[Dict[str, float]]) -> str:
    if a is None:
        return "–"
    return f"{1e3 * a['mean']:.0f} ± {1e3 * a['sd']:.0f}" if a["n"] > 1 else f"{1e3 * a['mean']:.0f}"


def _m_agg(a: Optional[Dict[str, float]]) -> str:
    if a is None:
        return "–"
    return f"{a['mean']:.3f} ± {a['sd']:.3f}" if a["n"] > 1 else f"{a['mean']:.3f}"


def _ci(k: int, n: int, ci) -> str:
    lo, hi = ci
    return f"{k}/{n}" + ("" if lo is None else f" [{lo:.2f}, {hi:.2f}]")


def _pct(s: Optional[Dict[str, float]]) -> str:
    return "–" if not s else f"{s['p50']:.2f} / {s['p99']:.2f}"


def strata_markdown(pool: Sequence[Dict[str, Any]]) -> str:
    """Recall at the score threshold per stratum, pooled over each comparator's frames."""
    rec = [((p["detection"] or {}).get("completed") or {}).get("recall") or {} for p in pool]
    keys = sorted({k for r in rec for k in r}, key=lambda k: (k.split(":")[0] != "all", k.split(":")[0] != "reachable", k))
    if not keys:
        return ""
    lines = ["| stratum | " + " | ".join(f"{p['comparator']} ({p['latency_mode']})" for p in pool) + " |",
             "|---|" + "---|" * len(pool)]
    for k in keys:
        cells = []
        for r in rec:
            v = r.get(k) or {}
            cells.append("–" if not v.get("n") else f"{v['recall']:.3f} ({v['hits']}/{v['n']})")
        lines.append(f"| {k} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def comparators_markdown(pool: Sequence[Dict[str, Any]]) -> str:
    lines = ["| comparator | timing | runs | contacts [95% CI] | AP50 | MR-2 | recall reachable | recall heavy | "
             "usable latency p50 / p99 (ms) | inference | B1 device | B2 board |", "|---" * 12 + "|"]
    for p in pool:
        d = (p["detection"] or {}).get("completed") or {}
        r = d.get("recall") or {}
        L = p["latency_ms"]
        lines.append(f"| {p['comparator']} | {p['latency_mode']} | {p['runs']} | "
                     f"{_ci(p['contacts'], p['runs'], p['contact_ci'])} | {_m(d.get('AP50'))} | {_m(d.get('MR-2'))} | "
                     f"{_m((r.get('reachable') or {}).get('recall'))} | {_m((r.get('vis:heavy') or {}).get('recall'))} | "
                     f"{_pct(L.get('usable') or L.get('sim_resolution'))} | {_pct(L.get('host_infer'))} | "
                     f"{_pct(L.get('device_service'))} | {_pct(L.get('board_response'))} |")
    return "\n".join(lines)


def stages_markdown(pool: Sequence[Dict[str, Any]]) -> str:
    """The detectors' own stage split (p50 / p99 ms), where they report one."""
    names = sorted({k for p in pool for k in p["latency_ms"] if k.startswith("stage:")})
    if not names:
        return ""
    lines = ["| comparator | timing | " + " | ".join(n.split(":", 1)[1] for n in names) + " |",
             "|---|---|" + "---|" * len(names)]
    for p in pool:
        lines.append(f"| {p['comparator']} | {p['latency_mode']} | "
                     + " | ".join(_pct(p["latency_ms"].get(n)) for n in names) + " |")
    return "\n".join(lines)


def cells_markdown(cs: Sequence[Dict[str, Any]]) -> str:
    lines = ["| comparator | timing | km/h | TTC s | scene | light | n | contacts [95% CI] | vis | det | lat | ctl | "
             "δ | δ* theory | budget | min sep m | predicted m | residual m |", "|---" * 18 + "|"]
    for c in cs:
        lines.append(f"| {c['comparator']} | {c['latency_mode']} | {c['v_kmh']} | {c['ttc_s']} | {c['scene']} | "
                     f"{c['lighting']} | {c['n']} | {_ci(c['contacts'], c['n'], c['contact_ci'])} | "
                     + " | ".join(_ms_agg(c[f]) for f in ("vis", "det", "lat", "ctl", "delta", "delta_star", "budget"))
                     + " | " + " | ".join(_m_agg(c[f]) for f in ("min_sep_m", "margin_pred_m", "residual_m")) + " |")
    return "\n".join(lines)


def runs_markdown(rows: Sequence[Dict[str, Any]]) -> str:
    lines = ["| run | seed | vis | det | lat | ctl | δ | δ* | budget | min sep m | predicted m | contact |",
             "|---" * 12 + "|"]
    for r in rows:
        lines.append(f"| {r['run_id']} | {r['seed']} | " + " | ".join(
            _ms(r[f]) for f in ("vis", "det", "lat", "ctl", "delta", "delta_star", "budget"))
            + f" | {_m(r['min_sep_m'])} | {_m(r['margin_pred_m'])} | {'yes' if r['contact'] else 'no'} |")
    return "\n".join(lines)


HEADER = """# Campaign report

Times in ms on the simulation clock, relative to the hazard pedestrian's emergence; cells give
mean ± sd over seeds.  Links: **vis** emergence → first visible, **det** → k-of-n confirmation,
**lat** → result usable, **ctl** → first BRAKE tick; **δ** = brake onset after emergence.
*Theory* columns (δ*, predicted margin) come from `splicev_hil.theory` with the controller's
braking ({braking}); **budget** = δ* − δ; **residual** = measured − predicted minimum separation
(the plant's share where the controller brakes fully, i.e. small budget; negative by design
where it plans a gentler stop at its buffer distance).
"""


def report(paths: Iterable[str], eval_cfg: Optional[Dict[str, Any]] = None, out: Optional[str] = None,
           braking: Optional[th.BrakingModel] = None, pooled_metrics: bool = True, cached: bool = False
           ) -> Dict[str, Any]:
    """Evaluate (where needed) and report every run under ``paths``; writes ``campaign.md`` and
    ``campaign.csv`` to ``out`` when given.  Returns rows, cells and the pooled summary."""
    dirs = find_runs(paths)
    if not dirs:
        raise FileNotFoundError("no run directories (with run_manifest.json) under the given paths")
    cache = TheoryCache(braking)
    rows = [run_row(str(d), eval_cfg, cache, cached) for d in dirs]
    cs = cells(rows)
    pool = pooled(dirs, rows, eval_cfg) if pooled_metrics else []
    b = cache.braking
    rate = f"{b.control_hz:g} Hz" if b.control_hz else "continuous"
    md = [HEADER.format(braking=f"a_max {b.a_max:g} m/s², jerk {b.jerk:g} m/s³, lag τ {b.tau:g} s, {rate}")]
    if pool:
        md += ["## Comparators (pooled over their runs)", "", comparators_markdown(pool), ""]
        st = stages_markdown(pool)
        if st:
            md += ["Detector stages, p50 / p99 (ms), as the detector reports them:", "", st, ""]
        sm = strata_markdown(pool)
        if sm:
            md += ["Recall at the score threshold by stratum, pooled frames (hits / instances):", "", sm, ""]
    md += ["## Decision chain per cell", "", cells_markdown(cs), "", "## Runs", "", runs_markdown(rows), ""]
    text = "\n".join(md)
    if out:
        o = Path(out)
        o.mkdir(parents=True, exist_ok=True)
        (o / "campaign.md").write_text(text)
        with open(o / "campaign.csv", "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
        (o / "campaign.json").write_text(json.dumps({"cells": cs, "comparators": pool}, indent=2, default=str) + "\n")
    return {"rows": rows, "cells": cs, "comparators": pool, "markdown": text}
