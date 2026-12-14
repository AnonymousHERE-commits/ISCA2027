"""Run evaluation and paired comparison reports (JSON + Markdown)."""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

from .detection_metrics import summarize
from .events import episode_events, hazard_position_errors
from .statistics import holm, mcnemar_exact, paired_bootstrap, wilson
from .timing import timing_summary
from .trace import Run, load

DEFAULT_EVAL = {"target": "either", "iou_thr": 0.5, "score_thr": 0.35, "vis_min": 0.1, "h_min": 10.0, "k": 2, "n": 3}


def evaluate_run(run_dir: str, cfg: Optional[Dict[str, Any]] = None, write: bool = True) -> Dict[str, Any]:
    c = dict(DEFAULT_EVAL)
    c.update(cfg or {})
    run = load(run_dir)
    frames = run.eval_frames(0)
    det = summarize(frames, score_thr=c["score_thr"], vis_min=c["vis_min"], iou_thr=c["iou_thr"], target=c["target"],
                    min_visible_height=c["h_min"]) if frames else None
    ev = episode_events(run, 0, c["vis_min"], c["h_min"], c["k"], c["n"], c["target"], c["iou_thr"], c["score_thr"])
    tm = timing_summary(run)
    out = {"run_id": run.run_id, "scenario_id": run.scenario_id, "comparator": run.comparator,
           "mode": run.manifest.get("mode"), "family": (run.scenario or {}).get("family"),
           "factors": (run.scenario or {}).get("factors"), "eval_config": c, "detection": det, "events": ev,
           "timing": tm, "hazard_positions": hazard_position_errors(run)}
    if write:
        Path(run_dir, "metrics.json").write_text(json.dumps(out, indent=2, default=str) + "\n")
        Path(run_dir, "report.md").write_text(run_markdown(out))
    return out


def _fmt(x, nd=3):
    if x is None:
        return "–"
    if isinstance(x, float):
        return f"{x:.{nd}f}"
    return str(x)


def run_markdown(m: Dict[str, Any]) -> str:
    p = m["events"].get("primary", {}) or {}
    t = m["timing"]
    lines = [f"# Run {m['run_id']}", "",
             f"* scenario `{m['scenario_id']}` ({m.get('family')}), comparator **{m['comparator']}**, mode {m.get('mode')}",
             f"* factors: `{json.dumps(m.get('factors'), sort_keys=True)}`", "",
             "## Primary pedestrian", "", "| event | value |", "|---|---|"]
    for k in ("trigger_s", "first_visible_s", "first_detected_s", "first_reliable_s", "reliable_available_s",
              "detection_delay_s", "decision_delay_s", "gap_at_reliable_m", "brake_onset_s", "gap_at_brake_m",
              "min_separation_m", "collision", "impact_speed_mps"):
        lines.append(f"| {k} | {_fmt(p.get(k))} |")
    peds = m["events"].get("pedestrians") or {}
    if len(peds) > 1:
        lines += ["", "## Every hazard pedestrian", "",
                  "| pedestrian | trigger s | first reliable s | min separation m | at s | contact | impact speed m/s |",
                  "|---|---|---|---|---|---|---|"]
        for name, r in peds.items():
            lines.append(f"| {name} | {_fmt(r.get('trigger_s'), 2)} | {_fmt(r.get('first_reliable_s'), 2)} | "
                         f"{_fmt(r.get('min_separation_m'), 2)} | {_fmt(r.get('t_min_separation_s'), 2)} | "
                         f"{'yes' if r.get('collision') else 'no'} | {_fmt(r.get('impact_speed_mps'), 2)} |")
    hp = m.get("hazard_positions")
    if hp:
        lines += ["", "## Where the controller placed the pedestrians", "",
                  "Nearest hazard (within 3 m) to each pedestrian every 0.1 s, by true gap from the bumper; the first "
                  "band is the road the bonnet hides from the camera.  In path: overlapping the ego's width.", "",
                  "| true gap | samples | matched | gap error mean / rms m | lateral error mean / rms m | "
                  "in path | in path with a relevant hazard |", "|---|---|---|---|---|---|---|"]
        for band, r in hp.items():
            lines.append(f"| {band} | {r['samples']} | {r['matched']} | {_fmt(r['gap_err_mean_m'], 2)} / "
                         f"{_fmt(r['gap_err_rms_m'], 2)} | {_fmt(r['lat_err_mean_m'], 2)} / {_fmt(r['lat_err_rms_m'], 2)} | "
                         f"{r['in_path']} | {r['in_path_relevant']} |")
    lines += ["", f"False brakes: {m['events'].get('false_brakes')}; MRM entries: {m['events'].get('mrm_entries')}", "",
              "## Perception path", "", f"* offered {t['offered']}, coverage {_fmt(t['coverage'])}, "
              f"drop rate {_fmt(t['drop_rate'])}, fault rate {_fmt(t['fault_rate'])}", "",
              "| interval (ms) | n | p50 | p95 | p99 | max |", "|---|---|---|---|---|---|"]
    for k, s in (t.get("intervals_ms") or {}).items():
        lines.append(f"| {k} | {s['n']} | {_fmt(s['p50'])} | {_fmt(s['p95'])} | {_fmt(s['p99'])} | {_fmt(s['max'])} |")
    oa = t.get("observation_age_ms")
    if oa:
        lines.append(f"| observation age at control | {oa['n']} | {_fmt(oa['p50'])} | {_fmt(oa['p95'])} | "
                     f"{_fmt(oa['p99'])} | {_fmt(oa['max'])} |")
    d = m.get("detection")
    if d:
        lines += ["", "## Detection on this run's frames", "", "| coverage | frames | AP50 | MR-2 | recall heavy | recall all |",
                  "|---|---|---|---|---|---|"]
        for cov in ("completed", "offered"):
            r = d[cov]["recall"]
            lines.append(f"| {cov} | {d[cov]['frames']} | {_fmt(d[cov]['AP50'])} | {_fmt(d[cov]['MR-2'])} | "
                         f"{_fmt((r.get('vis:heavy') or {}).get('recall'))} | {_fmt((r.get('all') or {}).get('recall'))} |")
    return "\n".join(lines) + "\n"


# --------------------------------------------------------------------------- comparisons

PAIRED_METRICS = {
    # name: (extractor, direction for "b better than a")
    "detection_delay_s": (lambda e: e["events"]["primary"].get("detection_delay_s"), "lower"),
    "decision_delay_s": (lambda e: e["events"]["primary"].get("decision_delay_s"), "lower"),
    "gap_at_reliable_m": (lambda e: e["events"]["primary"].get("gap_at_reliable_m"), "higher"),
    "brake_after_visible_s": (lambda e: e["events"]["primary"].get("brake_after_visible_s"), "lower"),
    "min_separation_m": (lambda e: e["events"]["primary"].get("min_separation_m"), "higher"),
    "impact_speed_mps": (lambda e: e["events"]["primary"].get("impact_speed_mps"), "lower"),
    "observation_age_p50_ms": (lambda e: (e["timing"].get("observation_age_ms") or {}).get("p50"), "lower"),
}


def compare(metrics: Sequence[Dict[str, Any]], baseline: str, n_boot: int = 10000, alpha: float = 0.05,
            seed: int = 0) -> Dict[str, Any]:
    """Pair every comparator with ``baseline`` by scenario id and test each declared metric."""
    by = defaultdict(dict)
    for m in metrics:
        by[m["comparator"]][m["scenario_id"]] = m
    if baseline not in by:
        raise ValueError(f"baseline {baseline!r} not among comparators {sorted(by)}")
    out: Dict[str, Any] = {"baseline": baseline, "comparisons": {}}
    for comp, runs in by.items():
        if comp == baseline:
            continue
        ids = sorted(set(runs) & set(by[baseline]))
        res: Dict[str, Any] = {"pairs": len(ids), "metrics": {}}
        for name, (fn, better) in PAIRED_METRICS.items():
            a = [fn(by[baseline][i]) for i in ids]
            b = [fn(runs[i]) for i in ids]
            pr = paired_bootstrap(a, b, n_boot, alpha, seed)
            res["metrics"][name] = dict(pr.to_dict(), better=better)
        ca = [bool(by[baseline][i]["events"]["primary"].get("collision")) for i in ids]
        cb = [bool(runs[i]["events"]["primary"].get("collision")) for i in ids]
        res["collision"] = {"baseline": {"k": sum(ca), "n": len(ca), "wilson": wilson(sum(ca), len(ca))},
                            "comparator": {"k": sum(cb), "n": len(cb), "wilson": wilson(sum(cb), len(cb))},
                            "mcnemar": mcnemar_exact(ca, cb)}
        da = [by[baseline][i]["events"]["primary"].get("first_reliable_s") is not None for i in ids]
        db = [runs[i]["events"]["primary"].get("first_reliable_s") is not None for i in ids]
        res["reliably_detected"] = {"baseline": sum(da), "comparator": sum(db), "mcnemar": mcnemar_exact(da, db)}
        out["comparisons"][comp] = res
    return out


def compare_markdown(c: Dict[str, Any]) -> str:
    lines = [f"# Paired comparison against `{c['baseline']}`", ""]
    for comp, r in c["comparisons"].items():
        lines += [f"## {comp} ({r['pairs']} paired episodes)", "",
                  "| metric | baseline | comparator | diff (b-a) | 95% CI | excluded | better |", "|---|---|---|---|---|---|---|"]
        for name, s in r["metrics"].items():
            lines.append(f"| {name} | {_fmt(s['mean_a'])} | {_fmt(s['mean_b'])} | {_fmt(s['mean_diff'])} | "
                         f"[{_fmt(s['ci_low'])}, {_fmt(s['ci_high'])}] | {s['n_excluded']} | {s['better']} |")
        col = r["collision"]
        lines += ["", f"Collisions: baseline {col['baseline']['k']}/{col['baseline']['n']}, comparator "
                      f"{col['comparator']['k']}/{col['comparator']['n']}, exact McNemar p = "
                      f"{_fmt(col['mcnemar']['p_value'])}.", ""]
    return "\n".join(lines) + "\n"


def evaluate_many(run_dirs: Iterable[str], cfg: Optional[Dict[str, Any]] = None) -> List[Dict[str, Any]]:
    return [evaluate_run(d, cfg) for d in run_dirs]
