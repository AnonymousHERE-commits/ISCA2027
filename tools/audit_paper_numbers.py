#!/usr/bin/env python3
"""Check current-manuscript arithmetic and source provenance.

Reads paper/metrics.json and, when present, checks paper/SPLICE-V.pdf against
its recorded SHA-256. Verifies printed-value relationships with explicit
rounding tolerances. This is not a reproduction of board execution, training,
accuracy, rail measurements, or the ROS 2/Gazebo demonstration.

Historical development-contract checks are retained in audit_contract_seed.py.
Writes evidence/audit/paper_numbers.json; exits nonzero on a failed check.
"""
from __future__ import annotations

from collections import Counter
import hashlib
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
METRICS = ROOT / "paper" / "metrics.json"
OUTPUT = ROOT / "evidence" / "audit" / "paper_numbers.json"


def main() -> int:
    raw = METRICS.read_bytes()
    data = json.loads(raw)
    checks: list[dict] = []

    def record(key, description, passed, *, expected=None, observed=None,
               tolerance=None, source=None, note="", status=None):
        row = {
            "id": key, "description": description,
            "status": status or ("PASS" if passed else "FAIL"),
            "source": source or {},
        }
        if expected is not None:
            row["expected"] = expected
        if observed is not None:
            row["observed"] = observed
        if tolerance is not None:
            row["absolute_tolerance"] = tolerance
        if note:
            row["note"] = note
        checks.append(row)

    def near(key, description, stated, calculated, tolerance, source, note=""):
        passed = (math.isfinite(float(stated))
                  and math.isfinite(float(calculated))
                  and abs(float(stated) - float(calculated)) <= tolerance + 1e-12)
        record(key, description, passed, expected=stated, observed=calculated,
               tolerance=tolerance, source=source, note=note)

    source = data["source"]
    record("schema", "Supported metrics schema", data["schema_version"] == 1,
           expected=1, observed=data["schema_version"])
    recorded_hash = source["sha256"]
    record("source_hash_format", "Manuscript SHA-256 is a 64-character hex digest",
           len(recorded_hash) == 64 and all(c in "0123456789abcdef" for c in recorded_hash))

    pdf = ROOT / "paper" / "SPLICE-V.pdf"
    if pdf.is_file():
        actual_hash = hashlib.sha256(pdf.read_bytes()).hexdigest()
        record("source_pdf", "Manuscript bytes match the recorded source hash",
               actual_hash == recorded_hash, expected=recorded_hash,
               observed=actual_hash, source={"file": "paper/SPLICE-V.pdf"})
        pdf_verification = "verified" if actual_hash == recorded_hash else "mismatch"
    else:
        record("source_pdf", "Manuscript source hash verification", False,
               status="SKIP", source={"file": "paper/SPLICE-V.pdf"},
               note="PDF is absent from this checkout; recorded digest has not been verified.")
        pdf_verification = "not_available"

    numerical_rows = (data["performance"] + data["operator_ledger"]
                      + data["resources"] + data["quality"] + data["pl_alternatives"])
    valid_sources = True
    for row in numerical_rows:
        page = row.get("source", {}).get("page")
        pages = page if isinstance(page, list) else [page]
        valid_sources &= all(isinstance(p, int) and 1 <= p <= source["pages"] for p in pages)
        valid_sources &= bool(row.get("provenance") or row.get("timing_provenance"))
    record("row_provenance", "Numeric rows retain page references and evidence classifications",
           valid_sources, observed=len(numerical_rows),
           note="Classifications describe the manuscript's evidence, not a new reproduction.")

    ops = data["operator_ledger"]
    groups = data["operator_ledger_10_groups"]
    ledger = data["ledger_totals"]
    ref8 = {"page": 11, "table": 8}
    raw_total = sum(row["model_ms"] for row in ops)
    near("ledger_reference", "Table 8 reference-array subtotal",
         ledger["reference_array_model_ms"], sum(row["model_ms"] for row in ops[:9]),
         .0005, ref8, "Times are independently rounded in the printed table.")
    near("ledger_full", "Table 8 full-array subtotal", ledger["split_array_model_ms"],
         raw_total, .0005, ref8)
    near("ledger_printed_sum", "Stored sum of printed operator times",
         ledger["sum_of_printed_entries_ms"], raw_total, 1e-10, ref8)
    record("ledger_group_count", "Ten figure groups preserve the operator ledger",
           len(groups) == 10, expected=10, observed=len(groups), source=ref8)
    near("ledger_group_sum", "Grouped and original operator totals agree",
         raw_total, sum(row["model_ms"] for row in groups), 1e-10, ref8)
    near("frame_cap", "Array service plus decode tail reproduces the rounded cap",
         ledger["paper_cap_ms"], raw_total + ledger["decode_tail_ms"], .0005,
         {"page": [7, 11], "equation": 9, "table": 8},
         "PL joins are hidden by useful array work and are not added twice.")

    perf = {row["id"]: row for row in data["performance"]}
    split = perf["split"]
    near("frame_cap_table3", "Ledger and Table 3 identify the same nominal cap",
         split["cap_ms"], ledger["paper_cap_ms"], 0, {"page": 9, "table": 3})
    near("array_knee", "Inverse array-service period gives the rounded throughput knee",
         split["knee_fps"], 1000 / raw_total, .05, {"page": 7, "equation": 9})
    near("matched_head_delta", "Matched-head latency saving agrees within input rounding",
         data["derived_comparisons"]["matched_to_split_latency_reduction_ms_reported"],
         perf["matched"]["cap_ms"] - split["cap_ms"], .001,
         {"page": [8, 9], "figure": 4, "table": 3},
         "The paper computes the 0.297-ms saving before rounding the displayed rows.")
    for key, row in perf.items():
        latencies = [row[k] for k in ("crowdhuman_p50_ms", "crowdhuman_p99_ms",
                                      "coco_p50_ms", "coco_p99_ms")]
        record(f"latency_order_{key}", f"{key}: distribution summaries respect the cap",
               all(x <= row["cap_ms"] for x in latencies)
               and latencies[0] <= latencies[1] and latencies[2] <= latencies[3],
               source=row["source"])
        record(f"quality_domain_{key}", f"{key}: accuracy retains its integer-reference domain",
               "M4" in row["quality_provenance"]
               and "reference" in row["quality_provenance"].lower(), source=row["source"])
        # Propagate each input's printed precision plus half the last EDP digit.
        edp_tolerance = .05 + .0005 * row["energy_270fps_mj"] + .005 * row["cap_ms"]
        near(f"edp_{key}", f"{key}: energy-delay product at 270 frames/s",
             row["edp_mj_ms"], row["energy_270fps_mj"] * row["cap_ms"],
             edp_tolerance, row["source"], "Tolerance propagates the printed input precision.")

    em = data["energy_model"]
    for key, dyn_key in [("native", "native_dynamic_mj"), ("split", "split_dynamic_mj")]:
        for rate in (30, 270):
            near(f"energy_{key}_{rate}", f"{key}: E({rate}) from idle and dynamic energy",
                 perf[key][f"energy_{rate}fps_mj"], 1000 * em["idle_w"] / rate + em[dyn_key],
                 .01, {"page": [9, 11], "table": 3, "section": 4},
                 "0.01 mJ tolerance accommodates independently rounded dynamic and total energy.")
    for key, row in perf.items():
        near(f"energy_load_difference_{key}", f"{key}: 30/270-fps energy difference follows the idle floor",
             row["energy_30fps_mj"] - row["energy_270fps_mj"],
             1000 * em["idle_w"] * (1 / 30 - 1 / 270), .01, row["source"])

    resource_source = {"page": 11, "table": 9}
    upper_labels = {"LUT", "FF", "BRAM36", "URAM"}
    for index, row in enumerate(data["resources"]):
        record(f"resource_capacity_{index}", f"{row['label']}: within stated capacity",
               0 <= row["value"] <= row["capacity"] and row["capacity"] > 0,
               observed={"value": row["value"], "capacity": row["capacity"], "unit": row["unit"]},
               source=resource_source)
        near(f"resource_fraction_{index}", f"{row['label']}: plotted capacity fraction",
             row["fraction_percent"], 100 * row["value"] / row["capacity"], 1e-10,
             resource_source)
        record(f"resource_bound_label_{index}", f"{row['label']}: upper-bound semantics preserved",
               row["value_is_upper_bound"] == (row["label"] in upper_labels),
               source=resource_source)
    plat = data["platform"]
    near("memory_capacity_bytes", "Memory capacity from memory-tile count and KiB",
         plat["memory_tiles_capacity_bytes"], plat["memory_tiles"] * plat["memory_tile_kib"] * 1024,
         0, {"page": 5, "section": 3})
    mem = next(r for r in data["resources"] if r["label"] == "Total memory tiles")
    near("memory_capacity_mb", "Decimal MB capacity agrees with the printed Table 9 value",
         mem["capacity"], plat["memory_tiles_capacity_bytes"] / 1e6, .0005, resource_source)

    c = data["communication"]
    near("boundary_total", "Compact boundary equals its two transfer directions",
         c["compact_total_kb_per_frame"], c["aie_to_pl_kb_per_frame"] + c["pl_to_aie_kb_per_frame"],
         0, c["source"])
    near("boundary_ratio", "Traffic ratio from decimal boundary volumes",
         c["traffic_ratio_derived"], c["cell_tensor_mb_per_frame"] / (c["compact_total_kb_per_frame"] / 1000),
         1e-10, c["source"])
    near("boundary_reduction", "Traffic reduction from decimal boundary volumes",
         c["traffic_reduction_percent_derived"],
         100 * (1 - c["compact_total_kb_per_frame"] / 1000 / c["cell_tensor_mb_per_frame"]),
         1e-10, c["source"])
    near("boundary_bandwidth", "Six 64-bit, 400-MHz streams provide the stated directional budget",
         c["aggregate_toward_pl_gb_per_s"], c["pl_streams"] * c["stream_width_bits"] / 8 * c["stream_mhz"] / 1000,
         1e-10, c["source"])
    record("largest_payload", "Largest printed payload fits the handoff budget",
           c["largest_payload_kb"] / c["aggregate_toward_pl_gb_per_s"] <= c["transfer_allowance_us"],
           observed=c["largest_payload_kb"] / c["aggregate_toward_pl_gb_per_s"],
           expected=c["transfer_allowance_us"], source=c["source"],
           note="KB divided by GB/s gives microseconds in the paper's decimal units.")

    threshold = data["deployment_threshold"]
    record("operating_point_domain", "Deployment-threshold result remains explicitly modeled",
           0 < threshold["core_rate_scale"] < 1
           and "modeled" in threshold["provenance"].lower(), source=threshold["source"],
           observed={"core_rate_scale": threshold["core_rate_scale"],
                     "nominal_table_kind": split["paper_kind"]})
    record("operating_point_values", "Threshold and nominal timing/energy values remain separate",
           threshold["crowdhuman_p50_ms"] > split["crowdhuman_p50_ms"]
           and threshold["energy_270fps_mj"] > split["energy_270fps_mj"]
           and threshold["target_knee_fps"] < split["knee_fps"], source=threshold["source"],
           note="This check preserves the reporting distinction; it does not reproduce the sensitivity model.")

    # Equation (8), page 7: capped F=256, Nbar=128, Kmax=3, Ms=8,
    # t_rec=8, t_wide=10, t_fill=32, and Ndup=1024. The additional
    # terminal-certificate term is stated immediately after the equation.
    F, N, K, M, t_rec, t_wide, t_fill, n_dup = 256, 128, 3, 8, 8, 10, 32, 1024
    schedule = data["schedule"]
    for row in data["pl_alternatives"]:
        if row["dot_slices"]:
            continue  # The separate dot-slice design is not Equation (8)'s path.
        m = row["lanes"]
        cycles = (math.ceil(67 * F * N / m) + math.ceil(F / m) * N * K**2
                  + math.ceil(144 * F * M / m) + 6 * t_fill + math.ceil(F / 32) * n_dup
                  + 2 * M * max(math.ceil(F / m) * (5 + 4 * M + t_rec) * M,
                                M * (t_rec + 2 * t_wide)))
        cert = 4 * math.ceil(F / m) * (9 * M + 1) + 32
        tx = ((cycles + cert) / (plat["pl_mhz"] * 1000)
              + 2 * schedule["handoff_allowance_ms"] + schedule["max_unit_ms"]
              + schedule["priority_unit_ms"])
        join = tx + 2 * schedule["handoff_allowance_ms"]
        ref = {"page": 7, "table": 2, "equation": 8}
        near(f"exchange_{m}", f"{m} lanes: capped exchange time including certificate",
             row["exchange_ms"], tx, .0005, ref)
        near(f"join_{m}", f"{m} lanes: complete join time",
             row["join_ms"], join, .0005, ref)
        near(f"slack_{m}", f"{m} lanes: slack after reserving one further unit",
             row["slack_us_after_extra_unit"],
             1000 * (schedule["bottom_up_box_priority_A3a_ms"] - join - schedule["max_unit_ms"]),
             .5, ref)
        if m == 64:
            near("exchange_cycles_64", "64 lanes: Equation (8) plus terminal certificate",
                 76144, cycles + cert, 0, ref)

    counts = Counter(row["status"] for row in checks)
    report = {
        "schema_version": 1,
        "audit_kind": "current_manuscript_arithmetic_and_provenance",
        "scope": "Printed numerical relationships, units, reporting domains and source identity. "
                 "This does not reproduce or independently validate board, training, accuracy, "
                 "power or ROS 2/Gazebo results.",
        "source": source,
        "metrics_file": "paper/metrics.json",
        "metrics_sha256": hashlib.sha256(raw).hexdigest(),
        "pdf_verification": pdf_verification,
        "summary": {key.lower(): counts[key] for key in ("PASS", "FAIL", "SKIP")},
        "checks": checks,
    }
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    print("Current manuscript arithmetic and provenance audit; not board or training reproduction.")
    for row in checks:
        print(f"{row['status']:<5} {row['description']}")
    print(f"\n{counts['PASS']} passed, {counts['FAIL']} failed, {counts['SKIP']} skipped.")
    print("Report: evidence/audit/paper_numbers.json")
    return 1 if counts["FAIL"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
