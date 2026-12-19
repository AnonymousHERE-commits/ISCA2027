"""Audit the recorded TE0950 results without an FPGA or AMD tools."""
import csv
import hashlib
import json
from pathlib import Path
import struct
import sys

ROOT = Path(__file__).resolve().parent


def require(ok, label):
    if not ok:
        raise SystemExit("FAIL: " + label)


def load(path):
    return json.loads((ROOT / path).read_text())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def frames(name, kind):
    raw = (ROOT / "vectors/units" / (name + "." + kind + ".bin")).read_bytes()
    words = struct.unpack("<%dI" % (len(raw) // 4), raw)
    # Command: descriptor and input. Response: header, output, trailer.
    fixed, length = (16, 9) if kind == "cmd" else (12, 3)
    i = 0
    while i < len(words):
        require(i + fixed <= len(words), "short header")
        end = i + fixed + words[i + length]
        require(end <= len(words), "short frame")
        yield words[i:end]
        i = end


def main():
    for line in (ROOT / "SHA256SUMS").read_text().splitlines():
        sha, name = line.split("  ", 1)
        require(digest(ROOT / name) == sha, name)
    build = load("evidence/build.json")
    g = load("evidence/g05.json")
    ident = g["identity"]
    require(build["boot_id_changed"] and ident["backend"] == "board"
            and ident["xclbin_sha256"] == build["external_sha256"]["splicev.xclbin"]
            and g["gate"] == "G05" and g["pass"], "board run identity")
    require(digest(ROOT / "connectivity.cfg") == build["connectivity_sha256"], "connectivity")
    for arg in sys.argv[1:]:
        p = Path(arg)
        require(build["external_sha256"].get(p.name) == digest(p), arg)
        print("Matched", p.name)
    workers = load("src/workers.json")["workers"]
    require([w["index"] for w in workers] == list(range(34)), "worker order")
    with (ROOT / "evidence/mapping.csv").open() as f:
        rows = list(csv.DictReader(f))
    require(len(rows) == 34 and {(int(r["column"]), int(r["row"])) for r in rows}
            == {(x, y) for x in range(17) for y in range(2)}, "placement")
    cov = g["coverage"]
    hits = [0] * 34
    require(len(cov["basic_assignments"]) == 5, "routing iterations")
    totals = [0, 0, 0]
    seen = set()
    for r in g["results"]:
        suite, rep = r["suite"], r["repeat"]
        require(suite in ("basic", "toy0", "toy1") and rep in range(5)
                and (suite, rep) not in seen, "suite or repeat")
        seen.add((suite, rep))
        cmds = list(frames(suite, "cmd"))
        rsp = list(frames(suite, "rsp"))
        errors = sum(bool((w[2] >> 8) & 255) for w in rsp)
        require(len(cmds) == len(rsp) == r["units"] and sum(map(len, rsp)) == r["response_words"]
                and errors == r["non_ok_units_expected"] and r["mismatching_units"] == 0
                and not r["first"], "result " + suite)
        totals = [a + b for a, b in zip(totals, [len(cmds), r["response_words"], errors])]
        if suite == "basic":
            route = cov["basic_assignments"][rep]
            require(len(route) == len(cmds), "route length")
            for idx, cmd, response in zip(route, cmds, rsp):
                require(0 <= idx < 34, "worker index")
                if len(response) > 12 and not ((response[2] >> 8) & 255):
                    require(workers[idx]["mask"] == 1 << ((cmd[3] >> 8) & 255), "opcode route")
                    hits[idx] += 1
    require(len(seen) == 15 and totals == [190, 23830, 10], "totals")
    require(min(hits) > 0 and hits == cov["valid_commands_per_worker"], "worker coverage")
    for i, row in enumerate(rows):
        require(int(row["worker"]) == i and row["kernel"] == workers[i]["kernel"]
                and int(row["valid_basic_assignments"]) == hits[i]
                and 0 < int(row["program_bytes"]) <= 16384, "mapping row %d" % i)
    print("Recorded G05 PASS | 34/34 logical workers | 190 commands | 23,830 words | 0 mismatches")


if __name__ == "__main__":
    main()
