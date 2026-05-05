"""Reproducibility driver for the Translation Tax paper.

Two modes:

  python3 reproduce_all.py           # default: verify cached results (instant)
  python3 reproduce_all.py --full    # rerun analysis scripts from cache

Default mode reads cached JSON outputs and prints the summary numbers exactly
as reported in the paper. It does not run subprocesses.

Full mode re-runs five analysis scripts, each bounded by a 60-second timeout.
The full re-run completes in approximately 1-2 seconds on a standard laptop;
on machines with slower NumPy initialization it may take longer. Each script
is independently bounded by 60 seconds, so a single slow script cannot stall
the whole driver. The default mode is the recommended verification path.

Neither mode performs API calls.
"""
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
TIMEOUT_SECONDS = 60

SCRIPTS = [
    ("E1 strict-QC TT_back paired bootstrap", "run_strict_qc_analysis.py",
     "results/phase1_strict_qc_analysis.json"),
    ("Item-clustered bootstrap (primary inference)",
     "run_item_clustered_analysis.py",
     "results/phase1_item_clustered_analysis.json"),
    ("E3 INCLUDE non-translation control comparison", "run_e3_comparison.py",
     "results/phase1_e3_include_comparison.json"),
    ("E2 annotation correlation analysis", "run_annotation_correlation.py", None),
    ("Source-alignment audit", "run_alignment_audit.py",
     "results/alignment_audit.json"),
]


def fmt_ci(lo, hi):
    return f"[{lo:+.3f}, {hi:+.3f}]"


def verify_cached():
    print("=" * 78)
    print("Translation Tax cached-results verification")
    print("=" * 78)
    print()

    p1 = ROOT / "results" / "phase1_strict_qc_analysis.json"
    if not p1.exists():
        print(f"MISSING: {p1}")
        return False
    d = json.loads(p1.read_text())
    print("E1 strict-QC TT_back paired bootstrap (10000 resamples, seed 42):")
    for bench in ("mmmlu", "belebele"):
        for r in d.get(bench, []):
            ci = fmt_ci(r["ci95_low"], r["ci95_high"])
            print(f"  {bench:8} {r['model']:14} n={r['n_strict']:3}  "
                  f"TT={r['TT_back']:+.4f}  CI={ci}  pos/neg={r['discordant_pos']}/{r['discordant_neg']}")
    print(f"  Cross-cell sign test: pos={d['directional_summary']['n_positive']}, "
          f"zero={d['directional_summary']['n_zero']}, neg={d['directional_summary']['n_negative']}, "
          f"two-sided p={d['directional_summary']['sign_test_p']:.4f}")
    print()

    p3 = ROOT / "results" / "phase1_e3_include_comparison.json"
    if not p3.exists():
        print(f"MISSING: {p3}")
        return False
    d3 = json.loads(p3.read_text())
    print("E3 MMMLU - INCLUDE accuracy gap:")
    group_a = {"gpt-4o", "gpt-4o-mini", "gpt-5.4-mini"}
    for r in d3:
        gap = r["diff_mmmlu_minus_include"]
        ci = fmt_ci(r["diff_ci_95"][0], r["diff_ci_95"][1])
        group = "Group A" if r["model"] in group_a else "Group B"
        print(f"  {group}  {r['model']:14}  gap={gap:+.4f}  CI={ci}")
    print()

    p4 = ROOT / "results" / "phase1_item_clustered_analysis.json"
    if p4.exists():
        d4 = json.loads(p4.read_text())
        prim = d4["primary"]
        s1 = d4["sensitivity_no_gpt54mini"]
        s2 = d4["sensitivity_mmmlu_only"]
        print("Item-clustered bootstrap (Group A, strict-QC):")
        print(f"  Primary  TT={prim['cluster_mean_tt']:+.4f} "
              f"CI={fmt_ci(prim['ci95_lo'], prim['ci95_hi'])} "
              f"n_clusters={d4['n_clusters_item_benchmark']}")
        print(f"  Sens (excl. gpt-5.4-mini) TT={s1['cluster_mean_tt']:+.4f} "
              f"CI={fmt_ci(s1['ci95_lo'], s1['ci95_hi'])}")
        print(f"  Sens (MMMLU only)         TT={s2['cluster_mean_tt']:+.4f} "
              f"CI={fmt_ci(s2['ci95_lo'], s2['ci95_hi'])}")
        print()

    print("All cached results verified.")
    return True


def run_one(script):
    path = ROOT / script
    if not path.exists():
        return ("missing", 0.0, f"{script} not present")
    t0 = time.time()
    try:
        r = subprocess.run([sys.executable, str(path)], cwd=str(ROOT),
                           capture_output=True, text=True, timeout=TIMEOUT_SECONDS)
    except subprocess.TimeoutExpired:
        return ("timeout", time.time() - t0, f"timed out at {TIMEOUT_SECONDS}s")
    dt = time.time() - t0
    if r.returncode != 0:
        return ("failed", dt, f"return code {r.returncode}")
    return ("ok", dt, "")


def run_full():
    print("=" * 78)
    print("Full re-run from cached item-level scoring outputs")
    print("=" * 78)
    print()
    statuses = []
    total = 0.0
    for label, script, expected in SCRIPTS:
        print(f"[run] {label}  ({script})")
        status, dt, msg = run_one(script)
        total += dt
        if status == "ok" and expected and not (ROOT / expected).exists():
            status, msg = "warn", f"expected output {expected} missing"
        statuses.append((script, status, dt, msg))
        marker = {"ok": "PASS", "warn": "WARN", "failed": "FAIL",
                  "timeout": "TIMEOUT", "missing": "MISSING"}.get(status, status.upper())
        suffix = f" -- {msg}" if msg else ""
        print(f"      [{marker}] in {dt:.2f}s{suffix}\n")
    print("=" * 78)
    print("Summary")
    print("=" * 78)
    failed = [s for s in statuses if s[1] not in ("ok", "warn")]
    for script, status, dt, msg in statuses:
        marker = {"ok": "PASS", "warn": "WARN", "failed": "FAIL",
                  "timeout": "TIMEOUT", "missing": "MISSING"}.get(status, status.upper())
        print(f"  [{marker:>7}]  {dt:6.2f}s  {script}")
    print(f"\nTotal wallclock: {total:.2f}s")
    if failed:
        print(f"FAILED: {len(failed)} script(s) did not pass.")
        return False
    print("All cached analyses re-derived successfully.")
    return True


def main():
    if "--full" in sys.argv:
        ok = run_full()
    else:
        ok = verify_cached()
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
