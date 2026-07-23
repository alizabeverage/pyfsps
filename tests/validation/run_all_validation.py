"""
Single-command full regression for pyfsps vs python-fsps.

Runs (1) the SSP validation grid — {MIST, Padova} x {C3K, MILES},
logAge 8.0/8.5/9.0/10.0 across the [Z/H] bins — and (2) the five downstream
feature validations, then prints one PASS/FAIL table with the pinned
python-fsps / FSPS provenance.

    python tests/validation/run_all_validation.py

Requires the FSPS build venvs (see README) and $SPS_HOME.
"""
import os, sys, subprocess, csv, datetime

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
OUT  = os.path.join(HERE, "out")
os.makedirs(OUT, exist_ok=True)
PY   = sys.executable
SPS_HOME = os.environ.get("SPS_HOME")
if not SPS_HOME:
    sys.exit("Set SPS_HOME to your FSPS installation before running the regression.")

# thresholds
OPT_THR = 1e-2      # optical median |rel diff|
NIR_THR = 1e-2      # NIR median |rel diff|
DLB_THR = 1e-6      # |dlogL_bol|


def provenance():
    import fsps
    def git(*a):
        try:
            return subprocess.check_output(["git", "-C", SPS_HOME, *a],
                                           text=True).strip()
        except Exception:
            return "unknown"
    return {
        "date": datetime.datetime.now().isoformat(timespec="seconds"),
        "python-fsps": fsps.__version__,
        "FSPS_commit": git("rev-parse", "HEAD"),
        "FSPS_describe": git("describe", "--tags", "--always"),
        "FSPS_head": git("log", "-1", "--format=%ci  %s"),
        "SPS_HOME": SPS_HOME,
    }


def run_grid():
    r = subprocess.run(
        [PY, os.path.join(HERE, "run_validation.py"),
         "mist_c3k", "mist_miles", "pdva_miles", "pdva_c3k"],
        capture_output=True, text=True, env=dict(os.environ, SPS_HOME=SPS_HOME))
    if r.returncode != 0:
        print(r.stdout[-3000:]); print(r.stderr[-3000:])
        return [("SSP grid run", False, "subprocess failed")]
    rows = list(csv.DictReader(open(os.path.join(OUT, "summary.csv"))))
    results = []
    for combo in ("mist_c3k", "mist_miles", "pdva_miles", "pdva_c3k"):
        cr = [x for x in rows if x["combo"] == combo]
        opt = max(float(x["opt_med"]) for x in cr)
        nir = max(float(x["nir_med"]) for x in cr)
        dlb = max(abs(float(x["dlbol"])) for x in cr)
        ok = opt < OPT_THR and nir < NIR_THR and dlb < DLB_THR
        results.append((f"SSP grid {combo}", ok,
                        f"opt_med<{opt:.2%} nir_med<{nir:.2%} |dlogLbol|={dlb:.1e}"))
    return results


def run_features():
    r = subprocess.run([PY, os.path.join(HERE, "phase1_validate.py")],
                       capture_output=True, text=True,
                       env=dict(os.environ, SPS_HOME=SPS_HOME))
    open(os.path.join(OUT, "phase1.log"), "w").write(r.stdout + r.stderr)
    ok = "PHASE1 OVERALL: PASS" in r.stdout
    summary = next((l for l in r.stdout.splitlines()
                    if l.startswith("PHASE1 OVERALL")), "no verdict line")
    return [("Downstream features (velocity/dust/IGM/tabular-SFH/remnants)",
             ok, summary.replace("PHASE1 OVERALL: ", ""))]


if __name__ == "__main__":
    prov = provenance()
    lines = []
    lines.append("=" * 78)
    lines.append("pyfsps FULL REGRESSION  —  ground truth: python-fsps")
    lines.append("=" * 78)
    for k, v in prov.items():
        lines.append(f"  {k:14s}: {v}")
    lines.append("  remnant IFMR : Renzini & Ciotti (1993), as in THIS FSPS build")
    lines.append("                 (commit above; FSPS PR #74 'remnant_imf'). A")
    lines.append("                 different FSPS build may use another prescription;")
    lines.append("                 M_total is pinned to this version.")
    lines.append("-" * 78)

    print("\n".join(lines)); print("running SSP grid + feature validations ...\n")
    results = run_grid() + run_features()

    tbl = ["", "RESULTS", "-" * 78]
    for name, ok, detail in results:
        tbl.append(f"  [{'PASS' if ok else 'FAIL'}]  {name:52s} {detail}")
    overall = all(ok for _, ok, _ in results)
    tbl.append("-" * 78)
    tbl.append(f"OVERALL: {'PASS' if overall else 'FAIL'}  "
               f"({sum(ok for _, ok, _ in results)}/{len(results)})")

    print("\n".join(tbl))
    with open(os.path.join(OUT, "regression_report.txt"), "w") as f:
        f.write("\n".join(lines + tbl) + "\n")
    print(f"\nwrote {os.path.join(OUT, 'regression_report.txt')}")
    sys.exit(0 if overall else 1)
