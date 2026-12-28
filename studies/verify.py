"""Check archived measurements in isolated study directories, without retraining."""

import argparse
import csv
import os
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
STUDIES = ["window-pilot", "graded-rnn", "tied-rnn", "adaptive-rnn", "width-trial"]


def run(folder, *args):
    subprocess.run(
        [sys.executable, *args],
        cwd=folder,
        check=True,
        env={**os.environ, "OPENBLAS_NUM_THREADS": "1"},
    )


def records(file):
    with file.open() as fp:
        return list(csv.DictReader(fp))


def validate():
    for study in STUDIES:
        print(f"\n{study}", flush=True)
        run(HERE / study, "summarize.py")
    for d in ("runs", "longer"):
        assert len(list((HERE / "window-pilot" / d).glob("*.csv"))) == (
            9 if d == "runs" else 6
        )
    # Prior 256 hold runs must be reproduced by the new scheduled control.
    for seed in range(8):
        old = records(HERE / f"adaptive-rnn/runs/hold-{seed}.csv")[-1]
        new = records(HERE / f"width-trial/runs/schedule-{seed}.csv")[-1]
        assert float(old["test_bpc"]) == float(new["test_bpc"])
    events = {}
    for seed in range(8):
        for row in records(HERE / f"width-trial/runs/trial-{seed}.csv"):
            if row["other_width"]:
                events[seed, int(row["steps"])] = row
    audit = records(HERE / "width-trial/audit.csv")
    agree = 0
    for record in audit:
        row = events.pop((int(record["seed"]), int(record["steps"])))
        accepted = row["width"] != row["start_width"]
        gain = (float(row["other_val_bpc"]) - float(row["val_bpc"])) * (
            1 if accepted else -1
        )
        assert abs(gain - float(record["gate_gain"])) < 1e-10
        assert int(record["accepted"]) == accepted
        audit_gain = float(record["audit_stay"]) - float(record["audit_grow"])
        assert abs(audit_gain - float(record["audit_gain"])) < 1e-10
        agree += int(accepted == (audit_gain >= 0.005))
    assert not events and agree == 14 and len(audit) == 16
    print(
        "Matched all 8 earlier hold scores and 16 audit events. Decisions agreed on 14/16."
    )


def numerical():
    run(HERE / "window-pilot", "study.py", "--check")
    for name in STUDIES[1:]:
        run(HERE / name, "checks.py")
    if (HERE.parent / "datasets/characters.npz").is_file():
        run(HERE.parent, "studies/tied_width_check.py")
        for checkpoint in ("extra", "budget", "independent"):
            run(
                HERE / "graded-rnn",
                "verify_example.py",
                checkpoint,
                "--data",
                "../../datasets/characters.npz",
            )


def dashboards():
    for d in STUDIES[2:]:
        with tempfile.TemporaryDirectory() as tmp:
            src = HERE / d
            dest = Path(tmp)
            for child in src.iterdir():
                if child.is_dir() and not child.name.startswith((".", "_")):
                    (dest / child.name).symlink_to(child, target_is_directory=True)
            run(dest, src / ("explorer.py" if d == "width-trial" else "dashboard.py"))
            assert (dest / "results.html").read_bytes() == (
                src / "results.html"
            ).read_bytes(), d
    print("Three offline explorers rebuilt byte for byte.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--numerical",
        action="store_true",
        help="also run NumPy model and checkpoint checks",
    )
    args = parser.parse_args()
    validate()
    dashboards()
    if args.numerical:
        numerical()
