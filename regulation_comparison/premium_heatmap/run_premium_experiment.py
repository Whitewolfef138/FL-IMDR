#!/usr/bin/env python3
"""Record individual premiums from paired runs of the submitted simulator."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import gzip
import hashlib
import json
import math
from pathlib import Path
import sys

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from run_comparison import (
    ARMS, GOVERNOR_LR, INSURER_LR, MONTHS, PATIENTS, PROFILES, SETTINGS,
    check_original_code, simulate,
)

FIELDS = ("seed", "arm", "month", "patient", "insurer", "nominal_premium_usd",
          "effective_premium_usd")


def initialize_worker(original):
    sys.path.insert(0, str(original))
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)


def run_pair(seed):
    result = []
    initial_states = {}
    for arm, settings in ARMS.items():
        snapshots = {}

        def record(month, patients):
            contracts = []
            for patient_id, patient in enumerate(patients, 1):
                if not patient.has_insurance:
                    contracts.append((patient_id, 0, None, None))
                    continue
                nominal = float(patient.current_cost)
                effective = float(patient.effective_cost)
                if not math.isfinite(nominal) or not 0 <= effective <= nominal + 1e-8:
                    raise ValueError(f"Invalid patient premium in seed {seed}, arm {arm}, month {month}")
                contracts.append((patient_id, patient.insurer_id + 1, nominal, effective))
            snapshots[month] = contracts

        initial, _, market_rows, _ = simulate(seed, arm, observe_portfolios=record)
        expected = range(MONTHS + 1)
        if set(snapshots) != set(expected) or any(len(v) != PATIENTS for v in snapshots.values()):
            raise RuntimeError(f"Missing patient records in seed {seed}, arm {arm}")
        for row in market_rows:
            enrolled = sum(contract[1] != 0 for contract in snapshots[row["month"]])
            if enrolled != row["insured_patients"]:
                raise RuntimeError(f"Recorded ownership differs from enrollment for seed {seed}, arm {arm}")
        period = settings["fl_every_rounds"]
        releases = [row["month"] for row in market_rows if row["federated_release"]]
        if releases != list(range(period, MONTHS + 1, period)):
            raise RuntimeError(f"Unexpected release schedule for seed {seed}, arm {arm}")
        initial_states[arm] = initial, snapshots[0]
        for month in expected:
            result.extend((seed, arm, month, *contract) for contract in snapshots[month])
    if initial_states["regulation_only"] != initial_states["full_fl_imdr"]:
        raise RuntimeError(f"Paired initial patients, models, or contracts differ at seed {seed}")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--original-code", type=Path, default=HERE.parent.parent)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--start-seed", type=int, default=101)
    parser.add_argument("--seeds", type=int, default=50)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    if min(args.start_seed, args.seeds, args.workers) < 1 or args.start_seed + args.seeds > 2**32:
        parser.error("Use positive seed and worker counts and valid 32-bit seeds")
    original = args.original_code.resolve()
    try:
        hashes = check_original_code(original)
    except (FileNotFoundError, ValueError) as error:
        parser.error(str(error))

    args.output.mkdir(parents=True)
    seeds = list(range(args.start_seed, args.start_seed + args.seeds))
    out = args.output / "patient_premiums.csv.gz"
    with (
        ProcessPoolExecutor(max_workers=args.workers, initializer=initialize_worker,
                            initargs=(original,)) as pool,
        gzip.open(out, "xt", encoding="utf-8", newline="", compresslevel=5) as file,
    ):
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(FIELDS)
        for index, pair in enumerate(pool.map(run_pair, seeds), 1):
            writer.writerows(pair)
            if index == 1 or index % 5 == 0 or index == len(seeds):
                print(f"{index}/{len(seeds)} paired markets complete", flush=True)
    files = (Path(__file__), HERE.parent / "run_comparison.py")
    manifest = {
        "status": "complete", "source_commit": "644182fdb5384368458c8bbeb9897c971f9e6bfa",
        "original_source_sha256": hashes,
        "runner_sha256": {path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in files},
        "data_sha256": hashlib.sha256(out.read_bytes()).hexdigest(),
        "seeds": seeds, "patients_per_market": PATIENTS, "months": MONTHS,
        "record_count": len(seeds) * len(ARMS) * (MONTHS + 1) * PATIENTS,
        "profiles": PROFILES, "comparison_settings": SETTINGS, "federation_settings": ARMS,
        "insurer_lr": INSURER_LR, "governor_lr": GOVERNOR_LR,
        "premium_measure": "Month-end patient effective cost after any voucher. Month 0 is seeded assignment.",
        "numpy_version": np.__version__, "torch_version": torch.__version__,
    }
    (args.output/"premium_run_manifest.json").write_text(json.dumps(manifest,indent=2)+"\n")


if __name__ == "__main__":
    main()
