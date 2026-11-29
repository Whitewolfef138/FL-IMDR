#!/usr/bin/env python3
"""Record matched insurer portfolios using the submitted FL-IMDR simulator."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import torch

from run_comparison import (
    ARMS, GOVERNOR_LR, INSURER_LR, MONTHS, PATIENTS, PROFILES, SETTINGS,
    check_original_code, simulate, write_rows,
)

FOCAL_INSURER = 1
TAIL_QUANTILE = 0.75
SEED_START = 101
SEED_COUNT = 50
HERE = Path(__file__).resolve().parent


def initialize_worker(original_root):
    sys.path.insert(0, str(original_root))
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)


def run_pair(seed):
    pair = {}
    records = []
    for arm in ARMS:
        snapshots = {}

        def record(month, patients):
            if month in (0, MONTHS):
                snapshots[month] = [
                    (patient_id, p.insurer_id + 1 if p.has_insurance else 0, float(p.actual_risk))
                    for patient_id, p in enumerate(patients, 1)
                ]

        start, insurers, markets, imitation = simulate(seed, arm, observe_portfolios=record)
        if set(snapshots) != {0, MONTHS} or len(snapshots[0]) != PATIENTS:
            raise RuntimeError(f"Unexpected portfolio snapshots for {arm}, seed {seed}")
        risk_by_patient = {patient_id: risk for patient_id, _, risk in snapshots[0]}
        for patient_id, _, risk in snapshots[MONTHS]:
            if risk != risk_by_patient[patient_id]:
                raise RuntimeError("The starting risk and final risk differ for a simulated patient")
        releases = [row["month"] for row in markets if row["federated_release"]]
        interval = ARMS[arm]["fl_every_rounds"]
        if releases != list(range(interval, MONTHS + 1, interval)):
            raise RuntimeError(f"Unexpected release schedule for {arm}, seed {seed}")
        final = {row["insurer"]:row["insured_patients"] for row in insurers if row["month"] == MONTHS}
        counted = {i:sum(owner == i for _, owner, _ in snapshots[MONTHS]) for i in final}
        if final != counted:
            raise RuntimeError(f"Snapshot ownership disagrees with final insurer counts for {arm}, seed {seed}")
        pair[arm] = start, snapshots[0]
        snapshots_to_save = [(arm, MONTHS)]
        if len(pair) == 1:
            snapshots_to_save.insert(0, ("initial", 0))
        for label, month in snapshots_to_save:
            records.extend(
                {"seed": seed, "stage": label, "month": month, "patient": patient_id,
                 "insurer": insurer, "latent_risk": risk}
                for patient_id, insurer, risk in snapshots[month]
            )
    if pair["regulation_only"] != pair["full_fl_imdr"]:
        raise RuntimeError(f"The arms start from different patients, contracts, or model states at seed {seed}")
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--original-code", type=Path, default=HERE.parent)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--start-seed", type=int, default=SEED_START)
    parser.add_argument("--seeds", type=int, default=SEED_COUNT)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    if min(args.start_seed, args.seeds, args.workers) < 1 or args.start_seed + args.seeds > 2**32:
        parser.error("Use positive seed and worker counts and valid 32-bit market seeds")
    original = args.original_code.resolve()
    try:
        hashes = check_original_code(original)
    except (FileNotFoundError, ValueError) as error:
        parser.error(str(error))
    args.output.mkdir(parents=True)
    seeds = list(range(args.start_seed, args.start_seed + args.seeds))
    records = []
    with ProcessPoolExecutor(max_workers=args.workers, initializer=initialize_worker,
                             initargs=(original,)) as pool:
        for index, pair in enumerate(pool.map(run_pair, seeds), 1):
            records.extend(pair)
            if index == 1 or index % 5 == 0 or index == len(seeds):
                print(f"{index}/{len(seeds)} paired markets complete", flush=True)
    write_rows(args.output / "portfolio_snapshots.csv", records)
    manifest = {
        "status": "complete", "source_commit": "644182fdb5384368458c8bbeb9897c971f9e6bfa",
        "original_source_sha256": hashes,
        "runner_sha256": {name:hashlib.sha256((HERE/name).read_bytes()).hexdigest()
                          for name in ("run_comparison.py", "run_portfolio_comparison.py")},
        "seeds": seeds, "patients_per_market": PATIENTS, "months": MONTHS, "profiles": PROFILES,
        "comparison_settings": SETTINGS, "federation_settings": ARMS,
        "focal_insurer": FOCAL_INSURER, "high_risk_quantile_of_initial_market": TAIL_QUANTILE,
        "insurer_lr": INSURER_LR, "governor_lr": GOVERNOR_LR,
        "numpy_version": np.__version__, "torch_version": torch.__version__,
    }
    (args.output / "portfolio_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    main()
