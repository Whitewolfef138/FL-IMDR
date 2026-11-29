#!/usr/bin/env python3
"""Run and archive the privacy ablation on the submitted market engine."""

import argparse
import csv
import hashlib
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
from privacy_accounting import PrivacyAccountant, calibrate_noise_std

ORIGINAL_SOURCES = {
    "governor_model.py": "2495873a98593c4ae5b73cef17f745bfd2f727977ada656fc5dd0d726b54a8f1",
    "insurance_model.py": "ac70cac6fc6434653f84e2179c4e9d5e2531be99d4b8fbf130cf8b1f00011143",
    "market_model.py": "971f358ca0e9a53bb89094cf009bd6693b1896076f9227cdbfe23d2b199edfd6",
    "patient_model.py": "24b719cc13c4e07a0bf99a4e92ebb928bfadc8c5f3394bd5e394dd4d8f5bbe00",
}


def check_original_code(path):
    hashes = {
        name: hashlib.sha256((path / name).read_bytes().replace(b"\r\n", b"\n")).hexdigest()
        for name in ORIGINAL_SOURCES
    }
    if hashes != ORIGINAL_SOURCES:
        wrong = [name for name, expected in ORIGINAL_SOURCES.items() if hashes[name] != expected]
        raise ValueError(f"Expected the original simulator checkout in {path}. Different files: {wrong}")
    return hashes


def load_original_code(path):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))


PATIENTS = 100
INSURERS = 4
MONTHS = 120
INTERVAL = 10
DELTA = 1e-6
ARMS = {"zero_noise": None, "epsilon_0.5": 0.5, "epsilon_1": 1.0, "epsilon_2": 2.0}
MARKET_SETTINGS = {
    "initial_assign_pct": 0.10,
    "lock_in_rounds": 5,
    "cash_back_rate": 0.10,
    "coverage_target": 0.90,
    "coverage_gap_beta": 3.0,
}
PROFILES = ("averse", "neutral", "seeking", "neutral")
INSURER_LR = 1e-4
GOVERNOR_LR = 1e-3
IMITATION_WEIGHT = 1.0


def privacy_plan(target, clip_norm):
    releases = MONTHS // INTERVAL
    sigma = 0.0 if target is None else calibrate_noise_std(
        target, clip_norm=clip_norm, delta=DELTA, release_count=releases,
    )
    return PrivacyAccountant(clip_norm, sigma, DELTA, INTERVAL, MONTHS)


def make_probe():
    from market_model import patient_obs_tensor
    from patient_model import Patient

    np.random.seed(19126)
    patients = [Patient() for _ in range(256)]
    risk = np.array([patient.actual_risk for patient in patients])
    groups = np.empty(len(patients), dtype=int)
    groups[np.argsort(risk, kind="stable")] = 4 * np.arange(len(patients)) // len(patients)
    return torch.cat([patient_obs_tensor(patient) for patient in patients]), risk, groups


@torch.no_grad()
def risk_utility(insurers, probe):
    features, risk, groups = probe
    predictions = []
    for insurer in insurers:
        model = insurer.risk_model
        was_training = model.training
        model.eval()
        try:
            predictions.append(model(features).flatten().numpy())
        finally:
            model.train(was_training)
    raw = np.stack(predictions).astype(np.float64)
    if not np.isfinite(raw).all():
        raise FloatingPointError("Nonfinite holdout risk predictions")
    sq = (np.clip(raw, 0.0, 1.0) - risk) ** 2
    return {
        "risk_mse": float(sq.mean()),
        "raw_risk_mse": float(np.mean((raw - risk) ** 2)),
        "insurer_mse_gap": float(np.ptp(sq.mean(axis=1))),
        "risk_group_mse_gap": float(np.ptp([sq[:, groups == group].mean() for group in range(4)])),
    }


def simulate(seed, arm, clip_norm):
    from governor_privacy import AccountedGovernor
    from insurance_model import Insurance
    from market_model import InsuranceMarket
    from patient_model import Patient

    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    probe = make_probe()
    np.random.seed(seed)
    torch.manual_seed(seed)
    patients = [Patient() for _ in range(PATIENTS)]
    insurers = [
        Insurance(i, lr=INSURER_LR, imitation_weight=IMITATION_WEIGHT).set_attitude_profile(profile)
        for i, profile in enumerate(PROFILES)
    ]
    plan = privacy_plan(ARMS[arm], clip_norm)
    governor = AccountedGovernor(feature_dim=5, hidden=32, lr=GOVERNOR_LR)
    # Separate stream for reproducible synthetic results. Do not reuse it in deployments.
    generator = torch.Generator().manual_seed(900_000 + seed)
    governor.initialize_privacy(insurers, generator)
    market = InsuranceMarket(
        patients, insurers, governor, fl_every_rounds=INTERVAL,
        dp_sigma=plan.noise_std, clip_C=plan.clip_norm, **MARKET_SETTINGS,
    )
    rows, releases = [], []
    for round_id in range(MONTHS):
        stats = market.run_round(round_id=round_id)
        month = round_id + 1
        if stats["fl_aggregated"]:
            releases.append(month)
        owners = [p.insurer_id for p in patients if p.has_insurance]
        count = len(owners)
        hhi = sum((owners.count(i) / count) ** 2 for i in range(INSURERS)) if count else None
        enrollment = 100 * count / len(patients)
        if not np.isclose(enrollment, 100 * stats["insured_pct"]):
            raise ValueError(f"Enrollment ledger mismatch in {seed=}, {arm=}, {month=}")
        epsilon = plan.epsilon_for_releases(len(releases)) if stats["fl_aggregated"] else None
        rows.append({
            "seed": seed, "arm": arm, "month": month, "insured_pct": enrollment,
            "hhi": hhi, "forced_enrollments": stats.get("forced_enrollments", 0),
            "released": int(stats["fl_aggregated"]),
            "epsilon_to_date": epsilon if epsilon != float("inf") else None,
            **risk_utility(insurers, probe),
        })
    plan.validate_release_months(releases)
    if governor.release_count != len(releases):
        raise RuntimeError("Release count disagrees with the governor audit")
    return rows


def _task(args):
    seed, arm, clip_norm = args
    try:
        return simulate(seed, arm, clip_norm)
    except Exception as error:
        raise RuntimeError(f"Simulation failed with {seed=}, {arm=}, {clip_norm=}") from error


def write_rows(path, rows):
    with path.open("x", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--original-code", type=Path, default=HERE.parent)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seeds", type=int, default=50)
    parser.add_argument("--start-seed", type=int, default=101)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--clip-norm", type=float, default=1.0)
    parser.add_argument("--arms", nargs="+", choices=tuple(ARMS), default=tuple(ARMS))
    args = parser.parse_args()
    if min(args.seeds, args.workers, args.start_seed) < 1 or len(set(args.arms)) != len(args.arms):
        parser.error("Positive seed and worker counts and distinct arms are required")
    original_root = args.original_code.resolve()
    try:
        original_hashes = check_original_code(original_root)
    except (FileNotFoundError, ValueError) as error:
        parser.error(str(error))
    args.output.mkdir(parents=True)
    seeds = list(range(args.start_seed, args.start_seed + args.seeds))
    plans = []
    for arm in args.arms:
        target = ARMS[arm]
        plan = privacy_plan(target, args.clip_norm)
        plans.append({
            "arm": arm, "target_epsilon": target,
            "epsilon": plan.epsilon if target is not None else "inf",
            "C": plan.clip_norm, "sigma": plan.noise_std, "q": plan.sampling_rate,
            "K": plan.release_count, "delta": plan.delta,
            "release_every_months": plan.release_every,
        })
    write_rows(args.output / "privacy_budget.csv", plans)
    paths = [HERE / name for name in ("governor_privacy.py", "privacy_accounting.py", "run_privacy.py")]
    manifest = {
        "status": "running", "archive_commit": "644182fdb5384368458c8bbeb9897c971f9e6bfa",
        "protocol": "original market engine with manuscript privacy-ablation settings",
        "insurer_profiles": PROFILES, "insurer_lr": INSURER_LR,
        "governor_lr": GOVERNOR_LR, "imitation_weight": IMITATION_WEIGHT,
        "settings": {**MARKET_SETTINGS, "patients": PATIENTS, "insurers": INSURERS,
                     "months": MONTHS, "federation_interval": INTERVAL, "holdout_patients": 256},
        "seeds": seeds, "arms": args.arms, "torch_version": torch.__version__, "numpy_version": np.__version__,
        "original_source_sha256": original_hashes,
        "addition_source_sha256": {path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in paths},
    }
    manifest_path = args.output / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    tasks = [(seed, arm, args.clip_norm) for seed in seeds for arm in args.arms]
    try:
        with (
            ProcessPoolExecutor(
                max_workers=args.workers, initializer=load_original_code, initargs=(original_root,),
            ) as pool,
            (args.output / "monthly.csv").open("x", newline="") as output,
        ):
            writer = None
            for index, data in enumerate(pool.map(_task, tasks), 1):
                if writer is None:
                    writer = csv.DictWriter(output, fieldnames=data[0].keys())
                    writer.writeheader()
                writer.writerows(data)
                output.flush()
                print(f"{index}/{len(tasks)} runs complete ({data[0]['seed']}, {data[0]['arm']})", flush=True)
    except BaseException as error:
        manifest.update(status="failed", error=repr(error))
        raise
    else:
        manifest.update(status="complete", runs=len(tasks))
    finally:
        manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    main()
