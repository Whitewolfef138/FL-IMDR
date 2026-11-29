#!/usr/bin/env python3
"""Compare regulation alone and full FL-IMDR on one paired market seed."""

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import sys

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ORIGINAL_SOURCES = {
    "governor_model.py": "2495873a98593c4ae5b73cef17f745bfd2f727977ada656fc5dd0d726b54a8f1",
    "insurance_model.py": "ac70cac6fc6434653f84e2179c4e9d5e2531be99d4b8fbf130cf8b1f00011143",
    "market_model.py": "971f358ca0e9a53bb89094cf009bd6693b1896076f9227cdbfe23d2b199edfd6",
    "patient_model.py": "24b719cc13c4e07a0bf99a4e92ebb928bfadc8c5f3394bd5e394dd4d8f5bbe00",
}
SEED = 101
PATIENTS = 100
MONTHS = 120
PROFILES = ("averse", "neutral", "seeking", "neutral")
INSURER_LR = 1e-4
GOVERNOR_LR = 1e-3
SETTINGS = {
    "initial_assign_pct": 0.10,
    "lock_in_rounds": 5,
    "coverage_target": 0.90,
    "coverage_gap_beta": 3.0,
    "cash_back_rate": 0.10,
    "min_cash_back": 150_000.0,
    "enforce_target": True,
    "clip_C": 1.0,
}
ARMS = {
    "regulation_only": {"fl_every_rounds": MONTHS + 1, "dp_sigma": 0.0},
    "full_fl_imdr": {"fl_every_rounds": 10, "dp_sigma": 0.05},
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


def snapshot(patients, insurers, governor):
    population = np.asarray([
        [p.age, p.income, p.credit_score, p.health_status, p.location, p.actual_risk,
         p.wanted_coverage, p.maximum_insurance_spending,
         -1 if p.insurer_id is None else p.insurer_id, p.current_cost, p.current_coverage]
        for p in patients
    ], dtype=np.float64)
    def model_hash(model):
        fingerprint = hashlib.sha256()
        for tensor in model.state_dict().values():
            fingerprint.update(tensor.cpu().numpy().tobytes())
        return fingerprint.hexdigest()

    states = {
        str(ins.id + 1): {
            name: model_hash(getattr(ins, f"{name}_model"))
            for name in ("risk", "coverage", "price")
        }
        for ins in insurers
    }
    numpy_state = np.random.get_state()
    return {
        "patient_and_contract_sha256": hashlib.sha256(population.tobytes()).hexdigest(),
        "insurer_model_sha256": states,
        "governor_model_sha256": model_hash(governor.global_goal),
        "initial_book_sizes": [sum(p.insurer_id == ins.id for p in patients) for ins in insurers],
        "numpy_state_sha256": hashlib.sha256(numpy_state[1].tobytes()).hexdigest(),
        "numpy_state_position": numpy_state[2],
        "torch_state_sha256": hashlib.sha256(torch.get_rng_state().numpy().tobytes()).hexdigest(),
    }


def simulate(seed, arm, observe_portfolios=None):
    from governor_model import Governor
    from insurance_model import Insurance
    from market_model import InsuranceMarket
    from patient_model import Patient

    claims = []

    class RecordedPatient(Patient):
        def claim_amount(self, n_mc=5, as_paid=False):
            amount = super().claim_amount(n_mc=n_mc, as_paid=as_paid)
            claims.append((self, amount))
            return amount

    np.random.seed(seed)
    torch.manual_seed(seed)
    patients = [RecordedPatient() for _ in range(PATIENTS)]
    insurers = [
        Insurance(i, lr=INSURER_LR).set_attitude_profile(profile)
        for i, profile in enumerate(PROFILES)
    ]
    if arm == "regulation_only":
        # The original profiles assign imitation strengths. Disable them after applying the profiles.
        for insurer in insurers:
            insurer.imitation_weight = 0.0
    governor = Governor(feature_dim=5, hidden=32, lr=GOVERNOR_LR)
    market = InsuranceMarket(patients, insurers, governor, **SETTINGS, **ARMS[arm])
    initial = snapshot(patients, insurers, governor)
    if observe_portfolios is not None:
        observe_portfolios(0, patients)
    insurer_rows, market_rows = [], []
    for month in range(1, MONTHS + 1):
        claims.clear()
        stats = market.run_round(month - 1)
        if observe_portfolios is not None:
            observe_portfolios(month, patients)
        books = {ins.id: stats["insurer_stats"][ins.id] for ins in insurers}
        book_sizes = {i: round(PATIENTS * book["market_share_final"]) for i, book in books.items()}
        entries = sum(book_sizes.values())
        # The final ledger is the last batch of calls to the archived claim sampler.
        final_claims = claims[len(claims) - entries:]
        distinct_claims = {}
        offset = 0
        for i, size in book_sizes.items():
            book_claims = final_claims[offset:offset + size]
            offset += size
            if any(p.insurer_id != i for p, _ in book_claims):
                raise RuntimeError(f"Final ledger ownership disagrees in {arm}, month {month}, insurer {i}")
            if not math.isclose(sum(amount for _, amount in book_claims), books[i]["claims_final"]):
                raise RuntimeError("Captured claims do not sum to the original final insurer ledger")
            for patient, amount in book_claims:
                distinct_claims.setdefault(patient, amount)
        insured = sum(p.has_insurance for p in patients)
        if len(distinct_claims) != insured or not math.isclose(insured / PATIENTS, stats["insured_pct"]):
            raise RuntimeError(f"Final patient and claims ledgers disagree in {arm}, month {month}")
        forced = stats.get("forced_enrollments", 0)
        subsidies = stats["patient_outcomes"]["gov_subsidy_total"]
        for i, book in books.items():
            portfolio = [p for p in patients if p.has_insurance and p.insurer_id == i]
            premium = sum(p.current_cost for p in portfolio)
            incurred_loss = sum(distinct_claims[p] for p in portfolio)
            insurer_rows.append({
                "seed": seed, "arm": arm, "month": month, "insurer": i + 1, "profile": PROFILES[i],
                "insured_patients": len(portfolio), "premium_revenue": premium,
                "simulated_incurred_losses": incurred_loss, "underwriting_margin": premium - incurred_loss,
                "archived_book_entries": book_sizes[i], "archived_premium_revenue": book["premium_final"],
                "archived_simulated_incurred_losses": book["claims_final"],
                "archived_underwriting_margin": book["profit_final"],
            })
        market_rows.append({
            "seed": seed, "arm": arm, "month": month, "insured_patients": insured,
            "insured_pct": 100 * insured / PATIENTS, "forced_enrollments": forced,
            "subsidy_total": subsidies, "federated_release": int(stats["fl_aggregated"]),
        })
    return initial, insurer_rows, market_rows, [ins.imitation_weight for ins in insurers]


def write_rows(path, rows):
    with path.open("x", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--original-code", type=Path, default=HERE.parent)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()
    root = args.original_code.resolve()
    try:
        hashes = check_original_code(root)
    except (FileNotFoundError, ValueError) as error:
        parser.error(str(error))
    if not 0 <= args.seed < 2**32:
        parser.error("Seed must be between 0 and 2**32 - 1")
    sys.path.insert(0, str(root))
    args.output.mkdir(parents=True)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)

    local_initial, local_insurers, local_market, local_imitation = simulate(args.seed, "regulation_only")
    full_initial, full_insurers, full_market, full_imitation = simulate(args.seed, "full_fl_imdr")
    if local_initial != full_initial:
        raise RuntimeError("The two arms have different market initializations")
    schedules = {}
    for arm, rows in (("regulation_only", local_market), ("full_fl_imdr", full_market)):
        interval = ARMS[arm]["fl_every_rounds"]
        schedule = list(range(interval, MONTHS + 1, interval))
        if [row["month"] for row in rows if row["federated_release"]] != schedule:
            raise RuntimeError(f"The federation schedule differs from the configured schedule for {arm}")
        schedules[arm] = schedule
    write_rows(args.output / "insurer_monthly.csv", local_insurers + full_insurers)
    write_rows(args.output / "market_monthly.csv", local_market + full_market)
    manifest = {
        "status": "complete", "archive_commit": "644182fdb5384368458c8bbeb9897c971f9e6bfa",
        "original_source_sha256": hashes,
        "runner_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "seed": args.seed, "patients": PATIENTS, "months": MONTHS, "insurer_profiles": PROFILES,
        "common_regulation_settings": SETTINGS, "federation_settings": ARMS, "release_months": schedules,
        "insurer_lr": INSURER_LR, "governor_lr": GOVERNOR_LR,
        "imitation_weights": {"regulation_only": local_imitation, "full_fl_imdr": full_imitation},
        "paired_initialization": local_initial,
        "numpy_version": np.__version__, "torch_version": torch.__version__,
    }
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    main()
