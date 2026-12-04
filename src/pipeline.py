"""Synthetic admissions pipeline. No real patient data is used."""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
OBSERVATION_END = pd.Timestamp("2025-12-31")


def generate(seed=42, patients=1500):
    rng = np.random.default_rng(seed)
    records = []
    for patient in range(patients):
        age = int(rng.integers(18, 95))
        chronic = int(rng.poisson(1.5))
        date = pd.Timestamp("2022-01-01") + pd.Timedelta(days=int(rng.integers(0, 200)))
        for visit in range(int(rng.integers(2, 7))):
            date += pd.Timedelta(days=int(rng.integers(30, 450)))
            if date > OBSERVATION_END - pd.Timedelta(days=7):
                break
            length = int(rng.integers(1, 10))
            discharge = date + pd.Timedelta(days=length)
            records.append([f"p{patient:05}", f"e{patient:05}_{visit}", date, discharge,
                            age, chronic, length, round(float(rng.lognormal(9, .6)), 2)])
            # Artificial dependency introduces a learnable, non-clinical signal.
            probability = min(.08 + .045 * chronic + .003 * (age - 18), .65)
            if rng.random() < probability:
                date = discharge + pd.Timedelta(days=int(rng.integers(1, 31)))
                if date <= OBSERVATION_END - pd.Timedelta(days=7):
                    length2 = int(rng.integers(1, 8))
                    records.append([f"p{patient:05}", f"r{patient:05}_{visit}", date,
                                    date + pd.Timedelta(days=length2), age, chronic, length2,
                                    round(float(rng.lognormal(9, .6)), 2)])
    df = pd.DataFrame(records, columns=["patient_id", "encounter_id", "admission_date", "discharge_date", "age", "chronic_conditions", "length_of_stay", "claim_amount"])
    return df.sort_values(["patient_id", "admission_date", "encounter_id"]).reset_index(drop=True)


def validate(df):
    required = ["patient_id", "encounter_id", "admission_date", "discharge_date", "age", "chronic_conditions", "length_of_stay", "claim_amount"]
    missing = set(required) - set(df.columns)
    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")
    if df[required].isna().any().any():
        raise ValueError("Required fields contain null values")
    if ((df.discharge_date < df.admission_date) | (df.claim_amount < 0) | (df.age < 0)).any():
        raise ValueError("Invalid dates, ages or claim amounts")


def build_features(raw):
    raw = raw.copy()
    for col in ["admission_date", "discharge_date"]:
        raw[col] = pd.to_datetime(raw[col], errors="raise")
    validate(raw)
    # Identical replays are safe; conflicting records are rejected rather than silently chosen.
    raw = raw.drop_duplicates()
    if raw.encounter_id.duplicated().any():
        raise ValueError("Conflicting records share an encounter_id")
    raw = raw.sort_values(["patient_id", "admission_date", "encounter_id"]).reset_index(drop=True)
    group = raw.groupby("patient_id", sort=False)
    next_admission = group.admission_date.shift(-1)
    gap = (next_admission - raw.discharge_date).dt.days
    raw["readmitted_30d"] = ((gap >= 0) & (gap <= 30)).astype(int)
    raw["prior_admissions"] = group.cumcount()
    raw["prior_claim_amount"] = group.claim_amount.cumsum() - raw.claim_amount
    # Exclude incomplete outcome windows, including a 30-day purge at temporal split boundaries.
    return raw.loc[raw.discharge_date <= OBSERVATION_END - pd.Timedelta(days=30)].copy()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    for layer in ("bronze", "silver", "gold"):
        (DATA / layer).mkdir(parents=True, exist_ok=True)
    raw = generate(args.seed)
    raw.to_csv(DATA / "bronze" / "encounters.csv", index=False)
    features = build_features(raw)
    raw.drop_duplicates().to_csv(DATA / "silver" / "encounters.csv", index=False)
    features.to_csv(DATA / "gold" / "features.csv", index=False)
    print(f"Created {len(raw)} synthetic encounters and {len(features)} eligible feature rows")

if __name__ == "__main__":
    main()
