import pandas as pd
import pytest
from src.pipeline import build_features, generate
from src.train import split_data


def test_generation_is_reproducible_and_replays_deduplicate():
    raw = generate(patients=30)
    pd.testing.assert_frame_equal(raw, generate(patients=30))
    assert len(build_features(pd.concat([raw, raw.iloc[:1]]))) == len(build_features(raw))


def test_conflicting_encounters_fail():
    raw = generate(patients=5)
    changed = raw.iloc[[0]].copy()
    changed["claim_amount"] += 1
    with pytest.raises(ValueError, match="Conflicting"):
        build_features(pd.concat([raw, changed]))


def test_time_split_has_purge():
    df = build_features(generate())
    train, test = split_data(df)
    assert (test.discharge_date.min() - train.discharge_date.max()).days > 30


def test_future_visits_do_not_change_prior_features():
    raw = generate(patients=20)
    features = build_features(raw)
    row = features.iloc[0]
    patient = raw[raw.patient_id == row.patient_id]
    truncated = raw[(raw.patient_id != row.patient_id) | (raw.admission_date <= row.admission_date)]
    earlier = build_features(truncated).set_index("encounter_id").loc[row.encounter_id]
    assert earlier.prior_admissions == row.prior_admissions
    assert earlier.prior_claim_amount == pytest.approx(row.prior_claim_amount)
