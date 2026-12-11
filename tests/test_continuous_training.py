import pandas as pd
import pytest
from sklearn.metrics import f1_score

from scripts.check_ct_trigger import split_live_batches
from scripts.continuous_train import mean_batch_macro_f1, temporal_split
from flight_delay.models.pipeline import CLASSES


def test_ct_validation_keeps_complete_batches_and_separates_dates():
    rows = []
    for batch, dates in {
        "early-1": ["2024-02-01"] * 3,
        "early-2": ["2024-02-02"] * 3,
        "boundary": ["2024-02-02", "2024-02-03", "2024-02-03"],
        "late": ["2024-02-03"] * 3,
    }.items():
        rows.extend(zip([batch] * 3, dates, CLASSES))
    data = pd.DataFrame(rows, columns=["request_id", "FlightDate", "target"])
    train, val = split_live_batches(data)
    assert set(train["request_id"]) == {"early-1", "early-2"}
    assert set(val["request_id"]) == {"late"}
    assert set(train["FlightDate"]).isdisjoint(val["FlightDate"])
    with pytest.raises(ValueError, match="distinct"):
        temporal_split(val, 0.25)


def test_mean_batch_f1_can_reject_candidate_with_higher_pooled_f1():
    truth = CLASSES * 21
    data = pd.DataFrame({"target": truth, "request_id": ["large"] * 60 + ["small"] * 3})
    production = CLASSES * 14 + ["on_time"] * 18 + CLASSES
    candidate = CLASSES * 20 + ["on_time"] * 3
    assert f1_score(truth, candidate, labels=CLASSES, average="macro") > f1_score(
        truth, production, labels=CLASSES, average="macro"
    )
    assert mean_batch_macro_f1(data, candidate) < mean_batch_macro_f1(data, production)
