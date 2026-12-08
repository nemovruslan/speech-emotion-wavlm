"""History features of the no-show model must not look into the future."""
import pandas as pd

from ser.noshow import build_features


def test_prior_counts_use_only_past_appointments():
    raw = pd.DataFrame({
        "patient": ["1", "1", "1"], "appointment_id": ["a", "b", "c"], "gender": ["F"] * 3,
        "scheduled": ["2016-05-01T08:00:00Z", "2016-05-01T09:00:00Z", "2016-05-10T08:00:00Z"],
        "appointment": ["2016-05-03T00:00:00Z", "2016-05-12T00:00:00Z", "2016-05-20T00:00:00Z"],
        "age": ["30"] * 3, "neighbourhood": ["X"] * 3, "scholarship": ["0"] * 3, "hypertension": ["0"] * 3,
        "diabetes": ["0"] * 3, "alcoholism": ["0"] * 3, "handicap": ["0"] * 3, "sms": ["0"] * 3,
        "no_show": ["Yes", "No", "No"]})
    df = build_features(raw).sort_values("day")
    # booked on 01.05 nothing has happened yet; the 10.05 booking sees only the 03.05 no-show
    assert df["prior_visits"].tolist() == [0, 0, 1]
    assert df["prior_noshows"].tolist() == [0, 0, 1]
