import numpy as np

from .data import Clicks, History, mature_mask
from .metrics import metrics
from .models import fit_exponential_delay, hazards, view


def verify_boundaries():
    h, w = 8, 3
    # Clicks at day zero include a conversion on day 2 and one on day 7.
    # The positive click on day 7 arrives by day 8 but is not mature then.
    clicks = Clicks(np.array([0, 0, 7]), np.zeros(3, dtype=int),
                    np.array([2, 7, 1]), np.array([.5, .5, .5]), 8)
    history = History(9, h)
    for t, (batch, arrivals, _) in enumerate(clicks.events(h)):
        if t == 2:
            assert view(history.cohort(1, 8), w)[2].sum() == 0
        history.ingest(t, clicks.group[batch], arrivals)
        if t == 2:
            assert view(history.cohort(1, 8), w)[2].sum() == 1
        if t == 7:
            caps, counts, visible = view(history.cohort(7, 7), w)
            events, risk = hazards(caps, counts, visible)
            assert caps.tolist() == [3] and counts.sum() - visible.sum() == 1
            assert history.sales[0].sum() == 2 and events.sum() == 1
            assert risk[0].tolist() == [2, 2, 1, 0, 0, 0, 0, 0]
            assert view(history.cohort(7, 7), h)[2].sum() == 2
    assert history.sales[7].sum() == 1
    assert mature_mask(clicks, 0, 9, h, 8).tolist() == [True, True, False]
    exp_cvr, exp_rate = fit_exponential_delay(
        np.array([[12, 8, 5, 3], [3, 5, 8, 12]], dtype=float),
        np.array([[10, 8, 5, 4], [15, 10, 8, 6]], dtype=float),
    )
    assert exp_cvr.shape == (2,) and exp_rate.shape == (2,)
    assert np.all(np.isfinite(exp_cvr)) and np.all((exp_cvr > 0) & (exp_cvr < 1))
    assert np.all(np.isfinite(exp_rate)) and np.all(exp_rate > 0)
    return {"feedback_visible_only_after_arrival": True,
            "late_feedback_right_censored_at_W": True,
            "tail_excluded_even_if_positive_already_visible": True,
            "parametric_exponential_baseline_finite": True}


def verify_results(clicks, config, results, bias, daily, tuning, selected, scored):
    h, test = config["horizon_days"], config["test_start"]
    tail = (clicks.day >= test) & ~scored
    assert np.all(clicks.day[scored] + h <= clicks.last_day)
    assert np.all(clicks.day[tail] + h > clicks.last_day)
    assert all(r["n"] == scored.sum() for r in results + bias)
    assert all(r["last_maturity_day"] < test for r in tuning)
    assert selected == min(tuning, key=lambda r: (r["objective"], r["threshold"]))["threshold"]
    assert all(r["as_of"] == r["day"] - 1 for r in daily)
    assert all(r["w_days"] in config["windows_days"] for r in daily)
    for aggregate in results:
        trace = [r for r in daily if r["scored_n"] and r["model"] == aggregate["model"]
                 and r["policy"] == aggregate["policy"]]
        assert sum(r["scored_n"] for r in trace) == aggregate["n"]
        for field in ("log_loss", "bias", "cvr", "mean_prediction"):
            weighted = sum(r[field] * r["scored_n"] for r in trace) / aggregate["n"]
            assert np.isclose(weighted, aggregate[field], atol=1e-12)
    for r in bias:
        assert np.isclose(r["mean_prediction"] - r["cvr"], r["label_bias"])
        if "truth_cvr" in r:
            assert np.isclose(r["mean_prediction"] - r["truth_cvr"], r["truth_bias"])
        assert np.isclose(abs(r["label_bias"]), r["label_abs"])
    assert metrics(np.array([True, False]), np.array([.5, .5]))["pr_auc_ap"] == .5
