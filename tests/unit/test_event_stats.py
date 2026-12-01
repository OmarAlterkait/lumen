"""The multi-event comparison's statistics: unbiased with a noisy lumen, and they see a real difference."""

import numpy as np
import pytest

from lumen.compare import event


def _sample(rng, true, noise, scale=1.0):
    """Two lumen halves about ``true`` with Monte Carlo noise (variance ``noise * true``) and Geant4 Poisson counts."""
    halves = [np.maximum(true + rng.normal(0, np.sqrt(noise * true)), 0.0) for _ in range(2)]
    return halves[0], noise * true, halves[1], noise * true, rng.poisson(scale * true)


def test_an_exact_match_is_unbiased_even_with_a_noisy_lumen_and_few_counts():
    rng = np.random.default_rng(3)
    true = np.exp(rng.uniform(np.log(0.5), np.log(3000), size=(200, 400)))  # events x sensors, a wide range of counts
    r = event.statistics(*_sample(rng, true, noise=0.5), seed=1)
    assert abs(r["pull"].mean() - r["pull_toy"].mean()) < 0.01  # Geant4 as an exact match looks like the toys
    assert abs(r["pull"].std() - r["pull_toy"].std()) < 0.01
    assert abs(r["pull"].mean()) < 0.02  # and is centred: one lumen run doing both was -0.26 at this noise
    assert all(abs(q["z"]) < 4 for q in r["bins"])
    assert abs(np.nanmean(r["sensor_z"])) < 0.1 and 0.9 < np.std(r["event_z"]) < 1.1


def test_a_three_percent_difference_in_dim_sensors_is_seen_and_only_there():
    rng = np.random.default_rng(4)
    true = np.exp(rng.uniform(np.log(0.5), np.log(3000), size=(400, 600)))
    a, va, b, vb, n = _sample(rng, true, noise=0.5)
    n = np.where(true < 5, rng.poisson(1.03 * true), n)
    r = event.statistics(a, va, b, vb, n)
    low = [q for q in r["bins"] if q["hi"] <= 5]  # lumen's noise moves sensors between bins: each is diluted a little
    assert all(q["diff"] == pytest.approx(0.03, abs=4 * q["err"]) for q in low)
    assert sum(q["z"] ** 2 for q in low) > 25  # seen at more than 5 sigma together
    assert all(abs(q["z"]) < 4 for q in r["bins"] if q["lo"] >= 20)


def test_the_figure_draws(tmp_path):
    pytest.importorskip("matplotlib")
    import matplotlib as mpl

    mpl.use("Agg")
    from lumen.tools import plot

    rng = np.random.default_rng(5)
    true = np.exp(rng.uniform(0, 6, size=(20, 300)))
    r = event.statistics(*_sample(rng, true, noise=0.3))
    r |= dict(
        t=np.arange(100) * 4.0,
        times_lumen=np.exp(-np.arange(100) / 20) * 1e4,
        times_geant4=rng.poisson(np.exp(-np.arange(100) / 20) * 1e4),
    )
    plot.compare_events(r, title="toy").savefig(tmp_path / "e.png")


def test_a_group_wide_shift_from_event_to_event_shows_in_its_group_not_per_sensor():
    """An effect common to a group's sensors and varying by event (a correlated shift, 3 % per event in one half)
    leaves the per-sensor pulls near what an exact match gives but widens that group's per-event pulls only."""
    rng = np.random.default_rng(6)
    true = np.exp(rng.uniform(np.log(5), np.log(300), size=(300, 200)))
    a, va, b, vb, n = _sample(rng, true, noise=0.2)
    half = np.arange(200) < 100
    shift = 1 + 0.03 * rng.normal(size=(300, 1))
    n = np.where(half, rng.poisson(true * shift), n)
    r = event.statistics(a, va, b, vb, n, groups={"shifted": half, "plain": ~half})
    g = {q["name"]: q for q in r["groups"]}
    assert g["shifted"]["event_sd"] > 1.5  # seen in its group
    assert abs(g["plain"]["event_sd"] - 1) < 3 * g["plain"]["event_sd_err"]  # and not elsewhere
    assert abs(r["pull"].std() - r["pull_toy"].std()) < 0.1  # while per sensor it is hardly visible


def test_a_group_dark_in_some_events_has_its_per_event_pulls_from_the_events_it_expects_light_in():
    """A module far from the track expects no light in that event (variance 0): its per-event pulls are those of the
    events it is lit in, never 0 / 0."""
    rng = np.random.default_rng(7)
    true = np.exp(rng.uniform(np.log(5), np.log(300), size=(40, 20)))
    a, va, b, vb, n = _sample(rng, true, noise=0.2)
    far = np.arange(20) < 5
    dark = np.arange(40) < 10  # the first ten events light no sensor of the far module
    for x in (a, va, b, vb, n):
        x[np.ix_(dark, far)] = 0.0
    g = {q["name"]: q for q in event.statistics(a, va, b, vb, n, groups={"far": far})["groups"]}["far"]
    assert g["events"] == 30 and np.isfinite(g["event_mean"]) and np.isfinite(g["event_sd"])
    for x in (a, va, b, vb, n):  # dark in every event: no row (it tests nothing)
        x[:, far] = 0.0
    assert "far" not in {q["name"] for q in event.statistics(a, va, b, vb, n, groups={"far": far})["groups"]}


def _toy(rng, events=100, sensors=20, per=50.0, noise=0.5):
    """compare_events' result on toy counts: Geant4 Poisson about lumen, each event's tests as compare_band gives."""
    true = np.full((events, sensors), per)
    a, va, b, vb, n = _sample(rng, true, noise)
    res = event.statistics(a, va, b, vb, n)
    res["summary"] = [dict(n_ref=n[e].sum(), mu=b[e].sum(), mc_var=vb[e].sum(),
                           mean_time=dict(z=0.1, dt=0.01, dt_err=0.1, passed=True),
                           times=dict(ks_d=0.01, ks_p=0.5, ks_passed=True)) for e in range(events)]  # fmt: skip
    return res | dict(t=np.arange(3.0), times_lumen=np.ones(3), times_geant4=np.ones(3), groups=[])


def test_the_events_rows_take_each_per_event_family_at_alpha_over_its_tests():
    from lumen.tools import stats

    rng = np.random.default_rng(5)
    res, names = _toy(rng), [f"ev{i}" for i in range(100)]
    rows = {r["quantity"]: r for r in event.rows("toy", "ref", "cherenkov", res, names, tests=200)}
    assert all(r["pass"] is True for r in rows.values())
    assert rows["ratio cherenkov"]["value"] == pytest.approx(1.0, abs=4 * rows["ratio cherenkov"]["error"])
    lim = rows["event totals cherenkov"]["extra"]["z_limit"]
    assert lim == pytest.approx(stats.z_limit(level=stats.ALPHA / 200)) and 4.3 < lim < 4.4
    for z, ok in ((4.0, True), (5.0, False)):  # beyond ALPHA's 3, within (or not) its share of the 200 tests
        r = dict(res, event_z=np.where(np.arange(100) == 7, z, res["event_z"]))
        totals = next(x for x in event.rows("toy", "ref", "cherenkov", r, names, tests=200)
                      if x["quantity"] == "event totals cherenkov")  # fmt: skip
        assert totals["pass"] is ok and totals["extra"]["failing"] == ([] if ok else ["ev7"])
    r = dict(res, summary=[dict(s, times=dict(s["times"], ks_passed=False)) if i == 3 else s
                           for i, s in enumerate(res["summary"])])  # fmt: skip
    ks = next(x for x in event.rows("toy", "ref", "cherenkov", r, names, tests=200) if "arrival" in x["quantity"])
    assert ks["pass"] is False and ks["extra"]["failing"] == ["ev3"]


def test_the_events_rows_report_without_power_or_where_the_reference_does_not_gate():
    rng = np.random.default_rng(6)
    res, names = _toy(rng, events=10, sensors=2, per=1.0), [f"ev{i}" for i in range(10)]  # about 2 hits per event
    rows = {r["quantity"]: r for r in event.rows("toy", "ref", "scintillation", res, names, tests=10)}
    totals = rows["event totals scintillation"]
    assert totals["pass"] is None and totals["extra"]["no_power"] == 10  # no event can reject at ALPHA / 10
    rows = event.rows("toy", "ref", "scintillation", _toy(rng), [f"ev{i}" for i in range(100)], tests=100,
                      gated=False)  # fmt: skip
    assert all(r["pass"] is None for r in rows)
