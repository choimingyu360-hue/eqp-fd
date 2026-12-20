"""특징 추출, 관리도, PCA 모델 검증."""
import numpy as np
import pytest
from scipy import stats

from fdc.evaluation import KEY_IDX, run_levels, score_alarms, split_by_chamber
from fdc.features import FEATURES, extract
from fdc.model import PCAModel
from fdc.sim import CHAMBERS, SENSORS, generate, make_wafer
from fdc.spc import CUSUM, EWMA, TEXTBOOK_ARL, Shewhart, arl


@pytest.fixture(scope="module")
def chambers():
    return split_by_chamber(generate(seed=21))


# ---------------- 특징
def test_feature_vector_shape_and_step_durations():
    w = make_wafer(np.random.default_rng(0), CHAMBERS[0], seq=10, fault="ENDPOINT")
    f = extract(w.trace, w.step_index)
    assert len(f) == len(FEATURES) == 29
    assert f[FEATURES.index("STAB.STEP_TIME.dur")] == 10
    assert f[FEATURES.index("MAIN.STEP_TIME.dur")] >= 42           # 종말점 지연 +4초


def test_arc_spike_shows_in_max_not_mean():
    rng = np.random.default_rng(3)
    w = make_wafer(rng, CHAMBERS[0], seq=5)
    base = extract(w.trace, w.step_index)
    tr = w.trace.copy()
    main = np.flatnonzero(w.step_index == 1)
    tr[main[10]:main[10] + 2, SENSORS.index("RF_FWD")] += 80
    spiked = extract(tr, w.step_index)
    d_max = spiked[FEATURES.index("MAIN.RF_FWD.max")] - base[FEATURES.index("MAIN.RF_FWD.max")]
    d_mean = spiked[FEATURES.index("MAIN.RF_FWD.mean")] - base[FEATURES.index("MAIN.RF_FWD.mean")]
    assert d_max > 70 and d_mean < 6


# ---------------- 관리도
def test_ewma_matches_hand_calculation():
    lam, L = 0.2, 3.0
    z = np.array([[1.0], [1.0], [1.0]])
    e = 0.0
    for t, x in enumerate(z[:, 0], 1):
        e = lam * x + (1 - lam) * e
        width = L * np.sqrt(lam / (2 - lam) * (1 - (1 - lam) ** (2 * t)))
    assert round(e, 3) == 0.488 and not EWMA(lam, L).run(z).any() and e < width


def test_cusum_signals_when_sum_exceeds_h():
    z = np.full((20, 1), 1.0)          # 1σ 이동: 매번 0.5씩 누적 → 11번째 점에서 5.5 > 5
    sig = np.flatnonzero(CUSUM().run(z))
    assert sig[0] == 10


@pytest.mark.parametrize("chart", [Shewhart(), EWMA(exact=False), CUSUM()])
def test_arl_close_to_textbook(chart):
    for shift, tol in ((0.0, 0.10), (1.0, 0.10)):
        assert abs(arl(chart, shift, runs=2500, seed=5) / TEXTBOOK_ARL[chart.name][shift] - 1) < tol


# ---------------- PCA
def test_t2_limit_formula(chambers):
    cd = chambers[0]
    m = PCAModel().fit(cd.X[:600], cd.since_pm[:600])
    k, n = m.k, m.n
    expect = k * (n - 1) * (n + 1) / (n * (n - k)) * stats.f.ppf(0.99, k, n - k)
    assert m.lim[0.99]["t2"] == pytest.approx(expect)
    assert m.lim[0.999]["t2"] > m.lim[0.99]["t2"] and m.lim[0.999]["spe"] > m.lim[0.99]["spe"]


def test_false_alarm_rate_near_nominal_on_unseen_normal_wafers(chambers):
    rates = []
    for cd in chambers:
        m = PCAModel().fit(cd.X[:600], cd.since_pm[:600])
        sc = m.score(cd.X[600:], cd.since_pm[600:])
        normal = cd.fault[600:] == ""
        rates.append((m.alarm_level(sc["t2"], sc["spe"])[normal] > 0).mean())
    assert 0.005 < np.mean(rates) < 0.04         # T² 또는 SPE 99% → 명목 약 2%


def test_leak_is_caught_by_spe_while_univariate_misses(chambers):
    r_pca = score_alarms(chambers, [run_levels("PCA+보정", c) > 0 for c in chambers])
    r_uni = score_alarms(chambers, [run_levels("Shewhart", c) > 0 for c in chambers])
    assert r_pca["recall"]["LEAK"] > 0.95 and r_uni["recall"]["LEAK"] < 0.3


def test_seasoning_compensation_removes_trend(chambers):
    cd = chambers[0]
    j = FEATURES.index("MAIN.DC_BIAS.mean")
    m = PCAModel(compensate=True).fit(cd.X[:600], cd.since_pm[:600])
    z = m.score(cd.X[:600], cd.since_pm[:600])["z"][:, j]
    raw_corr = abs(np.corrcoef(cd.X[:600, j], cd.since_pm[:600])[0, 1])
    comp_corr = abs(np.corrcoef(z, cd.since_pm[:600])[0, 1])
    assert raw_corr > 0.5 and comp_corr < 0.1


def test_top_contributor_matches_cause_for_mfc_drift(chambers):
    cd = chambers[1]
    m = PCAModel().fit(cd.X[:600], cd.since_pm[:600])
    idx = np.flatnonzero(cd.fault == "MFC_DRIFT")
    sc = m.score(cd.X[idx], cd.since_pm[idx])
    l = m.lim[0.99]
    tops = [next(iter(m.sensor_contrib(sc["c_t2"][i], sc["c_spe"][i], sc["t2"][i] / l["t2"],
                                        sc["spe"][i] / l["spe"]))) for i in range(len(idx))]
    assert np.mean([t == "CF4_FLOW" for t in tops]) > 0.9


def test_model_roundtrip_and_minimum_training_size(chambers):
    cd = chambers[2]
    m = PCAModel().fit(cd.X[:600], cd.since_pm[:600])
    m2 = PCAModel.from_bytes(m.to_bytes())
    a, b = m.score(cd.X[600:650], cd.since_pm[600:650]), m2.score(cd.X[600:650], cd.since_pm[600:650])
    assert np.allclose(a["t2"], b["t2"]) and np.allclose(a["spe"], b["spe"]) and m2.lim == m.lim
    with pytest.raises(ValueError):
        PCAModel().fit(cd.X[:40], cd.since_pm[:40])


def test_key_features_index_valid():
    assert len(KEY_IDX) == 10 and FEATURES[KEY_IDX[-1]] == "MAIN.STEP_TIME.dur"
