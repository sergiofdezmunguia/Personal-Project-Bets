"""Fase 5: modelo del movimiento apertura → cierre. Sin red: datos sintéticos."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src import movimiento as mv

SEASONS = ["2013/14", "2014/15", "2015/16", "2016/17"]


def _softmax(eta):
    e = np.exp(eta - eta.max(axis=1, keepdims=True))
    return e / e.sum(axis=1, keepdims=True)


def _odds(p, margin):
    return 1 / (p * (1 + margin))


def make_market(n_per_season: int = 600, beta: float = 0.6, seed: int = 3) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Mercado sintético: la media del mercado lleva información que Pinnacle incorpora al cierre
    (cierre = softmax(log apertura + β·desacuerdo de la media))."""
    rng = np.random.default_rng(seed)
    rows = []
    for s in SEASONS:
        start = pd.Timestamp(f"{s[:4]}-08-15")
        for i in range(n_per_season):
            rows.append({"season": s, "date": start + pd.Timedelta(days=i // 10), "league": "SP1",
                         "match_id": f"{s}_{i}"})  # fmt: skip
    df = pd.DataFrame(rows)
    n = len(df)
    eta_open = np.column_stack([rng.normal(0.3, 0.6, n), np.zeros(n), rng.normal(-0.1, 0.6, n)])
    p_open = _softmax(eta_open)
    signal = rng.normal(0, 0.15, (n, 2))  # desacuerdo de la media en local y visitante
    eta_avg = eta_open.copy()
    eta_avg[:, [0, 2]] += signal
    eta_close = eta_open.copy()
    eta_close[:, [0, 2]] += beta * signal + rng.normal(0, 0.03, (n, 2))
    books = {"pin_open": (p_open, 0.03), "avg_open": (_softmax(eta_avg), 0.06),
             "max_open": (_softmax(eta_avg + rng.normal(0, 0.02, (n, 3))), -0.01),
             "pin_close": (_softmax(eta_close), 0.025)}  # fmt: skip
    for prefix, (p, m) in books.items():
        o = _odds(p, m)
        for j, side in enumerate(mv.SIDES):
            df[f"{prefix}_{side}"] = o[:, j]
    rng2 = np.random.default_rng(seed + 1)
    dc = _softmax(eta_open + rng2.normal(0, 0.2, (n, 3)))
    X = pd.DataFrame({"dc_home": dc[:, 0], "dc_draw": dc[:, 1], "dc_away": dc[:, 2],
                      "elo_diff": rng2.normal(0, 100, n), "pi_diff": rng2.normal(0, 0.5, n)})  # fmt: skip
    return df, X


# ----------------------------------------------------------------------------- modelo


def test_gradient_matches_finite_differences():
    rng = np.random.default_rng(0)
    n, k = 50, 3
    p0 = _softmax(rng.normal(0, 0.5, (n, 3)))
    Z = rng.normal(0, 1, (n, k))
    T = _softmax(rng.normal(0, 0.5, (n, 3)))
    m = mv.OffsetSoftmaxSoft(l2=0.1)
    theta = rng.normal(0, 0.3, 2 * k + 2)
    _, g = m._loss_grad(theta, np.log(p0), Z, T)
    eps = 1e-6
    num = np.array([(m._loss_grad(theta + eps * e, np.log(p0), Z, T)[0]
                     - m._loss_grad(theta - eps * e, np.log(p0), Z, T)[0]) / (2 * eps)
                    for e in np.eye(len(theta))])  # fmt: skip
    np.testing.assert_allclose(g, num, rtol=1e-5, atol=1e-8)


def test_strong_penalty_and_no_movement_give_back_the_opening():
    rng = np.random.default_rng(1)
    p0 = _softmax(rng.normal(0, 0.5, (200, 3)))
    Z = rng.normal(0, 1, (200, 2))
    m = mv.OffsetSoftmaxSoft(l2=1e-3).fit(p0, Z, p0)  # el cierre es la apertura
    np.testing.assert_allclose(m.predict(p0, Z), p0, atol=1e-4)


def test_recovers_a_known_movement():
    df, _ = make_market(beta=0.6)
    F = mv.features(df, "mercado")
    p0, pc = mv.open_probs(df), mv.close_probs(df)
    m = mv.OffsetSoftmaxSoft(l2=1e-6).fit(p0, F.to_numpy(), pc)
    assert mv.kl(pc, m.predict(p0, F.to_numpy())).mean() < 0.3 * mv.kl(pc, p0).mean()


# ----------------------------------------------------------------------------- variables


def test_features_are_log_ratio_disagreements():
    df, X = make_market()
    F = mv.features(df, "mercado_modelo", X)
    r = df.iloc[0]
    expect = np.log(r["avg_open_draw"] / r["avg_open_home"]) - np.log(r["pin_open_draw"] / r["pin_open_home"])
    assert F["avg_open_vs_pin_home"].iloc[0] == pytest.approx(expect)
    dc = np.log(X["dc_away"].iloc[0] / X["dc_draw"].iloc[0]) - np.log(r["pin_open_draw"] / r["pin_open_away"])
    assert F["dc_vs_pin_away"].iloc[0] == pytest.approx(dc)
    # invariante a un margen proporcional en la casa
    df2 = df.copy()
    for s in mv.SIDES:
        df2[f"avg_open_{s}"] *= 0.97
    pd.testing.assert_frame_equal(mv.features(df2, "mercado"), mv.features(df, "mercado"))


def test_model_variant_needs_the_feature_cache_and_unknown_variants_fail():
    df, _ = make_market(n_per_season=20)
    with pytest.raises(ValueError):
        mv.features(df, "mercado_modelo")
    with pytest.raises(ValueError):
        mv.features(df, "otra")


# ----------------------------------------------------------------------------- antifuga


def _mutate_close(df, mask, factor=1.7):
    """Altera las cuotas de cierre de forma distinta en cada resultado (un factor común no basta:
    los log-cocientes no lo verían)."""
    out = df.copy()
    for side, f in zip(mv.SIDES, (factor, 1 / factor, 1 + (factor - 1) / 2), strict=True):
        cols = [c for c in df.columns if "_close_" in c and c.endswith(side)]
        out.loc[mask, cols] = out.loc[mask, cols] * f
    return out


@pytest.mark.parametrize("variant", mv.VARIANTS)
def test_features_never_read_closing_odds(variant):
    df, X = make_market(n_per_season=50)
    mut = _mutate_close(df, slice(None))
    pd.testing.assert_frame_equal(mv.features(mut, variant, X), mv.features(df, variant, X))


def test_a_leaky_feature_builder_is_caught_by_the_same_check():
    """Mutante: un desacuerdo calculado contra el cierre debe fallar la comprobación anterior."""
    df, _ = make_market(n_per_season=50)

    def leaky(d):
        F = mv.features(d, "mercado")
        F["fuga"] = np.log(d["pin_close_draw"] / d["pin_close_home"])
        return F

    with pytest.raises(AssertionError):
        pd.testing.assert_frame_equal(leaky(_mutate_close(df, slice(None))), leaky(df))


def test_walk_forward_never_sees_the_season_it_predicts_or_later_ones():
    df, _ = make_market()
    F = mv.features(df, "mercado")
    target = ["2015/16"]
    base, _ = mv.walk_forward(df, F, target, l2=1e-3)
    later = (df["season"] >= "2015/16").to_numpy()
    mut = _mutate_close(df, later, factor=1.3)  # cambia el cierre de la temporada y de las siguientes
    got, _ = mv.walk_forward(mut, mv.features(mut, "mercado"), target, l2=1e-3)
    pd.testing.assert_frame_equal(got, base)
    # en cambio, el cierre de una temporada anterior sí cambia el modelo (es su objetivo)
    mut2 = _mutate_close(df, (df["season"] == "2014/15").to_numpy(), factor=1.3)
    got2, _ = mv.walk_forward(mut2, F, target, l2=1e-3)
    assert not np.allclose(got2.dropna().to_numpy(), base.dropna().to_numpy())


def test_walk_forward_only_predicts_requested_seasons_and_beats_no_movement():
    df, _ = make_market()
    F = mv.features(df, "mercado")
    pred, coefs = mv.walk_forward(df, F, ["2015/16", "2016/17"], l2=1e-3)
    inside = df["season"].isin(["2015/16", "2016/17"]).to_numpy()
    assert pred[inside].notna().all().all() and pred[~inside].isna().all().all()
    assert set(coefs) == {"2015/16", "2016/17"}
    pc, p0 = mv.close_probs(df[inside]), mv.open_probs(df[inside])
    assert mv.kl(pc, pred[inside].to_numpy()).mean() < mv.kl(pc, p0).mean()


def test_rows_without_opening_odds_get_no_prediction():
    df, _ = make_market()
    idx = df.index[df["season"] == "2016/17"][:5]
    df.loc[idx, "pin_open_home"] = np.nan
    pred, _ = mv.walk_forward(df, mv.features(df, "mercado"), ["2016/17"], l2=1e-3)
    assert pred.loc[idx].isna().all().all()
    assert pred.loc[df.index[df["season"] == "2016/17"][5:]].notna().all().all()
