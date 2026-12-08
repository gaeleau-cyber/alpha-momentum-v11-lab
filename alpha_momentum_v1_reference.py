"""Alpha Momentum V1 - moteur expérimental de scoring transversal.

Cette version est conçue pour être importée par une page Streamlit.
Elle n'envoie aucun ordre et ne remplace pas le score Atlantique V2.2.
Benchmark par défaut: ^STOXX50E (proxy provisoire; le STOXX Europe 600
n'est pas présent dans les historiques fournis).
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def _rank100(series: pd.Series, ascending: bool = True) -> pd.Series:
    """Percentile transversal, 0-100, en conservant les valeurs manquantes."""
    return series.rank(pct=True, ascending=ascending) * 100.0


def _safe_numeric(df: pd.DataFrame, col: str) -> pd.Series:
    if col in df:
        return pd.to_numeric(df[col], errors="coerce")
    return pd.Series(np.nan, index=df.index, dtype=float)


def build_alpha_momentum_features(prices: pd.DataFrame,
                                  benchmark: str = "^STOXX50E") -> pd.DataFrame:
    """Calcule les indicateurs point-in-time et le score /100 pour chaque date/titre.

    Colonnes requises: ticker,date,close,volume. OHLC sont nécessaires pour
    l'Ichimoku complet; s'ils manquent, cette composante reste indisponible.
    Les rendements et indicateurs à la date t n'utilisent que les données <= t.
    """
    if prices is None or prices.empty:
        return pd.DataFrame()
    x = prices.copy()
    x.columns = [str(c).strip().lower() for c in x.columns]
    required = {"ticker", "date", "close", "volume"}
    missing = required - set(x.columns)
    if missing:
        raise ValueError("Colonnes manquantes : " + ", ".join(sorted(missing)))
    for c in ("open", "high", "low"):
        if c not in x:
            x[c] = np.nan
    x["ticker"] = x["ticker"].astype(str).str.upper().str.strip()
    benchmark = str(benchmark).upper().strip()
    x["date"] = pd.to_datetime(x["date"], errors="coerce", utc=True).dt.tz_convert(None)
    for c in ("open", "high", "low", "close", "volume"):
        x[c] = pd.to_numeric(x[c], errors="coerce")
    x = x.dropna(subset=["ticker", "date", "close"])
    x = x[x.close > 0].sort_values(["ticker", "date"]).drop_duplicates(["ticker", "date"], keep="last").reset_index(drop=True)
    if x.empty:
        return x

    bench = x.loc[x.ticker.eq(benchmark), ["date", "close"]].copy()
    if bench.empty:
        raise ValueError(f"Benchmark {benchmark} absent des données chargées.")
    bench = bench.sort_values("date").drop_duplicates("date")
    bench["bench_ret"] = bench.close.pct_change()
    bench_idx = bench.set_index("date")["bench_ret"]

    eq = x.loc[~x.ticker.str.startswith("^")].copy().reset_index(drop=True)
    if eq.empty:
        return eq
    eq["ret1"] = eq.groupby("ticker").close.pct_change()
    eq["bench_ret"] = eq.date.map(bench_idx)
    g = eq.groupby("ticker", sort=False)

    for n in (20, 50, 100, 200):
        eq[f"mm{n}"] = g.close.transform(lambda s: s.rolling(n, min_periods=n).mean())
        eq[f"mm{n}_slope10"] = eq.groupby("ticker")[f"mm{n}"].transform(lambda s: s.pct_change(10))
    for n in (20, 60):
        eq[f"ret{n}"] = g.close.transform(lambda s: s.pct_change(n))
        bret = bench.set_index("date").close.pct_change(n)
        eq[f"bench_ret{n}"] = eq.date.map(bret)
        eq[f"relative{n}"] = eq[f"ret{n}"] - eq[f"bench_ret{n}"]

    # Alpha rolling: alpha annualisé = intercept quotidien * 252.
    for n in (252, 756):
        minp = int(n * 0.80)
        cov = eq.groupby("ticker", sort=False).apply(
            lambda z: z.ret1.rolling(n, min_periods=minp).cov(z.bench_ret),
            include_groups=False
        ).reset_index(level=0, drop=True).sort_index()
        var = eq.groupby("ticker", sort=False).bench_ret.transform(
            lambda s: s.rolling(n, min_periods=minp).var()
        )
        beta = cov / var.replace(0, np.nan)
        mean_stock = g.ret1.transform(lambda s: s.rolling(n, min_periods=minp).mean())
        mean_bench = g.bench_ret.transform(lambda s: s.rolling(n, min_periods=minp).mean())
        eq[f"beta{n}"] = beta
        eq[f"alpha{n}"] = (mean_stock - beta * mean_bench) * 252 * 100

    min63 = 50
    cov63 = eq.groupby("ticker", sort=False).apply(
        lambda z: z.ret1.rolling(63, min_periods=min63).cov(z.bench_ret),
        include_groups=False
    ).reset_index(level=0, drop=True).sort_index()
    var63 = g.bench_ret.transform(lambda s: s.rolling(63, min_periods=min63).var())
    eq["beta63"] = cov63 / var63.replace(0, np.nan)
    eq["vol63"] = g.ret1.transform(lambda s: s.rolling(63, min_periods=min63).std() * np.sqrt(252) * 100)

    vol_avg = g.volume.transform(lambda s: s.shift(1).rolling(20, min_periods=15).mean())
    eq["volume_ratio"] = eq.volume / vol_avg.replace(0, np.nan)

    # Ichimoku: nuage visible à la date t = spans calculés 26 séances plus tôt.
    hi9 = g.high.transform(lambda s: s.rolling(9, min_periods=9).max())
    lo9 = g.low.transform(lambda s: s.rolling(9, min_periods=9).min())
    hi26 = g.high.transform(lambda s: s.rolling(26, min_periods=26).max())
    lo26 = g.low.transform(lambda s: s.rolling(26, min_periods=26).min())
    hi52 = g.high.transform(lambda s: s.rolling(52, min_periods=52).max())
    lo52 = g.low.transform(lambda s: s.rolling(52, min_periods=52).min())
    eq["tenkan"] = (hi9 + lo9) / 2
    eq["kijun"] = (hi26 + lo26) / 2
    span_a_raw = (eq.tenkan + eq.kijun) / 2
    span_b_raw = (hi52 + lo52) / 2
    eq["senkou_a_visible"] = span_a_raw.groupby(eq.ticker).shift(26)
    eq["senkou_b_visible"] = span_b_raw.groupby(eq.ticker).shift(26)
    eq["kumo_top"] = eq[["senkou_a_visible", "senkou_b_visible"]].max(axis=1)
    eq["kumo_bottom"] = eq[["senkou_a_visible", "senkou_b_visible"]].min(axis=1)

    # Composantes sur 100. Les rangs sont calculés séparément à chaque date.
    eq["s_alpha1"] = eq.groupby("date").alpha252.transform(_rank100)
    eq["s_alpha3"] = eq.groupby("date").alpha756.transform(_rank100)
    eq["s_relative20"] = eq.groupby("date").relative20.transform(_rank100)
    eq["s_relative60"] = eq.groupby("date").relative60.transform(_rank100)

    ma_bits = pd.concat([
        (eq.close > eq[f"mm{n}"]).where(eq[f"mm{n}"].notna()).astype(float)
        for n in (20, 50, 100, 200)
    ] + [
        (eq.mm20_slope10 > 0).where(eq.mm20_slope10.notna()).astype(float),
        (eq.mm50_slope10 > 0).where(eq.mm50_slope10.notna()).astype(float),
    ], axis=1)
    eq["s_moving_averages"] = ma_bits.mean(axis=1) * 100

    ichi_parts = pd.concat([
        (eq.close > eq.kumo_top).where(eq.kumo_top.notna()).astype(float),
        (eq.tenkan > eq.kijun).where(eq.tenkan.notna() & eq.kijun.notna()).astype(float),
        (eq.senkou_a_visible > eq.senkou_b_visible).where(eq.senkou_a_visible.notna() & eq.senkou_b_visible.notna()).astype(float),
    ], axis=1)
    eq["s_ichimoku"] = ichi_parts.mean(axis=1) * 100

    # Volume: score élevé pour une activité supérieure à la moyenne, sans récompenser
    # indéfiniment les pics extrêmes.
    eq["s_volume"] = (50 + 35 * np.log(eq.volume_ratio.clip(lower=0.25, upper=3.0))).clip(0, 100)
    # Risque: volatilité modérée et bêta proche de 1. Un beta manquant reste neutre,
    # mais la couverture du score le signale explicitement.
    eq["s_volatility"] = eq.groupby("date").vol63.transform(lambda s: _rank100(s, ascending=False))
    eq["s_beta"] = (100 - (eq.beta63.clip(-1, 3) - 1.0).abs() * 30).clip(0, 100)
    eq["s_risk"] = (eq.s_volatility + eq.s_beta) / 2

    components = [
        ("s_alpha1", .10), ("s_alpha3", .10),
        ("s_relative20", .15), ("s_relative60", .10),
        ("s_moving_averages", .20), ("s_ichimoku", .15),
        ("s_volume", .10), ("s_risk", .10),
    ]
    numerator = sum(eq[col] * weight for col, weight in components)
    denominator = sum(eq[col].notna().astype(float) * weight for col, weight in components)
    eq["alpha_momentum_score"] = (numerator / denominator.replace(0, np.nan)).round(2)
    eq["score_coverage_pct"] = (denominator * 100).round(1)
    eq["score_status"] = np.select(
        [eq.score_coverage_pct >= 85, eq.score_coverage_pct >= 65],
        ["Couverture suffisante", "Couverture partielle"],
        default="Historique insuffisant",
    )
    eq["momentum_state"] = np.select(
        [
            (eq.alpha_momentum_score >= 75) & (eq.relative20 > 0) & (eq.close > eq.mm20),
            (eq.alpha_momentum_score >= 60),
        ],
        ["Potentiel à étudier", "Surveillance"],
        default="Pas de signal",
    )
    return eq.sort_values(["date", "alpha_momentum_score"], ascending=[True, False]).reset_index(drop=True)


def latest_alpha_momentum(prices: pd.DataFrame, benchmark: str = "^STOXX50E") -> pd.DataFrame:
    """Retourne la dernière observation disponible pour chaque action."""
    features = build_alpha_momentum_features(prices, benchmark=benchmark)
    if features.empty:
        return features
    return (features.sort_values("date").groupby("ticker", as_index=False).tail(1)
            .sort_values("alpha_momentum_score", ascending=False).reset_index(drop=True))
