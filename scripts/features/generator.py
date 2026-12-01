from __future__ import annotations

import numpy as np
import pandas as pd

EPS = 1e-8

# Standard lookback grids from catalogue
SHORT_W = [3, 5, 8, 10, 13, 15]
MED_W = [20, 22, 30, 40, 55, 60]
LONG_W = [90, 120, 252]
ALL_W = SHORT_W + MED_W + LONG_W


def safe_div(a, b):
    return a / (b + np.where(b >= 0, EPS, -EPS))


def zscore(s: pd.Series, n: int) -> pd.Series:
    m = s.rolling(n, min_periods=max(3, n // 2)).mean()
    sd = s.rolling(n, min_periods=max(3, n // 2)).std()
    return (s - m) / (sd + EPS)


def pct_rank(s: pd.Series, n: int) -> pd.Series:
    return s.rolling(n, min_periods=max(5, n // 2)).rank(pct=True)


def streak(cond: pd.Series) -> pd.Series:
    c = cond.fillna(False).astype(int)
    return c.groupby((c == 0).cumsum()).cumsum()


def rsi_series(close: pd.Series, n: int) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = (-delta).clip(lower=0.0)
    avg_gain = gain.ewm(alpha=1.0 / n, min_periods=n, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1.0 / n, min_periods=n, adjust=False).mean()
    rs = avg_gain / (avg_loss + EPS)
    return 100.0 - (100.0 / (1.0 + rs))


def rolling_ols_slope_r2(s: pd.Series, n: int) -> tuple[pd.Series, pd.Series]:
    """Fast vectorized OLS slope and R^2 over window n."""
    x = np.arange(n, dtype=np.float64)
    x_mean = x.mean()
    xc = x - x_mean
    sxx = np.sum(xc ** 2)

    y = s.to_numpy(dtype=np.float64)
    # Convolve with reversed xc to compute rolling sum(xc * y)
    valid = np.isfinite(y)
    y_clean = np.where(valid, y, 0.0)

    weights = xc[::-1]
    sxy = np.convolve(y_clean, weights, mode="full")[: len(y)]
    sxy[: n - 1] = np.nan

    # Mask windows containing any NaN
    nan_cnt = np.convolve((~valid).astype(np.int32), np.ones(n, dtype=np.int32), mode="full")[: len(y)]
    sxy[nan_cnt > 0] = np.nan

    slope = sxy / (sxx + EPS)
    y_var = pd.Series(y, index=s.index).rolling(n).var(ddof=0).to_numpy()
    r2 = np.clip((slope ** 2) * (sxx / n) / (y_var + EPS), 0.0, 1.0)
    return pd.Series(slope, index=s.index), pd.Series(r2, index=s.index)


def winsorize_rolling(s: pd.Series, n: int = 60, z_lim: float = 3.5) -> pd.Series:
    m = s.rolling(n, min_periods=10).mean()
    sd = s.rolling(n, min_periods=10).std()
    return s.clip(lower=m - z_lim * sd, upper=m + z_lim * sd)


class FeatureBuilder:
    """Collects float32 features without DataFrame fragmentation and maintains a full registry."""

    def __init__(self, index: pd.Index, record_registry: bool = True):
        self.index = index
        self.record_registry = record_registry
        self.data: dict[str, np.ndarray] = {}
        self.registry: list[dict] = []

    def add(
        self,
        fid: str,
        family_id: int,
        family_name: str,
        series: pd.Series | np.ndarray,
        formula: str,
        params: str = "",
        lookback: int = 1,
        missing_policy: str = "leave_nan_for_trees",
    ) -> pd.Series:
        if isinstance(series, pd.Series):
            arr = series.to_numpy(dtype=np.float32, copy=False)
            out_s = series
        else:
            arr = np.asarray(series, dtype=np.float32)
            out_s = pd.Series(arr, index=self.index)

        arr = np.where(np.isfinite(arr), arr, np.nan).astype(np.float32)
        self.data[fid] = arr

        if self.record_registry:
            self.registry.append(
                {
                    "feature_id": fid,
                    "family_id": family_id,
                    "family_name": family_name,
                    "formula": formula,
                    "params": params,
                    "lookback": int(lookback),
                    "availability": "t_close",
                    "missing_policy": missing_policy,
                }
            )
        return out_s

    def to_dataframe(self) -> pd.DataFrame:
        return pd.DataFrame(self.data, index=self.index)


def generate_all_features(
    stock_df: pd.DataFrame,
    market_df: pd.DataFrame,
    sector_df: pd.DataFrame | None,
    record_registry: bool = True,
) -> tuple[pd.DataFrame, list[dict]]:
    """
    Generate 1,425+ point-in-time candidate features across all 20 families for a single stock.
    stock_df must have columns: date, open, high, low, close, volume (sorted by date).
    """
    df = stock_df.sort_values("date").drop_duplicates("date", keep="last").set_index("date")
    idx = df.index
    fb = FeatureBuilder(idx, record_registry=record_registry)

    o = df["open"].astype(np.float64)
    h = df["high"].astype(np.float64)
    l = df["low"].astype(np.float64)
    c = df["close"].astype(np.float64)
    v = df["volume"].astype(np.float64)

    prev_c = c.shift(1)
    ret1 = c.pct_change()
    log_c = np.log(c.clip(lower=EPS))
    log_ret1 = log_c.diff()
    rng = (h - l).clip(lower=0.0)
    body = c - o
    abs_body = body.abs()
    upper_wick = (h - np.maximum(o, c)).clip(lower=0.0)
    lower_wick = (np.minimum(o, c) - l).clip(lower=0.0)
    clv = safe_div(c - l, rng)
    tr = pd.concat([h - l, (h - prev_c).abs(), (l - prev_c).abs()], axis=1).max(axis=1)
    turnover = v * c
    log_v = np.log1p(v.clip(lower=0.0))
    log_to = np.log1p(turnover.clip(lower=0.0))

    # Align market & sector context to stock dates
    mkt = market_df.reindex(idx)
    b_close = mkt["bench_close"]
    b_ret1 = mkt["bench_ret_1"]

    if sector_df is not None:
        sec = sector_df.reindex(idx)
        sec_close = sec["sec_close"]
        sec_ret1 = sec["sec_ret_1"]
        sec_breadth = sec["sec_breadth"]
    else:
        sec_close = b_close
        sec_ret1 = b_ret1
        sec_breadth = mkt["adv_pct"]

    # Cache commonly reused intermediates
    atr_cache = {n: tr.rolling(n, min_periods=max(2, n // 2)).mean() for n in [5, 10, 14, 20, 30, 60]}
    sma_cache = {n: c.rolling(n, min_periods=max(3, n // 2)).mean() for n in [5, 8, 10, 13, 20, 30, 50, 55, 60, 90, 120, 200, 252]}
    ema_cache = {n: c.ewm(span=n, adjust=False).mean() for n in [5, 8, 10, 12, 13, 20, 26, 30, 50, 60, 90, 120, 200]}
    vol_cache = {n: log_ret1.rolling(n, min_periods=max(3, n // 2)).std() * np.sqrt(252.0) for n in [5, 10, 15, 20, 30, 60, 90, 120, 252]}
    roc_cache = {n: c.pct_change(n) for n in ALL_W}
    rsi_cache = {n: rsi_series(c, n) for n in [5, 7, 10, 14, 21, 30, 60]}
    vz_cache = {n: zscore(log_v, n) for n in [10, 20, 30, 60, 120]}

    # =========================================================================
    # FAMILY 1: Returns and price transformations (~85)
    # =========================================================================
    F1 = (1, "Returns and price transformations")
    for n in ALL_W:
        fb.add(f"f01_ret_{n}", *F1, roc_cache[n], "Close/Close[-n]-1", f"n={n}", n)
    for n in [1, 3, 5, 10, 20, 60, 120, 252]:
        fb.add(f"f01_logret_{n}", *F1, log_c.diff(n), "ln(Close/Close[-n])", f"n={n}", n)
    fb.add("f01_intraday_ret", *F1, safe_div(c, o) - 1.0, "Close/Open-1", "", 1)
    fb.add("f01_overnight_ret", *F1, safe_div(o, prev_c) - 1.0, "Open/PrevClose-1", "", 1)
    fb.add("f01_range_pct", *F1, safe_div(rng, prev_c), "(High-Low)/PrevClose", "", 1)
    fb.add("f01_clv", *F1, clv, "(Close-Low)/(High-Low)", "", 1)
    for n in [5, 10, 20, 60]:
        fb.add(f"f01_hi_excur_{n}", *F1, safe_div(h, c.shift(n)) - 1.0, "High/Close[-n]-1", f"n={n}", n)
        fb.add(f"f01_lo_excur_{n}", *F1, safe_div(l, c.shift(n)) - 1.0, "Low/Close[-n]-1", f"n={n}", n)
        fb.add(f"f01_ret_accel_{n}", *F1, roc_cache[n] - roc_cache[n].shift(n), "Ret(n)-Ret(n)[-n]", f"n={n}", 2 * n)
        fb.add(f"f01_ret_z_{n}", *F1, zscore(ret1, n), "ZScore(Ret1,n)", f"n={n}", n)
        fb.add(f"f01_pos_freq_{n}", *F1, (ret1 > 0).rolling(n).mean(), "Count(Ret>0,n)/n", f"n={n}", n)
        fb.add(f"f01_neg_freq_{n}", *F1, (ret1 < 0).rolling(n).mean(), "Count(Ret<0,n)/n", f"n={n}", n)
        fb.add(f"f01_best_ret_{n}", *F1, ret1.rolling(n).max(), "Max(Ret1,n)", f"n={n}", n)
        fb.add(f"f01_worst_ret_{n}", *F1, ret1.rolling(n).min(), "Min(Ret1,n)", f"n={n}", n)
        fb.add(f"f01_med_ret_{n}", *F1, ret1.rolling(n).median(), "Median(Ret1,n)", f"n={n}", n)
        fb.add(f"f01_ret_std_{n}", *F1, ret1.rolling(n).std(), "Std(Ret1,n)", f"n={n}", n)
        fb.add(f"f01_ret_wins_{n}", *F1, winsorize_rolling(roc_cache[n], 60), "Winsor(Ret(n))", f"n={n}", max(n, 60))
    for n, m in [(5, 60), (10, 60), (20, 120), (22, 252), (60, 252)]:
        fb.add(f"f01_ret_prank_{n}_{m}", *F1, pct_rank(roc_cache[n], m), "PctRank(Ret(n),m)", f"n={n},m={m}", n + m)
    for n in [5, 10, 20, 60, 120]:
        fb.add(f"f01_rel_ret_b_{n}", *F1, roc_cache[n] - b_close.pct_change(n), "StockRet-BenchRet", f"n={n}", n)

    # =========================================================================
    # FAMILY 2: Candle anatomy and price action (~72)
    # =========================================================================
    F2 = (2, "Candle anatomy and price action")
    body_pct = safe_div(abs_body, rng)
    up_wick_pct = safe_div(upper_wick, rng)
    lo_wick_pct = safe_div(lower_wick, rng)
    wick_imb = safe_div(lower_wick - upper_wick, rng)
    open_loc = safe_div(o - l, rng)
    wick_body_ratio = safe_div(upper_wick + lower_wick, abs_body)
    is_bull = (c > o).astype(np.float64)
    is_bear = (c < o).astype(np.float64)
    inside_day = ((h < h.shift(1)) & (l > l.shift(1))).astype(np.float64)
    outside_day = ((h > h.shift(1)) & (l < l.shift(1))).astype(np.float64)

    fb.add("f02_body_pct", *F2, body_pct, "abs(C-O)/(H-L)", "", 1)
    fb.add("f02_up_wick_pct", *F2, up_wick_pct, "UpperWick/Range", "", 1)
    fb.add("f02_lo_wick_pct", *F2, lo_wick_pct, "LowerWick/Range", "", 1)
    fb.add("f02_bull_flag", *F2, is_bull, "Close>Open", "", 1)
    fb.add("f02_bear_flag", *F2, is_bear, "Close<Open", "", 1)
    fb.add("f02_inside_day", *F2, inside_day, "H<H[-1] & L>L[-1]", "", 2)
    fb.add("f02_outside_day", *F2, outside_day, "H>H[-1] & L<L[-1]", "", 2)
    fb.add("f02_wick_imb", *F2, wick_imb, "(LoWick-UpWick)/Range", "", 1)
    fb.add("f02_open_loc", *F2, open_loc, "(Open-Low)/Range", "", 1)
    fb.add("f02_wick_body_ratio", *F2, wick_body_ratio.clip(upper=20.0), "TotalWick/(Body+eps)", "", 1)
    fb.add("f02_bull_streak", *F2, streak(c > o), "Consec(C>O)", "", 1)
    fb.add("f02_bear_streak", *F2, streak(c < o), "Consec(C<O)", "", 1)

    for n in [5, 10, 14, 20, 30, 60]:
        fb.add(f"f02_body_atr_{n}", *F2, safe_div(body, atr_cache[n]), "(C-O)/ATR(n)", f"n={n}", n)
        fb.add(f"f02_rng_z_{n}", *F2, zscore(safe_div(rng, c), n), "ZScore(Range/C,n)", f"n={n}", n)
        fb.add(f"f02_bull_freq_{n}", *F2, is_bull.rolling(n).mean(), "Mean(C>O,n)", f"n={n}", n)
        fb.add(f"f02_bear_freq_{n}", *F2, is_bear.rolling(n).mean(), "Mean(C<O,n)", f"n={n}", n)
        fb.add(f"f02_avg_body_{n}", *F2, safe_div(abs_body, c).rolling(n).mean(), "Mean(|C-O|/C,n)", f"n={n}", n)
        fb.add(f"f02_std_body_{n}", *F2, safe_div(abs_body, c).rolling(n).std(), "Std(|C-O|/C,n)", f"n={n}", n)
        fb.add(f"f02_clv_mean_{n}", *F2, clv.rolling(n).mean(), "Mean(CLV,n)", f"n={n}", n)
        fb.add(f"f02_wick_imb_mean_{n}", *F2, wick_imb.rolling(n).mean(), "Mean(WickImb,n)", f"n={n}", n)
        fb.add(f"f02_dir_consist_{n}", *F2, (np.sign(body)).rolling(n).mean().abs(), "|Mean(Sign(Body),n)|", f"n={n}", n)
        fb.add(f"f02_inside_cnt_{n}", *F2, inside_day.rolling(n).sum(), "Sum(InsideDay,n)", f"n={n}", n)

    # =========================================================================
    # FAMILY 3: Trend and moving-average structure (~94)
    # =========================================================================
    F3 = (3, "Trend and moving-average structure")
    for n in [5, 10, 20, 50, 60, 90, 120, 200, 252]:
        s = sma_cache[n]
        fb.add(f"f03_sma_dist_{n}", *F3, safe_div(c, s) - 1.0, "C/SMA(n)-1", f"n={n}", n)
        fb.add(f"f03_above_sma_{n}", *F3, (c > s).astype(np.float64), "C>SMA(n)", f"n={n}", n)
        fb.add(f"f03_sma_streak_{n}", *F3, streak(c > s), "Consec(C>SMA(n))", f"n={n}", n)
    for n in [5, 10, 20, 50, 60, 120, 200]:
        e = ema_cache[n]
        fb.add(f"f03_ema_dist_{n}", *F3, safe_div(c, e) - 1.0, "C/EMA(n)-1", f"n={n}", n)
        fb.add(f"f03_above_ema_{n}", *F3, (c > e).astype(np.float64), "C>EMA(n)", f"n={n}", n)
    for n, k in [(10, 3), (20, 5), (50, 10), (120, 20), (200, 20)]:
        fb.add(f"f03_sma_slope_{n}_{k}", *F3, safe_div(sma_cache[n], sma_cache[n].shift(k)) - 1.0, "SMA/SMA[-k]-1", f"n={n},k={k}", n + k)
        fb.add(f"f03_ema_slope_{n}_{k}", *F3, safe_div(ema_cache[n], ema_cache[n].shift(k)) - 1.0, "EMA/EMA[-k]-1", f"n={n},k={k}", n + k)
    for n, m in [(5, 20), (10, 30), (10, 50), (20, 50), (20, 120), (50, 200)]:
        sp_s = safe_div(sma_cache[n], sma_cache[m]) - 1.0
        sp_e = safe_div(ema_cache[n], ema_cache[m]) - 1.0
        fb.add(f"f03_sma_spread_{n}_{m}", *F3, sp_s, "SMA(n)/SMA(m)-1", f"n={n},m={m}", m)
        fb.add(f"f03_ema_spread_{n}_{m}", *F3, sp_e, "EMA(n)/EMA(m)-1", f"n={n},m={m}", m)
        fb.add(f"f03_ma_align_{n}_{m}", *F3, (sma_cache[n] > sma_cache[m]).astype(np.float64), "SMA(n)>SMA(m)", f"n={n},m={m}", m)
        fb.add(f"f03_ma_sep_acc_{n}_{m}", *F3, sp_s - sp_s.shift(5), "Spread-Spread[-5]", f"n={n},m={m}", m + 5)
        cross = ((sma_cache[n] > sma_cache[m]).astype(int).diff().abs()).rolling(60).sum()
        fb.add(f"f03_ma_cross_freq_{n}_{m}", *F3, cross, "CrossCount(60)", f"n={n},m={m}", m + 60)

    trend_eff_cache = {}
    for n in [10, 20, 30, 60, 120]:
        te = safe_div((c - c.shift(n)).abs(), c.diff().abs().rolling(n).sum())
        trend_eff_cache[n] = te
        fb.add(f"f03_trend_eff_{n}", *F3, te, "|C-C[-n]|/Sum(|dC|,n)", f"n={n}", n)
        sl, r2 = rolling_ols_slope_r2(log_c, n)
        fb.add(f"f03_reg_slope_{n}", *F3, sl, "OLS_Slope(lnC,n)", f"n={n}", n)
        fb.add(f"f03_reg_r2_{n}", *F3, r2, "OLS_R2(lnC,n)", f"n={n}", n)
        fb.add(f"f03_dist_hi_{n}", *F3, safe_div(c, h.rolling(n).max()) - 1.0, "C/Max(H,n)-1", f"n={n}", n)
        fb.add(f"f03_dist_lo_{n}", *F3, safe_div(c, l.rolling(n).min()) - 1.0, "C/Min(L,n)-1", f"n={n}", n)
    fb.add("f03_dist_hi_252", *F3, safe_div(c, h.rolling(252).max()) - 1.0, "C/Max(H,252)-1", "n=252", 252)
    fb.add("f03_dist_lo_252", *F3, safe_div(c, l.rolling(252).min()) - 1.0, "C/Min(L,252)-1", "n=252", 252)
    mtf = ((c > sma_cache[20]).astype(float) + (c > sma_cache[50]).astype(float) + (c > sma_cache[200]).astype(float)) / 3.0
    fb.add("f03_mtf_align", *F3, mtf, "Mean(C>SMA20,50,200)", "", 200)

    # =========================================================================
    # FAMILY 4: Momentum and acceleration (~82)
    # =========================================================================
    F4 = (4, "Momentum and acceleration")
    for n, m in [(5, 20), (10, 30), (15, 60), (20, 60), (22, 120), (60, 252)]:
        fb.add(f"f04_mom_spread_{n}_{m}", *F4, roc_cache[n] - roc_cache[m], "ROC(n)-ROC(m)", f"n={n},m={m}", m)
    for n in [5, 7, 10, 14, 21, 30, 60]:
        fb.add(f"f04_rsi_{n}", *F4, rsi_cache[n], "RSI(n)", f"n={n}", n)
        for k in [3, 5]:
            fb.add(f"f04_rsi_slope_{n}_{k}", *F4, rsi_cache[n] - rsi_cache[n].shift(k), "RSI(n)-RSI(n)[-k]", f"n={n},k={k}", n + k)
    for n in [5, 14, 21, 60]:
        lo_n = l.rolling(n).min()
        hi_n = h.rolling(n).max()
        stoch_k = safe_div(c - lo_n, hi_n - lo_n) * 100.0
        fb.add(f"f04_stoch_k_{n}", *F4, stoch_k, "StochK(n)", f"n={n}", n)
        fb.add(f"f04_stoch_d_{n}", *F4, stoch_k.rolling(3).mean(), "SMA(StochK,3)", f"n={n}", n + 3)
        fb.add(f"f04_willr_{n}", *F4, -100.0 * safe_div(hi_n - c, hi_n - lo_n), "WilliamsR(n)", f"n={n}", n)
        tp = (h + l + c) / 3.0
        tp_ma = tp.rolling(n).mean()
        mad = (tp - tp_ma).abs().rolling(n).mean()
        fb.add(f"f04_cci_{n}", *F4, safe_div(tp - tp_ma, 0.015 * mad), "CCI(n)", f"n={n}", n)
    for n, m, k in [(5, 13, 4), (12, 26, 9), (20, 50, 9)]:
        macd = safe_div(ema_cache[n] - ema_cache[m], c)
        sig = macd.ewm(span=k, adjust=False).mean()
        fb.add(f"f04_macd_{n}_{m}", *F4, macd, "(EMA(n)-EMA(m))/C", f"n={n},m={m}", m)
        fb.add(f"f04_macd_gap_{n}_{m}_{k}", *F4, macd - sig, "MACD-Signal", f"n={n},m={m},k={k}", m + k)
    for n, k in [(5, 3), (10, 5), (20, 5), (22, 10), (60, 20)]:
        fb.add(f"f04_mom_acc_{n}_{k}", *F4, roc_cache[n] - roc_cache[n].shift(k), "ROC(n)-ROC(n)[-k]", f"n={n},k={k}", n + k)
        fb.add(f"f04_mom_z_{n}", *F4, zscore(roc_cache[n], 60), "ZScore(ROC(n),60)", f"n={n}", n + 60)
        fb.add(f"f04_vol_adj_mom_{n}", *F4, safe_div(roc_cache[n], vol_cache[20]), "ROC(n)/Vol(20)", f"n={n}", max(n, 20))
    for n in [10, 20, 60]:
        p_sl = safe_div(c, c.shift(n)) - 1.0
        r_sl = (rsi_cache[14] - rsi_cache[14].shift(n)) / 100.0
        fb.add(f"f04_rsi_div_{n}", *F4, p_sl - r_sl, "PriceSlope-RSISlope", f"n={n}", max(n, 14))
        fb.add(f"f04_mom_prank_{n}", *F4, pct_rank(roc_cache[n], 120), "PctRank(ROC(n),120)", f"n={n}", n + 120)
    fb.add("f04_pos_ret_streak", *F4, streak(ret1 > 0), "Consec(Ret>0)", "", 1)
    fb.add("f04_neg_ret_streak", *F4, streak(ret1 < 0), "Consec(Ret<0)", "", 1)
    mom_agree = ((roc_cache[5] > 0).astype(float) + (roc_cache[20] > 0).astype(float) + (roc_cache[60] > 0).astype(float) + (roc_cache[120] > 0).astype(float)) / 4.0
    fb.add("f04_mom_agree", *F4, mom_agree, "Mean(ROC_5,20,60,120>0)", "", 120)

    # =========================================================================
    # FAMILY 5: Volatility and volatility regimes (~90)
    # =========================================================================
    F5 = (5, "Volatility and volatility regimes")
    log_hl = np.log(safe_div(h, l).clip(lower=EPS))
    log_co = np.log(safe_div(c, o).clip(lower=EPS))
    log_ho = np.log(safe_div(h, o).clip(lower=EPS))
    log_lo = np.log(safe_div(l, o).clip(lower=EPS))
    log_hc = np.log(safe_div(h, c).clip(lower=EPS))
    log_lc = np.log(safe_div(l, c).clip(lower=EPS))
    park_sq = (log_hl ** 2) / (4.0 * np.log(2.0))
    gk_sq = (0.5 * (log_hl ** 2) - (2.0 * np.log(2.0) - 1.0) * (log_co ** 2)).clip(lower=0.0)
    rs_sq = (log_ho * log_hc + log_lo * log_lc).clip(lower=0.0)

    for n in [5, 10, 15, 20, 30, 60, 90, 120, 252]:
        fb.add(f"f05_rvol_{n}", *F5, vol_cache[n], "Std(logRet,n)*sqrt(252)", f"n={n}", n)
    for n in [10, 20, 60]:
        fb.add(f"f05_park_vol_{n}", *F5, np.sqrt(park_sq.rolling(n).mean() * 252.0), "ParkinsonVol(n)", f"n={n}", n)
        fb.add(f"f05_gk_vol_{n}", *F5, np.sqrt(gk_sq.rolling(n).mean() * 252.0), "GarmanKlassVol(n)", f"n={n}", n)
        fb.add(f"f05_rs_vol_{n}", *F5, np.sqrt(rs_sq.rolling(n).mean() * 252.0), "RogersSatchellVol(n)", f"n={n}", n)
        fb.add(f"f05_vol_z_{n}", *F5, zscore(vol_cache[20], n), "ZScore(RVol20,n)", f"n={n}", n + 20)
        fb.add(f"f05_vol_prank_{n}", *F5, pct_rank(vol_cache[n], 252), "PctRank(RVol(n),252)", f"n={n}", n + 252)
        fb.add(f"f05_vol_persist_{n}", *F5, ret1.abs().rolling(n).corr(ret1.abs().shift(1)), "AutoCorr(|Ret|,1,n)", f"n={n}", n)
        fb.add(f"f05_tr_std_{n}", *F5, safe_div(tr, c).rolling(n).std(), "Std(TR/C,n)", f"n={n}", n)
        dn_v = ret1.clip(upper=0.0).rolling(n).std() * np.sqrt(252.0)
        up_v = ret1.clip(lower=0.0).rolling(n).std() * np.sqrt(252.0)
        fb.add(f"f05_dn_vol_{n}", *F5, dn_v, "DownsideVol(n)", f"n={n}", n)
        fb.add(f"f05_up_vol_{n}", *F5, up_v, "UpsideVol(n)", f"n={n}", n)
        fb.add(f"f05_vol_asym_{n}", *F5, safe_div(up_v, dn_v), "UpVol/DnVol", f"n={n}", n)

    atr_pct_cache = {}
    for n in [5, 10, 14, 20, 30, 60]:
        ap = safe_div(atr_cache[n], c)
        atr_pct_cache[n] = ap
        fb.add(f"f05_atr_pct_{n}", *F5, ap, "ATR(n)/Close", f"n={n}", n)
        fb.add(f"f05_avg_rng_{n}", *F5, safe_div(rng, c).rolling(n).mean(), "Mean(Range/C,n)", f"n={n}", n)
        fb.add(f"f05_atr_exp_{n}", *F5, safe_div(atr_cache[n], atr_cache[n].shift(5)) - 1.0, "ATR(n)/ATR(n)[-5]-1", f"n={n}", n + 5)

    for n, m in [(5, 20), (10, 30), (10, 60), (20, 60), (20, 120), (60, 252)]:
        fb.add(f"f05_vol_ratio_{n}_{m}", *F5, safe_div(vol_cache[n], vol_cache[m]), "RVol(n)/RVol(m)", f"n={n},m={m}", m)
    for n, m in [(5, 20), (10, 30), (10, 60), (14, 60), (20, 60)]:
        fb.add(f"f05_rng_comp_{n}_{m}", *F5, safe_div(atr_cache[n], atr_cache[m]), "ATR(n)/ATR(m)", f"n={n},m={m}", m)
    for n, k in [(10, 5), (20, 5), (20, 10), (60, 20)]:
        fb.add(f"f05_vol_chg_{n}_{k}", *F5, safe_div(vol_cache[n], vol_cache[n].shift(k)) - 1.0, "RVol/RVol[-k]-1", f"n={n},k={k}", n + k)

    hi_vol_flag = (vol_cache[20] > vol_cache[20].rolling(252, min_periods=60).quantile(0.75)).astype(np.float64)
    lo_vol_flag = (vol_cache[20] < vol_cache[20].rolling(252, min_periods=60).quantile(0.25)).astype(np.float64)
    for n in [20, 60]:
        fb.add(f"f05_hivol_freq_{n}", *F5, hi_vol_flag.rolling(n).mean(), "HiVolFreq(n)", f"n={n}", n + 252)
        fb.add(f"f05_lovol_freq_{n}", *F5, lo_vol_flag.rolling(n).mean(), "LoVolFreq(n)", f"n={n}", n + 252)
    fb.add("f05_vol_reg_trans", *F5, hi_vol_flag.diff().fillna(0.0), "Diff(HiVolRegime)", "", 252)

    # =========================================================================
    # FAMILY 6: Volume, turnover and participation (~100)
    # =========================================================================
    F6 = (6, "Volume and turnover")
    up_v_day = np.where(ret1 > 0, v, 0.0)
    dn_v_day = np.where(ret1 < 0, v, 0.0)
    up_v_s = pd.Series(up_v_day, index=idx)
    dn_v_s = pd.Series(dn_v_day, index=idx)

    for n in [3, 5, 10, 15, 20, 30, 60, 90, 120]:
        v_ma = v.rolling(n, min_periods=max(2, n // 2)).mean()
        to_ma = turnover.rolling(n, min_periods=max(2, n // 2)).mean()
        fb.add(f"f06_rvol_{n}", *F6, safe_div(v, v_ma), "Vol/SMA(Vol,n)", f"n={n}", n)
        fb.add(f"f06_rto_{n}", *F6, safe_div(turnover, to_ma), "TO/SMA(TO,n)", f"n={n}", n)
        fb.add(f"f06_vz_{n}", *F6, zscore(log_v, n), "ZScore(logVol,n)", f"n={n}", n)
        fb.add(f"f06_v_prank_{n}", *F6, pct_rank(v, n), "PctRank(Vol,n)", f"n={n}", n)
        fb.add(f"f06_to_prank_{n}", *F6, pct_rank(turnover, n), "PctRank(TO,n)", f"n={n}", n)
    for n in [5, 10, 20, 60]:
        v_sum = v.rolling(n).sum()
        fb.add(f"f06_v_roc_{n}", *F6, safe_div(v, v.shift(n)) - 1.0, "Vol/Vol[-n]-1", f"n={n}", n)
        fb.add(f"f06_up_v_share_{n}", *F6, safe_div(up_v_s.rolling(n).sum(), v_sum), "UpVol/TotVol", f"n={n}", n)
        fb.add(f"f06_dn_v_share_{n}", *F6, safe_div(dn_v_s.rolling(n).sum(), v_sum), "DnVol/TotVol", f"n={n}", n)
        fb.add(f"f06_v_cv_{n}", *F6, safe_div(v.rolling(n).std(), v.rolling(n).mean()), "Std(V)/Mean(V)", f"n={n}", n)
        fb.add(f"f06_v_consist_{n}", *F6, (v > v.rolling(n).mean()).rolling(n).mean(), "Freq(V>SMA(V))", f"n={n}", n)
        fb.add(f"f06_v_spike_freq_{n}", *F6, (v > 2.0 * v.rolling(20).mean()).rolling(n).mean(), "Freq(V>2*V20)", f"n={n}", max(n, 20))
        fb.add(f"f06_v_max_conc_{n}", *F6, safe_div(v.rolling(n).max(), v_sum), "Max(V)/Sum(V)", f"n={n}", n)
        fb.add(f"f06_to_med_{n}", *F6, np.log1p(turnover.rolling(n).median().clip(lower=0.0)), "log1p(MedTO,n)", f"n={n}", n)
        fb.add(f"f06_to_std_{n}", *F6, log_to.rolling(n).std(), "Std(logTO,n)", f"n={n}", n)
        fb.add(f"f06_v_rng_int_{n}", *F6, zscore(log_v, n) * safe_div(rng, c), "VolZ*RangePct", f"n={n}", n)
        fb.add(f"f06_vp_div_{n}", *F6, zscore(log_v, n) - zscore(ret1.abs(), n), "VolZ-AbsRetZ", f"n={n}", n)
        sl_v, _ = rolling_ols_slope_r2(log_v, n)
        fb.add(f"f06_v_slope_{n}", *F6, sl_v, "OLS_Slope(logV,n)", f"n={n}", n)
    for n, m in [(5, 20), (10, 30), (20, 60)]:
        fb.add(f"f06_v_acc_{n}_{m}", *F6, safe_div(v.rolling(n).mean(), v.rolling(m).mean()) - 1.0, "SMA(V,n)/SMA(V,m)-1", f"n={n},m={m}", m)
        fb.add(f"f06_to_growth_{n}_{m}", *F6, safe_div(turnover.rolling(n).mean(), turnover.rolling(m).mean()) - 1.0, "TO(n)/TO(m)-1", f"n={n},m={m}", m)

    # =========================================================================
    # FAMILY 7: Price-volume relationships (~80)
    # =========================================================================
    F7 = (7, "Price-volume relationships")
    signed_v = np.sign(ret1.fillna(0.0)) * v
    obv = signed_v.cumsum()
    mfm = safe_div((c - l) - (h - c), rng)
    mfv = mfm * v
    adl = mfv.cumsum()
    vpt = (ret1.fillna(0.0) * v).cumsum()
    tp = (h + l + c) / 3.0
    raw_mf = tp * v
    pos_mf = np.where(tp > tp.shift(1), raw_mf, 0.0)
    neg_mf = np.where(tp < tp.shift(1), raw_mf, 0.0)
    pos_mf_s = pd.Series(pos_mf, index=idx)
    neg_mf_s = pd.Series(neg_mf, index=idx)

    for n in [5, 10, 14, 20, 30, 60]:
        fb.add(f"f07_obv_z_{n}", *F7, zscore(obv, n), "ZScore(OBV,n)", f"n={n}", n)
        fb.add(f"f07_obv_chg_{n}", *F7, safe_div(obv - obv.shift(n), v.rolling(n).sum()), "dOBV/SumV", f"n={n}", n)
        mfr = safe_div(pos_mf_s.rolling(n).sum(), neg_mf_s.rolling(n).sum())
        mfi = 100.0 - (100.0 / (1.0 + mfr))
        cmf = safe_div(mfv.rolling(n).sum(), v.rolling(n).sum())
        fb.add(f"f07_mfi_{n}", *F7, mfi, "MFI(n)", f"n={n}", n)
        fb.add(f"f07_mfi_mom_{n}", *F7, mfi - mfi.shift(5), "MFI(n)-MFI(n)[-5]", f"n={n}", n + 5)
        fb.add(f"f07_cmf_{n}", *F7, cmf, "CMF(n)", f"n={n}", n)
        fb.add(f"f07_cmf_mom_{n}", *F7, cmf - cmf.shift(5), "CMF(n)-CMF(n)[-5]", f"n={n}", n + 5)
        fi = (c.diff() * v).ewm(span=n, adjust=False).mean()
        fb.add(f"f07_force_z_{n}", *F7, zscore(fi, max(20, n)), "ZScore(ForceIdx(n))", f"n={n}", max(20, n))
        fb.add(f"f07_vpt_chg_{n}", *F7, safe_div(vpt - vpt.shift(n), v.rolling(n).sum()), "dVPT/SumV", f"n={n}", n)
        fb.add(f"f07_ret_v_corr_{n}", *F7, ret1.rolling(n).corr(log_v), "Corr(Ret,logV,n)", f"n={n}", n)
        fb.add(f"f07_up_dn_v_rat_{n}", *F7, np.log1p(safe_div(up_v_s.rolling(n).sum(), dn_v_s.rolling(n).sum()).clip(lower=0.0, upper=50.0)), "log(UpV/DnV)", f"n={n}", n)
        fb.add(f"f07_clv_vz_{n}", *F7, clv * zscore(log_v, n), "CLV*VolZ(n)", f"n={n}", n)
        fb.add(f"f07_v_conf_{n}", *F7, roc_cache[n] * safe_div(v, v.rolling(n).mean()), "ROC(n)*RVOL(n)", f"n={n}", n)
        fb.add(f"f07_acc_freq_{n}", *F7, (signed_v > 0).rolling(n).mean(), "Freq(SignedV>0,n)", f"n={n}", n)
    for n in [10, 20, 60]:
        sl_obv, _ = rolling_ols_slope_r2(zscore(obv, 60).fillna(0.0), n)
        sl_adl, _ = rolling_ols_slope_r2(zscore(adl, 60).fillna(0.0), n)
        sl_p, _ = rolling_ols_slope_r2(log_c, n)
        fb.add(f"f07_obv_slope_{n}", *F7, sl_obv, "Slope(OBV_Z,n)", f"n={n}", n + 60)
        fb.add(f"f07_adl_slope_{n}", *F7, sl_adl, "Slope(ADL_Z,n)", f"n={n}", n + 60)
        fb.add(f"f07_obv_p_div_{n}", *F7, sl_p * 100.0 - sl_obv, "PriceSlope-OBVSlope", f"n={n}", n + 60)
        fb.add(f"f07_vol_eff_{n}", *F7, safe_div(ret1.abs(), log_to).rolling(n).mean(), "Mean(|Ret|/logTO,n)", f"n={n}", n)

    # =========================================================================
    # FAMILY 8: Breakout, resistance and support (~80) — STRICTLY shift(1)
    # =========================================================================
    F8 = (8, "Breakout, resistance and support")
    bo_dist_cache = {}
    for n in [10, 20, 30, 55, 60, 90, 120, 252]:
        prev_hi = h.shift(1).rolling(n, min_periods=max(5, n // 2)).max()
        prev_lo = l.shift(1).rolling(n, min_periods=max(5, n // 2)).min()
        bo_d = safe_div(c, prev_hi) - 1.0
        bo_dist_cache[n] = bo_d
        bo_flag = (c > prev_hi).astype(np.float64)
        fb.add(f"f08_bo_dist_{n}", *F8, bo_d, "C/PrevMax(H,n)-1", f"n={n}", n)
        fb.add(f"f08_bo_flag_{n}", *F8, bo_flag, "C>PrevMax(H,n)", f"n={n}", n)
        fb.add(f"f08_rng_pos_{n}", *F8, safe_div(c - prev_lo, prev_hi - prev_lo), "(C-PrevLo)/(PrevHi-PrevLo)", f"n={n}", n)
        fb.add(f"f08_bo_persist_{n}", *F8, streak(c > prev_hi), "Consec(C>PrevHi)", f"n={n}", n)
        fb.add(f"f08_res_tests_{n}", *F8, (h >= prev_hi * 0.98).rolling(n).sum(), "Count(H>=0.98*PrevHi)", f"n={n}", n)
        fb.add(f"f08_sup_tests_{n}", *F8, (l <= prev_lo * 1.02).rolling(n).sum(), "Count(L<=1.02*PrevLo)", f"n={n}", n)
        fb.add(f"f08_res_comp_{n}", *F8, bo_d - bo_d.shift(5), "d(BoDist(n),5)", f"n={n}", n + 5)
        sup_d = safe_div(c, prev_lo) - 1.0
        fb.add(f"f08_sup_comp_{n}", *F8, sup_d - sup_d.shift(5), "d(SupDist(n),5)", f"n={n}", n + 5)

    for n in [20, 55, 120, 252]:
        prev_hi = h.shift(1).rolling(n, min_periods=max(5, n // 2)).max()
        bo_flag = (c > prev_hi).astype(np.float64)
        rvol20 = safe_div(v, v.rolling(20).mean())
        fb.add(f"f08_bo_vol_{n}", *F8, bo_flag * rvol20, "BoFlag*RVOL20", f"n={n}", n)
        fb.add(f"f08_bo_clv_{n}", *F8, bo_flag * clv, "BoFlag*CLV", f"n={n}", n)
        fb.add(f"f08_bo_rng_exp_{n}", *F8, bo_flag * safe_div(rng, atr_cache[20]), "BoFlag*Range/ATR20", f"n={n}", n)
        # Failed breakout: broke above prev_hi yesterday, closed back below today
        failed_bo = ((c.shift(1) > prev_hi.shift(1)) & (c < prev_hi.shift(1))).astype(np.float64)
        fb.add(f"f08_failed_bo_cnt_{n}", *F8, failed_bo.rolling(60).sum(), "Sum(FailedBO,60)", f"n={n}", n + 60)
        tot_bo = bo_flag.rolling(60).sum()
        fb.add(f"f08_false_bo_rat_{n}", *F8, safe_div(failed_bo.rolling(60).sum(), tot_bo + 1.0), "FailedBO/(TotBO+1)", f"n={n}", n + 60)
        vol_bo = ((bo_flag > 0) & (rvol20 > 1.5)).astype(np.float64)
        fb.add(f"f08_vol_bo_freq_{n}", *F8, safe_div(vol_bo.rolling(60).sum(), tot_bo + 1.0), "VolConfirmedBO/TotBO", f"n={n}", n + 60)

    # =========================================================================
    # FAMILY 9: Base formation and consolidation (~70)
    # =========================================================================
    F9 = (9, "Base formation and consolidation")
    hl_flag = (l > l.shift(1)).astype(np.float64)
    lh_flag = (h < h.shift(1)).astype(np.float64)
    narrow_flag = (rng < rng.rolling(20).median() * 0.7).astype(np.float64)
    vol_decl_streak = streak(v < v.shift(1))
    fb.add("f09_vol_decl_streak", *F9, vol_decl_streak, "Consec(V<V[-1])", "", 2)

    base_tight_cache = {}
    vol_dry_cache = {}
    for n in [10, 15, 20, 30, 40, 60, 90]:
        hi_n = h.rolling(n).max()
        lo_n = l.rolling(n).min()
        bw = safe_div(hi_n - lo_n, c)
        fb.add(f"f09_base_width_{n}", *F9, bw, "(MaxH-MinL)/C", f"n={n}", n)
        fb.add(f"f09_base_depth_{n}", *F9, 1.0 - safe_div(c, hi_n), "1-C/MaxH", f"n={n}", n)
        fb.add(f"f09_base_contr_{n}", *F9, bw - bw.shift(5), "d(BaseWidth,5)", f"n={n}", n + 5)
        fb.add(f"f09_hl_cnt_{n}", *F9, hl_flag.rolling(n).mean(), "Mean(HigherLow,n)", f"n={n}", n)
        fb.add(f"f09_lh_cnt_{n}", *F9, lh_flag.rolling(n).mean(), "Mean(LowerHigh,n)", f"n={n}", n)
        fb.add(f"f09_price_stab_{n}", *F9, ret1.abs().rolling(n).median(), "Median(|Ret|,n)", f"n={n}", n)
        fb.add(f"f09_tight_freq_{n}", *F9, narrow_flag.rolling(n).mean(), "Mean(NarrowRng,n)", f"n={n}", n)
        fb.add(f"f09_base_bo_pres_{n}", *F9, safe_div(c - lo_n, hi_n - lo_n) / (bw + 0.01), "RngPos/(BaseWidth+0.01)", f"n={n}", n)
        # Base duration: consecutive days inside current 20% band
        in_base = (bw < 0.20)
        fb.add(f"f09_base_dur_{n}", *F9, streak(in_base), "Consec(BaseWidth<20%)", f"n={n}", n)

    for n, m in [(5, 20), (10, 30), (10, 60), (20, 60)]:
        vd = safe_div(v.rolling(n).mean(), v.rolling(m).mean())
        rt = safe_div(tr.rolling(n).mean(), tr.rolling(m).mean())
        vol_dry_cache[(n, m)] = vd
        base_tight_cache[(n, m)] = rt
        fb.add(f"f09_vol_dryup_{n}_{m}", *F9, vd, "SMA(V,n)/SMA(V,m)", f"n={n},m={m}", m)
        fb.add(f"f09_rng_tight_{n}_{m}", *F9, rt, "SMA(TR,n)/SMA(TR,m)", f"n={n},m={m}", m)
        fb.add(f"f09_base_qual_{n}_{m}", *F9, (1.0 / (rt + 0.1)) * (1.0 / (vd + 0.1)), "Tightness*DryUp", f"n={n},m={m}", m)

    # =========================================================================
    # FAMILY 10: Gap and opening behaviour (~45)
    # =========================================================================
    F10 = (10, "Gap and opening behaviour")
    gap = safe_div(o, prev_c) - 1.0
    gap_dir = np.sign(gap.fillna(0.0))
    intraday = safe_div(c, o) - 1.0
    gap_rev = ((gap * intraday) < 0).astype(np.float64)
    gap_cont = ((gap * intraday) > 0).astype(np.float64)
    gap_fill = np.where(gap > 0, safe_div(o - l, o - prev_c), np.where(gap < 0, safe_div(h - o, prev_c - o), 0.0))
    gap_fill_s = pd.Series(np.clip(gap_fill, 0.0, 2.0), index=idx)

    fb.add("f10_gap_pct", *F10, gap, "Open/PrevClose-1", "", 1)
    fb.add("f10_gap_dir", *F10, gap_dir, "Sign(Gap)", "", 1)
    fb.add("f10_gap_fill", *F10, gap_fill_s, "GapFillProxy", "", 1)
    fb.add("f10_gap_ft", *F10, intraday * gap_dir, "IntradayRet*Sign(Gap)", "", 1)
    fb.add("f10_gap_vol", *F10, gap.abs() * safe_div(v, v.rolling(20).mean()), "|Gap|*RVOL20", "", 20)
    for n in [5, 10, 14, 20, 60]:
        fb.add(f"f10_gap_atr_{n}", *F10, safe_div(o - prev_c, atr_cache[n]), "Gap/ATR(n)", f"n={n}", n)
    for n in [10, 20, 60, 120]:
        fb.add(f"f10_gap_rev_freq_{n}", *F10, gap_rev.rolling(n).mean(), "Mean(GapRev,n)", f"n={n}", n)
        fb.add(f"f10_gap_cont_freq_{n}", *F10, gap_cont.rolling(n).mean(), "Mean(GapCont,n)", f"n={n}", n)
        fb.add(f"f10_pos_gap_freq_{n}", *F10, (gap > 0.005).rolling(n).mean(), "Mean(Gap>0.5%,n)", f"n={n}", n)
        fb.add(f"f10_neg_gap_freq_{n}", *F10, (gap < -0.005).rolling(n).mean(), "Mean(Gap<-0.5%,n)", f"n={n}", n)
        fb.add(f"f10_avg_pos_gap_{n}", *F10, gap.clip(lower=0.0).rolling(n).mean(), "Mean(PosGap,n)", f"n={n}", n)
        fb.add(f"f10_avg_neg_gap_{n}", *F10, gap.clip(upper=0.0).rolling(n).mean(), "Mean(NegGap,n)", f"n={n}", n)
        fb.add(f"f10_gap_std_{n}", *F10, gap.rolling(n).std(), "Std(Gap,n)", f"n={n}", n)
        fb.add(f"f10_gap_z_{n}", *F10, zscore(gap, n), "ZScore(Gap,n)", f"n={n}", n)
        fb.add(f"f10_gap_prank_{n}", *F10, pct_rank(gap.abs(), n), "PctRank(|Gap|,n)", f"n={n}", n)

    # =========================================================================
    # FAMILY 11: Drawdown and downside-risk features (~65)
    # =========================================================================
    F11 = (11, "Drawdown and downside risk")
    dd_cache = {}
    for n in [10, 20, 40, 60, 120, 252]:
        roll_max = c.rolling(n, min_periods=max(5, n // 2)).max()
        roll_min = c.rolling(n, min_periods=max(5, n // 2)).min()
        cur_dd = safe_div(c, roll_max) - 1.0
        dd_cache[n] = cur_dd
        max_dd = cur_dd.rolling(n, min_periods=max(5, n // 2)).min()
        ulcer = np.sqrt((cur_dd ** 2).rolling(n, min_periods=max(5, n // 2)).mean())
        recov = safe_div(safe_div(c, roll_min) - 1.0, max_dd.abs() + 0.01)
        fb.add(f"f11_cur_dd_{n}", *F11, cur_dd, "C/RollMax(n)-1", f"n={n}", n)
        fb.add(f"f11_max_dd_{n}", *F11, max_dd, "Min(CurDD,n)", f"n={n}", n)
        fb.add(f"f11_ulcer_{n}", *F11, ulcer, "UlcerIndex(n)", f"n={n}", n)
        fb.add(f"f11_recov_rat_{n}", *F11, recov.clip(upper=10.0), "GainFromTrough/|MaxDD|", f"n={n}", n)
        fb.add(f"f11_dd_acc_{n}", *F11, cur_dd - cur_dd.shift(5), "d(CurDD,5)", f"n={n}", n + 5)
        fb.add(f"f11_dd_dur_{n}", *F11, streak(c < roll_max), "Consec(C<RollMax)", f"n={n}", n)
        # Expected shortfall proxy (mean of returns in bottom 10%)
        q10 = ret1.rolling(n, min_periods=max(5, n // 2)).quantile(0.10)
        es = ret1.where(ret1 <= q10).rolling(n, min_periods=1).mean().fillna(q10)
        fb.add(f"f11_es_proxy_{n}", *F11, es, "Mean(Ret<=Q10,n)", f"n={n}", n)
        fb.add(f"f11_tail_loss_freq_{n}", *F11, (ret1 < -0.03).rolling(n).mean(), "Freq(Ret<-3%,n)", f"n={n}", n)
        fb.add(f"f11_gap_dn_freq_{n}", *F11, (gap < -0.015).rolling(n).mean(), "Freq(Gap<-1.5%,n)", f"n={n}", n)
        fb.add(f"f11_lrg_dn_day_{n}", *F11, ((ret1 < -0.02) & (rng > 1.5 * atr_cache[14])).rolling(n).mean(), "Freq(LargeDnCandle,n)", f"n={n}", n)

    # Downside beta vs benchmark
    dn_b_mask = b_ret1 < 0
    r_dn_b = ret1.where(dn_b_mask)
    b_dn_b = b_ret1.where(dn_b_mask)
    dn_beta_cache = {}
    for n in [60, 120, 252]:
        cov = r_dn_b.rolling(n, min_periods=15).cov(b_dn_b)
        var = b_dn_b.rolling(n, min_periods=15).var()
        db = safe_div(cov, var).clip(-5.0, 5.0)
        dn_beta_cache[n] = db
        fb.add(f"f11_dn_beta_{n}", *F11, db, "DownsideBeta(n)", f"n={n}", n)
    fb.add("f11_dn_vol_rat_20_60", *F11, safe_div(ret1.clip(upper=0).rolling(20).std(), ret1.clip(upper=0).rolling(60).std()), "DnVol20/DnVol60", "", 60)
    fb.add("f11_loss_asym_60", *F11, safe_div(ret1.clip(upper=0).rolling(60).std(), ret1.clip(lower=0).rolling(60).std()), "DnVol60/UpVol60", "", 60)

    # =========================================================================
    # FAMILY 12: Liquidity and tradability (~55)
    # =========================================================================
    F12 = (12, "Liquidity and tradability")
    amihud_day = safe_div(ret1.abs(), turnover / 1e7 + 1.0)
    rng_to = safe_div(safe_div(rng, c), log_to + 1.0)
    fb.add("f12_amihud_1", *F12, amihud_day, "|Ret|/(TO_Cr+1)", "", 1)
    fb.add("f12_rng_to_1", *F12, rng_to, "RangePct/logTO", "", 1)

    for n in [10, 20, 60, 120]:
        fb.add(f"f12_med_to_{n}", *F12, np.log1p(turnover.rolling(n).median().clip(lower=0.0)), "log1p(MedTO,n)", f"n={n}", n)
        fb.add(f"f12_to_q10_{n}", *F12, np.log1p(turnover.rolling(n).quantile(0.10).clip(lower=0.0)), "log1p(TO_Q10,n)", f"n={n}", n)
        fb.add(f"f12_to_min_{n}", *F12, np.log1p(turnover.rolling(n).min().clip(lower=0.0)), "log1p(MinTO,n)", f"n={n}", n)
        fb.add(f"f12_zero_v_frac_{n}", *F12, (v <= 0).rolling(n).mean(), "Freq(Vol==0,n)", f"n={n}", n)
        fb.add(f"f12_amihud_{n}", *F12, amihud_day.rolling(n).mean(), "Mean(Amihud,n)", f"n={n}", n)
        fb.add(f"f12_amihud_z_{n}", *F12, zscore(amihud_day, n), "ZScore(Amihud,n)", f"n={n}", n)
        fb.add(f"f12_to_stab_{n}", *F12, safe_div(turnover.rolling(n).std(), turnover.rolling(n).mean()), "Std(TO)/Mean(TO)", f"n={n}", n)
        fb.add(f"f12_rng_to_mean_{n}", *F12, rng_to.rolling(n).mean(), "Mean(Rng/logTO,n)", f"n={n}", n)
        fb.add(f"f12_low_v_freq_{n}", *F12, (v < 0.5 * v.rolling(60).mean()).rolling(n).mean(), "Freq(V<0.5*V60,n)", f"n={n}", max(n, 60))
        fb.add(f"f12_hi_imp_freq_{n}", *F12, (amihud_day > amihud_day.rolling(60).quantile(0.8)).rolling(n).mean(), "Freq(HiAmihud,n)", f"n={n}", max(n, 60))
        fb.add(f"f12_stag_freq_{n}", *F12, (ret1.abs() < 0.002).rolling(n).mean(), "Freq(|Ret|<0.2%,n)", f"n={n}", n)
        sl_to, _ = rolling_ols_slope_r2(log_to, n)
        fb.add(f"f12_liq_slope_{n}", *F12, sl_to, "OLS_Slope(logTO,n)", f"n={n}", n)
        fb.add(f"f12_to_floor_cons_{n}", *F12, (turnover > turnover.rolling(60).quantile(0.25)).rolling(n).mean(), "Freq(TO>Q25,n)", f"n={n}", max(n, 60))
    fb.add("f12_to_acc_20", *F12, log_to.rolling(20).mean().diff(5), "d(MeanLogTO20,5)", "", 25)

    # =========================================================================
    # FAMILY 13: Statistical and distributional features (~70)
    # =========================================================================
    F13 = (13, "Statistical and distributional features")
    for n in [20, 40, 60, 120, 252]:
        fb.add(f"f13_skew_{n}", *F13, ret1.rolling(n).skew(), "Skew(Ret,n)", f"n={n}", n)
        fb.add(f"f13_kurt_{n}", *F13, ret1.rolling(n).kurt(), "Kurt(Ret,n)", f"n={n}", n)
        med = ret1.rolling(n).median()
        mad = (ret1 - med).abs().rolling(n).median()
        q90 = ret1.rolling(n).quantile(0.90)
        q75 = ret1.rolling(n).quantile(0.75)
        q25 = ret1.rolling(n).quantile(0.25)
        q10 = ret1.rolling(n).quantile(0.10)
        fb.add(f"f13_mad_{n}", *F13, mad, "MAD(Ret,n)", f"n={n}", n)
        fb.add(f"f13_q90_{n}", *F13, q90, "Q90(Ret,n)", f"n={n}", n)
        fb.add(f"f13_q10_{n}", *F13, q10, "Q10(Ret,n)", f"n={n}", n)
        fb.add(f"f13_qspread_{n}", *F13, q90 - q10, "Q90-Q10", f"n={n}", n)
        fb.add(f"f13_iqr_{n}", *F13, q75 - q25, "Q75-Q25", f"n={n}", n)
        fb.add(f"f13_tail_asym_{n}", *F13, safe_div(q90.abs(), q10.abs() + 0.001), "|Q90|/|Q10|", f"n={n}", n)
        fb.add(f"f13_ext_ret_freq_{n}", *F13, (ret1.abs() > 2.0 * ret1.rolling(n).std()).rolling(n).mean(), "Freq(|Ret|>2SD,n)", f"n={n}", n)
        # Variance ratio proxy: Var(k-day ret) / (k * Var(1-day ret))
        vr5 = safe_div(log_c.diff(5).rolling(n).var(), 5.0 * log_ret1.rolling(n).var())
        fb.add(f"f13_var_rat5_{n}", *F13, vr5, "VarRatio(5,n)", f"n={n}", n + 5)
        # Hurst proxy via R/S on rolling window
        r_cum = (ret1 - ret1.rolling(n).mean()).rolling(n).max() - (ret1 - ret1.rolling(n).mean()).rolling(n).min()
        hurst_p = np.log(safe_div(r_cum, ret1.rolling(n).std()).clip(lower=1.0)) / np.log(n)
        fb.add(f"f13_hurst_p_{n}", *F13, hurst_p, "HurstProxy(n)", f"n={n}", n)
        # Distribution shift: recent 10d mean vs n-day mean scaled by std
        fb.add(f"f13_dist_shift_{n}", *F13, safe_div(ret1.rolling(10).mean() - ret1.rolling(n).mean(), ret1.rolling(n).std()), "DistShift(10,n)", f"n={n}", n)
        # Binned sign-entropy proxy (binary entropy of up/down prob)
        p_up = (ret1 > 0).rolling(n).mean().clip(0.01, 0.99)
        ent = -(p_up * np.log2(p_up) + (1.0 - p_up) * np.log2(1.0 - p_up))
        fb.add(f"f13_sign_ent_{n}", *F13, ent, "SignEntropy(n)", f"n={n}", n)
        # Positive/negative tail mean ratio
        fb.add(f"f13_pos_q90_{n}", *F13, ret1.clip(lower=0).rolling(n).quantile(0.90), "Q90(PosRet,n)", f"n={n}", n)

    # =========================================================================
    # FAMILY 14: Autocorrelation and time-series structure (~48)
    # =========================================================================
    F14 = (14, "Autocorrelation and time-series structure")
    up_f = (ret1 > 0).astype(np.float64)
    dn_f = (ret1 < 0).astype(np.float64)
    cont_f = ((ret1 * ret1.shift(1)) > 0).astype(np.float64)
    rev_f = ((ret1 * ret1.shift(1)) < 0).astype(np.float64)

    for n in [20, 60, 120]:
        for lag in [1, 2, 5]:
            fb.add(f"f14_ac_ret_{lag}_{n}", *F14, ret1.rolling(n).corr(ret1.shift(lag)), "AC(Ret,lag,n)", f"lag={lag},n={n}", n + lag)
            fb.add(f"f14_ac_absret_{lag}_{n}", *F14, ret1.abs().rolling(n).corr(ret1.abs().shift(lag)), "AC(|Ret|,lag,n)", f"lag={lag},n={n}", n + lag)
            fb.add(f"f14_ac_sqret_{lag}_{n}", *F14, (ret1 ** 2).rolling(n).corr((ret1 ** 2).shift(lag)), "AC(Ret^2,lag,n)", f"lag={lag},n={n}", n + lag)
            fb.add(f"f14_ac_vol_{lag}_{n}", *F14, log_v.rolling(n).corr(log_v.shift(lag)), "AC(logV,lag,n)", f"lag={lag},n={n}", n + lag)
        fb.add(f"f14_ac_rng_{n}", *F14, safe_div(rng, c).rolling(n).corr(safe_div(rng, c).shift(1)), "AC(Rng,1,n)", f"n={n}", n + 1)
        fb.add(f"f14_p_pos_pos_{n}", *F14, safe_div((up_f * up_f.shift(1)).rolling(n).sum(), up_f.shift(1).rolling(n).sum()), "P(+|+)", f"n={n}", n)
        fb.add(f"f14_p_neg_neg_{n}", *F14, safe_div((dn_f * dn_f.shift(1)).rolling(n).sum(), dn_f.shift(1).rolling(n).sum()), "P(-|-)", f"n={n}", n)
        fb.add(f"f14_cont_freq_{n}", *F14, cont_f.rolling(n).mean(), "Freq(Cont,n)", f"n={n}", n)
        fb.add(f"f14_rev_freq_{n}", *F14, rev_f.rolling(n).mean(), "Freq(Rev,n)", f"n={n}", n)

    # =========================================================================
    # FAMILY 15: Benchmark-relative strength (~56)
    # =========================================================================
    F15 = (15, "Benchmark-relative strength")
    rel_ratio = safe_div(c, b_close)
    log_rel = np.log(rel_ratio.clip(lower=EPS))
    rel_roc_cache = {}
    for n in [5, 10, 20, 22, 40, 60, 120, 252]:
        rroc = roc_cache[n] - b_close.pct_change(n)
        rel_roc_cache[n] = rroc
        fb.add(f"f15_rel_roc_{n}", *F15, rroc, "ROC_s(n)-ROC_b(n)", f"n={n}", n)
        fb.add(f"f15_rel_hi_dist_{n}", *F15, safe_div(rel_ratio, rel_ratio.rolling(n).max()) - 1.0, "RelRatio/Max(RelRatio,n)-1", f"n={n}", n)
        fb.add(f"f15_rel_prank_{n}", *F15, pct_rank(rroc, 120), "PctRank(RelROC,120)", f"n={n}", n + 120)
    for n in [14, 20, 60, 120]:
        fb.add(f"f15_rel_rsi_{n}", *F15, rsi_series(rel_ratio, n), "RSI(RelRatio,n)", f"n={n}", n)
        sl_r, _ = rolling_ols_slope_r2(log_rel, n)
        fb.add(f"f15_rel_slope_{n}", *F15, sl_r, "OLS_Slope(logRel,n)", f"n={n}", n)
        cov = ret1.rolling(n).cov(b_ret1)
        var = b_ret1.rolling(n).var()
        beta = safe_div(cov, var).clip(-5.0, 5.0)
        fb.add(f"f15_beta_{n}", *F15, beta, "Beta(n)", f"n={n}", n)
        fb.add(f"f15_alpha_{n}", *F15, roc_cache[n] - beta * b_close.pct_change(n), "AlphaProxy(n)", f"n={n}", n)
        fb.add(f"f15_b_corr_{n}", *F15, ret1.rolling(n).corr(b_ret1), "Corr(Stock,Bench,n)", f"n={n}", n)
        fb.add(f"f15_rel_vol_{n}", *F15, safe_div(ret1.rolling(n).std(), b_ret1.rolling(n).std()), "Vol_s/Vol_b", f"n={n}", n)
        b_dd = safe_div(b_close, b_close.rolling(n).max()) - 1.0
        s_dd = safe_div(c, c.rolling(n).max()) - 1.0
        fb.add(f"f15_rel_dd_{n}", *F15, s_dd - b_dd, "StockDD-BenchDD", f"n={n}", n)
        dn_rs = (ret1 - b_ret1).where(b_ret1 < 0).rolling(n, min_periods=5).mean()
        fb.add(f"f15_dn_mkt_rs_{n}", *F15, dn_rs, "Mean(RelRet|Bench<0,n)", f"n={n}", n)
    for n in [10, 20, 60]:
        fb.add(f"f15_rel_acc_{n}", *F15, rel_roc_cache[n] - rel_roc_cache[n].shift(5), "d(RelROC(n),5)", f"n={n}", n + 5)

    # =========================================================================
    # FAMILY 16: Sector and industry relative strength (~45)
    # =========================================================================
    F16 = (16, "Sector-relative strength")
    sec_ratio = safe_div(c, sec_close)
    log_sec_r = np.log(sec_ratio.clip(lower=EPS))
    sec_roc_cache = {}
    for n in [5, 10, 20, 40, 60, 120]:
        sroc = roc_cache[n] - sec_close.pct_change(n)
        sec_roc_cache[n] = sroc
        fb.add(f"f16_sec_rel_roc_{n}", *F16, sroc, "ROC_s-ROC_sec", f"n={n}", n)
        fb.add(f"f16_sec_rel_acc_{n}", *F16, sroc - sroc.shift(5), "d(SecRelROC,5)", f"n={n}", n + 5)
    for n in [20, 60, 120]:
        sl_sr, _ = rolling_ols_slope_r2(log_sec_r, n)
        fb.add(f"f16_sec_slope_{n}", *F16, sl_sr, "OLS_Slope(logSecRel,n)", f"n={n}", n)
        cov_s = ret1.rolling(n).cov(sec_ret1)
        var_s = sec_ret1.rolling(n).var()
        s_beta = safe_div(cov_s, var_s).clip(-5.0, 5.0)
        fb.add(f"f16_sec_beta_{n}", *F16, s_beta, "SecBeta(n)", f"n={n}", n)
        fb.add(f"f16_sec_corr_{n}", *F16, ret1.rolling(n).corr(sec_ret1), "Corr(Stock,Sec,n)", f"n={n}", n)
        fb.add(f"f16_sec_resid_{n}", *F16, roc_cache[n] - s_beta * sec_close.pct_change(n), "SecResidRet(n)", f"n={n}", n)
        fb.add(f"f16_sec_leadlag_{n}", *F16, ret1.rolling(n).corr(sec_ret1.shift(1)), "Corr(Stock,Sec[-1],n)", f"n={n}", n + 1)
        fb.add(f"f16_sec_rel_vol_{n}", *F16, safe_div(ret1.rolling(n).std(), sec_ret1.rolling(n).std()), "Vol_s/Vol_sec", f"n={n}", n)
        dn_sec = (ret1 - sec_ret1).where(sec_ret1 < 0).rolling(n, min_periods=5).mean()
        fb.add(f"f16_sec_dn_resil_{n}", *F16, dn_sec, "Mean(SecRelRet|Sec<0,n)", f"n={n}", n)
        fb.add(f"f16_sec_prank_{n}", *F16, pct_rank(sec_roc_cache[n], 120), "PctRank(SecRelROC,120)", f"n={n}", n + 120)
        fb.add(f"f16_sec_breadth_ma_{n}", *F16, sec_breadth.rolling(n).mean(), "Mean(SecBreadth,n)", f"n={n}", n)

    # =========================================================================
    # FAMILY 17: Market breadth and regime (~45)
    # =========================================================================
    F17 = (17, "Market breadth and regime")
    b_sma50 = b_close.rolling(50).mean()
    b_sma200 = b_close.rolling(200).mean()
    mkt_bull_state = (b_close > b_sma200).astype(np.float64)
    b_vol20 = b_ret1.rolling(20).std() * np.sqrt(252.0)
    b_vol60 = b_ret1.rolling(60).std() * np.sqrt(252.0)
    b_vol_hi = (b_vol20 > b_vol20.rolling(252, min_periods=60).median()).astype(np.float64)

    fb.add("f17_mkt_trend_50", *F17, (b_close > b_sma50).astype(np.float64), "Bench>SMA50", "", 50)
    fb.add("f17_mkt_trend_200", *F17, mkt_bull_state, "Bench>SMA200", "", 200)
    fb.add("f17_mkt_dist_50", *F17, safe_div(b_close, b_sma50) - 1.0, "Bench/SMA50-1", "", 50)
    fb.add("f17_mkt_dist_200", *F17, safe_div(b_close, b_sma200) - 1.0, "Bench/SMA200-1", "", 200)
    fb.add("f17_adv_dec_rat", *F17, mkt["adv_dec_ratio"], "Adv/Dec", "", 1)
    fb.add("f17_adv_pct", *F17, mkt["adv_pct"], "Adv/Universe", "", 1)
    fb.add("f17_mkt_disp", *F17, mkt["mkt_dispersion"], "CS_Std(Ret)", "", 1)
    fb.add("f17_sec_breadth", *F17, sec_breadth, "SectorAdvPct", "", 1)
    for w in (20, 50, 200):
        fb.add(f"f17_pct_above_sma_{w}", *F17, mkt[f"pct_above_sma_{w}"], f"PctAboveSMA{w}", f"w={w}", w)
        fb.add(f"f17_pct_above_sma_chg_{w}", *F17, mkt[f"pct_above_sma_{w}"].diff(5), f"d(PctAboveSMA{w},5)", f"w={w}", w + 5)
    for w in (20, 60, 252):
        fb.add(f"f17_new_hl_rat_{w}", *F17, np.log(mkt[f"new_hl_ratio_{w}"].clip(lower=EPS)), f"log(NH/NL,{w})", f"w={w}", w)
        fb.add(f"f17_new_hi_pct_{w}", *F17, mkt[f"new_high_pct_{w}"], f"NewHiPct({w})", f"w={w}", w)
    for n in [5, 10, 20, 60, 120]:
        b_roc = b_close.pct_change(n)
        fb.add(f"f17_mkt_mom_{n}", *F17, b_roc, "BenchROC(n)", f"n={n}", n)
        fb.add(f"f17_mkt_mom_acc_{n}", *F17, b_roc - b_roc.shift(5), "d(BenchROC,5)", f"n={n}", n + 5)
        fb.add(f"f17_mkt_dd_{n}", *F17, safe_div(b_close, b_close.rolling(n).max()) - 1.0, "BenchDD(n)", f"n={n}", n)
        fb.add(f"f17_mkt_dn_freq_{n}", *F17, (b_ret1 < 0).rolling(n).mean(), "BenchNegFreq(n)", f"n={n}", n)
        fb.add(f"f17_adv_pct_ma_{n}", *F17, mkt["adv_pct"].rolling(n).mean(), "SMA(AdvPct,n)", f"n={n}", n)
    fb.add("f17_mkt_vol_20", *F17, b_vol20, "BenchVol20", "", 20)
    fb.add("f17_mkt_vol_60", *F17, b_vol60, "BenchVol60", "", 60)
    fb.add("f17_mkt_vol_prank", *F17, pct_rank(b_vol20, 252), "PctRank(BenchVol20,252)", "", 252)
    fb.add("f17_mkt_vol_rat", *F17, safe_div(b_vol20, b_vol60), "BenchVol20/60", "", 60)
    fb.add("f17_mkt_disp_z20", *F17, zscore(mkt["mkt_dispersion"], 20), "ZScore(MktDisp,20)", "", 20)

    # =========================================================================
    # FAMILY 18: Accumulation and distribution proxies (~56)
    # =========================================================================
    F18 = (18, "Accumulation and distribution proxies")
    signed_to = np.sign(ret1.fillna(0.0)) * turnover
    pos_to = np.where(ret1 > 0, turnover, 0.0)
    neg_to = np.where(ret1 < 0, turnover, 0.0)
    pos_to_s = pd.Series(pos_to, index=idx)
    neg_to_s = pd.Series(neg_to, index=idx)
    acc_day = ((ret1 > 0.005) & (v > 1.2 * v.rolling(20).mean())).astype(np.float64)
    dist_day = ((ret1 < -0.005) & (v > 1.2 * v.rolling(20).mean())).astype(np.float64)

    fb.add("f18_clv_logv", *F18, clv * log_v, "CLV*log(1+V)", "", 1)
    fb.add("f18_acc_day", *F18, acc_day, "HiVolUpDay", "", 20)
    fb.add("f18_dist_day", *F18, dist_day, "HiVolDnDay", "", 20)
    for n in [5, 10, 20, 40, 60]:
        to_sum = turnover.rolling(n).sum()
        v_sum = v.rolling(n).sum()
        fb.add(f"f18_sv_ema_z_{n}", *F18, zscore(signed_v.ewm(span=n, adjust=False).mean(), max(20, n)), "ZScore(EMA(SignedV,n))", f"n={n}", max(20, n))
        fb.add(f"f18_pos_to_sh_{n}", *F18, safe_div(pos_to_s.rolling(n).sum(), to_sum), "PosTO/TotTO", f"n={n}", n)
        fb.add(f"f18_neg_to_sh_{n}", *F18, safe_div(neg_to_s.rolling(n).sum(), to_sum), "NegTO/TotTO", f"n={n}", n)
        fb.add(f"f18_acc_freq_{n}", *F18, acc_day.rolling(n).mean(), "Mean(AccDay,n)", f"n={n}", max(n, 20))
        fb.add(f"f18_dist_freq_{n}", *F18, dist_day.rolling(n).mean(), "Mean(DistDay,n)", f"n={n}", max(n, 20))
        fb.add(f"f18_acc_net_{n}", *F18, (acc_day - dist_day).rolling(n).mean(), "AccFreq-DistFreq", f"n={n}", max(n, 20))
        fb.add(f"f18_net_sv_{n}", *F18, safe_div(signed_v.rolling(n).sum(), v_sum), "Sum(SignedV)/Sum(V)", f"n={n}", n)
        fb.add(f"f18_net_sto_{n}", *F18, safe_div(signed_to.rolling(n).sum(), to_sum), "Sum(SignedTO)/Sum(TO)", f"n={n}", n)
        fb.add(f"f18_dist_acc_{n}", *F18, safe_div(neg_to_s.rolling(n).sum(), to_sum).diff(5), "d(NegTOShare,5)", f"n={n}", n + 5)
    for n in [10, 20, 60]:
        sl_sto, _ = rolling_ols_slope_r2(zscore(signed_to.cumsum(), 60).fillna(0.0), n)
        fb.add(f"f18_acc_slope_{n}", *F18, sl_sto, "Slope(CumSignedTO_Z,n)", f"n={n}", n + 60)
        fb.add(f"f18_vp_div_to_{n}", *F18, zscore(log_to, n) - zscore(ret1.abs(), n), "Z(logTO)-Z(|Ret|)", f"n={n}", n)

    # =========================================================================
    # FAMILY 19: Feature interactions and composites (~100)
    # =========================================================================
    F19 = (19, "Feature interactions and composites")
    for n in [10, 20, 60]:
        for m in [10, 20]:
            fb.add(f"f19_trend_x_vz_{n}_{m}", *F19, (safe_div(c, sma_cache[n]) - 1.0) * vz_cache[m], "SMADist(n)*VolZ(m)", f"n={n},m={m}", max(n, m))
            fb.add(f"f19_mom_div_vol_{n}_{m}", *F19, safe_div(roc_cache[n], vol_cache[m]), "ROC(n)/RVol(m)", f"n={n},m={m}", max(n, m))
            fb.add(f"f19_relmom_x_vz_{n}_{m}", *F19, rel_roc_cache[n] * vz_cache[m], "RelROC(n)*VolZ(m)", f"n={n},m={m}", max(n, m))
            fb.add(f"f19_dd_x_mom_{n}_{m}", *F19, dd_cache[max(n, 20)] * roc_cache[m], "CurDD*ROC(m)", f"n={n},m={m}", max(n, 20))
            fb.add(f"f19_te_div_vol_{n}_{m}", *F19, safe_div(trend_eff_cache[n], vol_cache[m]), "TrendEff(n)/RVol(m)", f"n={n},m={m}", max(n, m))
            fb.add(f"f19_bo_div_atr_{n}_{m}", *F19, safe_div(bo_dist_cache[n], atr_pct_cache[m]), "BoDist(n)/ATRpct(m)", f"n={n},m={m}", max(n, m))
    for n in [10, 20, 55, 120, 252]:
        fb.add(f"f19_bo_x_liq_{n}", *F19, bo_dist_cache[n] * log_to, "BoDist(n)*logTO", f"n={n}", n)
    for n in [5, 10, 20, 60, 120]:
        fb.add(f"f19_mom_x_liq_{n}", *F19, roc_cache[n] * log_to, "ROC(n)*logTO", f"n={n}", n)
        fb.add(f"f19_clv_x_vz_{n}", *F19, clv * vz_cache[20 if n not in vz_cache else n], "CLV*VolZ", f"n={n}", max(n, 20))
    for n in [10, 20, 60]:
        fb.add(f"f19_comp_x_mom_{n}", *F19, base_tight_cache[(10, 60)] * roc_cache[n], "RngComp(10,60)*ROC(n)", f"n={n}", max(n, 60))
        fb.add(f"f19_sec_x_mkt_{n}", *F19, sec_roc_cache[n] * mkt_bull_state, "SecRelROC(n)*MktBull", f"n={n}", max(n, 200))
        fb.add(f"f19_sec_x_ad_{n}", *F19, sec_roc_cache[n] * mkt["adv_pct"], "SecRelROC(n)*AdvPct", f"n={n}", n)
        fb.add(f"f19_rsi_x_vz_{n}", *F19, (rsi_cache[14] - 50.0) * vz_cache[n], "(RSI14-50)*VolZ(n)", f"n={n}", max(n, 14))
        fb.add(f"f19_rs_div_dnbeta_{n}", *F19, safe_div(rel_roc_cache[n], dn_beta_cache[60].abs() + 0.5), "RelROC(n)/(|DnBeta|+0.5)", f"n={n}", max(n, 60))
        fb.add(f"f19_masp_div_vol_{n}", *F19, safe_div(safe_div(sma_cache[20], sma_cache[50]) - 1.0, vol_cache[n]), "MASpread(20,50)/Vol(n)", f"n={n}", max(n, 50))
        fb.add(f"f19_base_x_dry_{n}", *F19, base_tight_cache[(10, 30)] * vol_dry_cache[(10, 30)] * (1.0 + bo_dist_cache[n]), "Tight*Dry*(1+BoDist)", f"n={n}", max(n, 30))
        fb.add(f"f19_ulcer_x_mom_{n}", *F19, safe_div(roc_cache[n], np.sqrt((dd_cache[60] ** 2).rolling(60).mean()) + 0.01), "ROC(n)/(Ulcer60+0.01)", f"n={n}", max(n, 60))
        fb.add(f"f19_acc_x_bo_{n}", *F19, acc_day.rolling(20).mean() * (bo_dist_cache[n] + 0.1), "AccFreq20*(BoDist+0.1)", f"n={n}", max(n, 20))
        fb.add(f"f19_mfi_x_rel_{n}", *F19, (rsi_cache[14] / 100.0) * rel_roc_cache[n], "RSI14*RelROC(n)", f"n={n}", max(n, 14))
        fb.add(f"f19_skew_x_mom_{n}", *F19, ret1.rolling(60).skew() * roc_cache[n], "Skew60*ROC(n)", f"n={n}", max(n, 60))
        fb.add(f"f19_dd_x_rel_{n}", *F19, dd_cache[60] * rel_roc_cache[n], "DD60*RelROC(n)", f"n={n}", max(n, 60))
        fb.add(f"f19_vol_asym_x_mom_{n}", *F19, safe_div(ret1.clip(lower=0).rolling(20).std(), ret1.clip(upper=0).rolling(20).std()) * roc_cache[n], "VolAsym20*ROC(n)", f"n={n}", max(n, 20))
        fb.add(f"f19_obv_x_trend_{n}", *F19, zscore(obv, 20) * trend_eff_cache[n], "OBV_Z20*TrendEff(n)", f"n={n}", max(n, 20))
        fb.add(f"f19_gap_x_vz_{n}", *F19, gap.rolling(n).mean() * vz_cache[20], "MeanGap(n)*VolZ20", f"n={n}", max(n, 20))
        fb.add(f"f19_amihud_x_mom_{n}", *F19, safe_div(roc_cache[n], amihud_day.rolling(20).mean() + 0.01), "ROC(n)/(Amihud20+0.01)", f"n={n}", max(n, 20))

    # =========================================================================
    # FAMILY 20: Regime-conditioned and adaptive features (~100)
    # =========================================================================
    F20 = (20, "Regime-conditioned and adaptive features")
    vol_regime_scale = (vol_cache[20] / (vol_cache[120] + EPS)).clip(0.3, 3.0)
    # Adaptive EMA (KAMA-style efficiency-weighted blend between EMA10 and EMA50)
    er10 = trend_eff_cache[10].fillna(0.5).clip(0.0, 1.0)
    adapt_ma = er10 * ema_cache[10] + (1.0 - er10) * ema_cache[50]
    adapt_rsi = np.where(vol_regime_scale > 1.2, rsi_cache[7], np.where(vol_regime_scale < 0.8, rsi_cache[21], rsi_cache[14]))
    fb.add("f20_adapt_ma_dist", *F20, safe_div(c, adapt_ma) - 1.0, "C/AdaptEMA-1", "", 50)
    fb.add("f20_adapt_rsi", *F20, adapt_rsi, "VolAdaptiveRSI", "", 120)
    fb.add("f20_vol_reg_scale", *F20, vol_regime_scale, "Clip(Vol20/Vol120)", "", 120)

    for n in [5, 10, 20, 22, 40, 60, 120]:
        fb.add(f"f20_bull_roc_{n}", *F20, roc_cache[n] * mkt_bull_state, "ROC(n)*BullRegime", f"n={n}", max(n, 200))
        fb.add(f"f20_bear_roc_{n}", *F20, roc_cache[n] * (1.0 - mkt_bull_state), "ROC(n)*BearRegime", f"n={n}", max(n, 200))
        fb.add(f"f20_hivol_roc_{n}", *F20, roc_cache[n] * b_vol_hi, "ROC(n)*HiMktVol", f"n={n}", max(n, 252))
        fb.add(f"f20_lovol_roc_{n}", *F20, roc_cache[n] * (1.0 - b_vol_hi), "ROC(n)*LoMktVol", f"n={n}", max(n, 252))
        fb.add(f"f20_vscaled_ret_{n}", *F20, safe_div(roc_cache[n], vol_cache[20] * np.sqrt(n / 252.0)), "Ret(n)/(Vol20*sqrt(n/252))", f"n={n}", max(n, 20))
        fb.add(f"f20_reg_rel_str_{n}", *F20, rel_roc_cache[n] * (2.0 * mkt_bull_state - 1.0), "RelROC(n)*MktSign", f"n={n}", max(n, 200))
        fb.add(f"f20_mom_prank_252_{n}", *F20, pct_rank(roc_cache[n], 252), "PctRank(ROC(n),252)", f"n={n}", n + 252)
        fb.add(f"f20_adapt_rng_{n}", *F20, safe_div(tr, tr.rolling(n).median()), "TR/RollMed(TR,n)", f"n={n}", n)
        fb.add(f"f20_bull_bo_{n}", *F20, bo_dist_cache[20 if n not in bo_dist_cache else n] * mkt_bull_state, "BoDist*BullRegime", f"n={n}", max(n, 200))
        fb.add(f"f20_hivol_vz_{n}", *F20, vz_cache[20 if n not in vz_cache else n] * b_vol_hi, "VolZ*HiMktVol", f"n={n}", max(n, 252))
        fb.add(f"f20_lovol_vz_{n}", *F20, vz_cache[20 if n not in vz_cache else n] * (1.0 - b_vol_hi), "VolZ*LoMktVol", f"n={n}", max(n, 252))
        fb.add(f"f20_bull_vz_{n}", *F20, vz_cache[20 if n not in vz_cache else n] * mkt_bull_state, "VolZ*BullRegime", f"n={n}", max(n, 200))
        fb.add(f"f20_mom_stab_reg_{n}", *F20, safe_div(roc_cache[n], roc_cache[n].rolling(60).std() + 0.01) * mkt_bull_state, "MomSharpe*Bull", f"n={n}", max(n, 200))

    for n in [10, 20, 60, 120]:
        fb.add(f"f20_vol_prank_252_{n}", *F20, pct_rank(vol_cache[n], 252), "PctRank(RVol(n),252)", f"n={n}", n + 252)
        fb.add(f"f20_breadth_x_mom_{n}", *F20, roc_cache[n] * mkt["pct_above_sma_50"], "ROC(n)*PctAbove50", f"n={n}", max(n, 50))
        fb.add(f"f20_disp_x_rel_{n}", *F20, rel_roc_cache[n] * mkt["mkt_dispersion"], "RelROC(n)*MktDisp", f"n={n}", n)

    return fb.to_dataframe(), fb.registryfrom __future__ import annotations

import numpy as np
import pandas as pd

EPS = 1e-8

# Standard lookback grids from catalogue
SHORT_W = [3, 5, 8, 10, 13, 15]
MED_W = [20, 22, 30, 40, 55, 60]
LONG_W = [90, 120, 252]
ALL_W = SHORT_W + MED_W + LONG_W


def safe_div(a, b):
    return a / (b + np.where(b >= 0, EPS, -EPS))


def zscore(s: pd.Series, n: int) -> pd.Series:
    m = s.rolling(n, min_periods=max(3, n // 2)).mean()
    sd = s.rolling(n, min_periods=max(3, n // 2)).std()
    return (s - m) / (sd + EPS)


def pct_rank(s: pd.Series, n: int) -> pd.Series:
    return s.rolling(n, min_periods=max(5, n // 2)).rank(pct=True)


def streak(cond: pd.Series) -> pd.Series:
    c = cond.fillna(False).astype(int)
    return c.groupby((c == 0).cumsum()).cumsum()


def rsi_series(close: pd.Series, n: int) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = (-delta).clip(lower=0.0)
    avg_gain = gain.ewm(alpha=1.0 / n, min_periods=n, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1.0 / n, min_periods=n, adjust=False).mean()
    rs = avg_gain / (avg_loss + EPS)
    return 100.0 - (100.0 / (1.0 + rs))


def rolling_ols_slope_r2(s: pd.Series, n: int) -> tuple[pd.Series, pd.Series]:
    """Fast vectorized OLS slope and R^2 over window n."""
    x = np.arange(n, dtype=np.float64)
    x_mean = x.mean()
    xc = x - x_mean
    sxx = np.sum(xc ** 2)

    y = s.to_numpy(dtype=np.float64)
    # Convolve with reversed xc to compute rolling sum(xc * y)
    valid = np.isfinite(y)
    y_clean = np.where(valid, y, 0.0)

    weights = xc[::-1]
    sxy = np.convolve(y_clean, weights, mode="full")[: len(y)]
    sxy[: n - 1] = np.nan

    # Mask windows containing any NaN
    nan_cnt = np.convolve((~valid).astype(np.int32), np.ones(n, dtype=np.int32), mode="full")[: len(y)]
    sxy[nan_cnt > 0] = np.nan

    slope = sxy / (sxx + EPS)
    y_var = pd.Series(y, index=s.index).rolling(n).var(ddof=0).to_numpy()
    r2 = np.clip((slope ** 2) * (sxx / n) / (y_var + EPS), 0.0, 1.0)
    return pd.Series(slope, index=s.index), pd.Series(r2, index=s.index)


def winsorize_rolling(s: pd.Series, n: int = 60, z_lim: float = 3.5) -> pd.Series:
    m = s.rolling(n, min_periods=10).mean()
    sd = s.rolling(n, min_periods=10).std()
    return s.clip(lower=m - z_lim * sd, upper=m + z_lim * sd)


class FeatureBuilder:
    """Collects float32 features without DataFrame fragmentation and maintains a full registry."""

    def __init__(self, index: pd.Index, record_registry: bool = True):
        self.index = index
        self.record_registry = record_registry
        self.data: dict[str, np.ndarray] = {}
        self.registry: list[dict] = []

    def add(
        self,
        fid: str,
        family_id: int,
        family_name: str,
        series: pd.Series | np.ndarray,
        formula: str,
        params: str = "",
        lookback: int = 1,
        missing_policy: str = "leave_nan_for_trees",
    ) -> pd.Series:
        if isinstance(series, pd.Series):
            arr = series.to_numpy(dtype=np.float32, copy=False)
            out_s = series
        else:
            arr = np.asarray(series, dtype=np.float32)
            out_s = pd.Series(arr, index=self.index)

        arr = np.where(np.isfinite(arr), arr, np.nan).astype(np.float32)
        self.data[fid] = arr

        if self.record_registry:
            self.registry.append(
                {
                    "feature_id": fid,
                    "family_id": family_id,
                    "family_name": family_name,
                    "formula": formula,
                    "params": params,
                    "lookback": int(lookback),
                    "availability": "t_close",
                    "missing_policy": missing_policy,
                }
            )
        return out_s

    def to_dataframe(self) -> pd.DataFrame:
        return pd.DataFrame(self.data, index=self.index)


def generate_all_features(
    stock_df: pd.DataFrame,
    market_df: pd.DataFrame,
    sector_df: pd.DataFrame | None,
    record_registry: bool = True,
) -> tuple[pd.DataFrame, list[dict]]:
    """
    Generate 1,425+ point-in-time candidate features across all 20 families for a single stock.
    stock_df must have columns: date, open, high, low, close, volume (sorted by date).
    """
    df = stock_df.sort_values("date").drop_duplicates("date", keep="last").set_index("date")
    idx = df.index
    fb = FeatureBuilder(idx, record_registry=record_registry)

    o = df["open"].astype(np.float64)
    h = df["high"].astype(np.float64)
    l = df["low"].astype(np.float64)
    c = df["close"].astype(np.float64)
    v = df["volume"].astype(np.float64)

    prev_c = c.shift(1)
    ret1 = c.pct_change()
    log_c = np.log(c.clip(lower=EPS))
    log_ret1 = log_c.diff()
    rng = (h - l).clip(lower=0.0)
    body = c - o
    abs_body = body.abs()
    upper_wick = (h - np.maximum(o, c)).clip(lower=0.0)
    lower_wick = (np.minimum(o, c) - l).clip(lower=0.0)
    clv = safe_div(c - l, rng)
    tr = pd.concat([h - l, (h - prev_c).abs(), (l - prev_c).abs()], axis=1).max(axis=1)
    turnover = v * c
    log_v = np.log1p(v.clip(lower=0.0))
    log_to = np.log1p(turnover.clip(lower=0.0))

    # Align market & sector context to stock dates
    mkt = market_df.reindex(idx)
    b_close = mkt["bench_close"]
    b_ret1 = mkt["bench_ret_1"]

    if sector_df is not None:
        sec = sector_df.reindex(idx)
        sec_close = sec["sec_close"]
        sec_ret1 = sec["sec_ret_1"]
        sec_breadth = sec["sec_breadth"]
    else:
        sec_close = b_close
        sec_ret1 = b_ret1
        sec_breadth = mkt["adv_pct"]

    # Cache commonly reused intermediates
    atr_cache = {n: tr.rolling(n, min_periods=max(2, n // 2)).mean() for n in [5, 10, 14, 20, 30, 60]}
    sma_cache = {n: c.rolling(n, min_periods=max(3, n // 2)).mean() for n in [5, 8, 10, 13, 20, 30, 50, 55, 60, 90, 120, 200, 252]}
    ema_cache = {n: c.ewm(span=n, adjust=False).mean() for n in [5, 8, 10, 12, 13, 20, 26, 30, 50, 60, 90, 120, 200]}
    vol_cache = {n: log_ret1.rolling(n, min_periods=max(3, n // 2)).std() * np.sqrt(252.0) for n in [5, 10, 15, 20, 30, 60, 90, 120, 252]}
    roc_cache = {n: c.pct_change(n) for n in ALL_W}
    rsi_cache = {n: rsi_series(c, n) for n in [5, 7, 10, 14, 21, 30, 60]}
    vz_cache = {n: zscore(log_v, n) for n in [10, 20, 30, 60, 120]}

    # =========================================================================
    # FAMILY 1: Returns and price transformations (~85)
    # =========================================================================
    F1 = (1, "Returns and price transformations")
    for n in ALL_W:
        fb.add(f"f01_ret_{n}", *F1, roc_cache[n], "Close/Close[-n]-1", f"n={n}", n)
    for n in [1, 3, 5, 10, 20, 60, 120, 252]:
        fb.add(f"f01_logret_{n}", *F1, log_c.diff(n), "ln(Close/Close[-n])", f"n={n}", n)
    fb.add("f01_intraday_ret", *F1, safe_div(c, o) - 1.0, "Close/Open-1", "", 1)
    fb.add("f01_overnight_ret", *F1, safe_div(o, prev_c) - 1.0, "Open/PrevClose-1", "", 1)
    fb.add("f01_range_pct", *F1, safe_div(rng, prev_c), "(High-Low)/PrevClose", "", 1)
    fb.add("f01_clv", *F1, clv, "(Close-Low)/(High-Low)", "", 1)
    for n in [5, 10, 20, 60]:
        fb.add(f"f01_hi_excur_{n}", *F1, safe_div(h, c.shift(n)) - 1.0, "High/Close[-n]-1", f"n={n}", n)
        fb.add(f"f01_lo_excur_{n}", *F1, safe_div(l, c.shift(n)) - 1.0, "Low/Close[-n]-1", f"n={n}", n)
        fb.add(f"f01_ret_accel_{n}", *F1, roc_cache[n] - roc_cache[n].shift(n), "Ret(n)-Ret(n)[-n]", f"n={n}", 2 * n)
        fb.add(f"f01_ret_z_{n}", *F1, zscore(ret1, n), "ZScore(Ret1,n)", f"n={n}", n)
        fb.add(f"f01_pos_freq_{n}", *F1, (ret1 > 0).rolling(n).mean(), "Count(Ret>0,n)/n", f"n={n}", n)
        fb.add(f"f01_neg_freq_{n}", *F1, (ret1 < 0).rolling(n).mean(), "Count(Ret<0,n)/n", f"n={n}", n)
        fb.add(f"f01_best_ret_{n}", *F1, ret1.rolling(n).max(), "Max(Ret1,n)", f"n={n}", n)
        fb.add(f"f01_worst_ret_{n}", *F1, ret1.rolling(n).min(), "Min(Ret1,n)", f"n={n}", n)
        fb.add(f"f01_med_ret_{n}", *F1, ret1.rolling(n).median(), "Median(Ret1,n)", f"n={n}", n)
        fb.add(f"f01_ret_std_{n}", *F1, ret1.rolling(n).std(), "Std(Ret1,n)", f"n={n}", n)
        fb.add(f"f01_ret_wins_{n}", *F1, winsorize_rolling(roc_cache[n], 60), "Winsor(Ret(n))", f"n={n}", max(n, 60))
    for n, m in [(5, 60), (10, 60), (20, 120), (22, 252), (60, 252)]:
        fb.add(f"f01_ret_prank_{n}_{m}", *F1, pct_rank(roc_cache[n], m), "PctRank(Ret(n),m)", f"n={n},m={m}", n + m)
    for n in [5, 10, 20, 60, 120]:
        fb.add(f"f01_rel_ret_b_{n}", *F1, roc_cache[n] - b_close.pct_change(n), "StockRet-BenchRet", f"n={n}", n)

    # =========================================================================
    # FAMILY 2: Candle anatomy and price action (~72)
    # =========================================================================
    F2 = (2, "Candle anatomy and price action")
    body_pct = safe_div(abs_body, rng)
    up_wick_pct = safe_div(upper_wick, rng)
    lo_wick_pct = safe_div(lower_wick, rng)
    wick_imb = safe_div(lower_wick - upper_wick, rng)
    open_loc = safe_div(o - l, rng)
    wick_body_ratio = safe_div(upper_wick + lower_wick, abs_body)
    is_bull = (c > o).astype(np.float64)
    is_bear = (c < o).astype(np.float64)
    inside_day = ((h < h.shift(1)) & (l > l.shift(1))).astype(np.float64)
    outside_day = ((h > h.shift(1)) & (l < l.shift(1))).astype(np.float64)

    fb.add("f02_body_pct", *F2, body_pct, "abs(C-O)/(H-L)", "", 1)
    fb.add("f02_up_wick_pct", *F2, up_wick_pct, "UpperWick/Range", "", 1)
    fb.add("f02_lo_wick_pct", *F2, lo_wick_pct, "LowerWick/Range", "", 1)
    fb.add("f02_bull_flag", *F2, is_bull, "Close>Open", "", 1)
    fb.add("f02_bear_flag", *F2, is_bear, "Close<Open", "", 1)
    fb.add("f02_inside_day", *F2, inside_day, "H<H[-1] & L>L[-1]", "", 2)
    fb.add("f02_outside_day", *F2, outside_day, "H>H[-1] & L<L[-1]", "", 2)
    fb.add("f02_wick_imb", *F2, wick_imb, "(LoWick-UpWick)/Range", "", 1)
    fb.add("f02_open_loc", *F2, open_loc, "(Open-Low)/Range", "", 1)
    fb.add("f02_wick_body_ratio", *F2, wick_body_ratio.clip(upper=20.0), "TotalWick/(Body+eps)", "", 1)
    fb.add("f02_bull_streak", *F2, streak(c > o), "Consec(C>O)", "", 1)
    fb.add("f02_bear_streak", *F2, streak(c < o), "Consec(C<O)", "", 1)

    for n in [5, 10, 14, 20, 30, 60]:
        fb.add(f"f02_body_atr_{n}", *F2, safe_div(body, atr_cache[n]), "(C-O)/ATR(n)", f"n={n}", n)
        fb.add(f"f02_rng_z_{n}", *F2, zscore(safe_div(rng, c), n), "ZScore(Range/C,n)", f"n={n}", n)
        fb.add(f"f02_bull_freq_{n}", *F2, is_bull.rolling(n).mean(), "Mean(C>O,n)", f"n={n}", n)
        fb.add(f"f02_bear_freq_{n}", *F2, is_bear.rolling(n).mean(), "Mean(C<O,n)", f"n={n}", n)
        fb.add(f"f02_avg_body_{n}", *F2, safe_div(abs_body, c).rolling(n).mean(), "Mean(|C-O|/C,n)", f"n={n}", n)
        fb.add(f"f02_std_body_{n}", *F2, safe_div(abs_body, c).rolling(n).std(), "Std(|C-O|/C,n)", f"n={n}", n)
        fb.add(f"f02_clv_mean_{n}", *F2, clv.rolling(n).mean(), "Mean(CLV,n)", f"n={n}", n)
        fb.add(f"f02_wick_imb_mean_{n}", *F2, wick_imb.rolling(n).mean(), "Mean(WickImb,n)", f"n={n}", n)
        fb.add(f"f02_dir_consist_{n}", *F2, (np.sign(body)).rolling(n).mean().abs(), "|Mean(Sign(Body),n)|", f"n={n}", n)
        fb.add(f"f02_inside_cnt_{n}", *F2, inside_day.rolling(n).sum(), "Sum(InsideDay,n)", f"n={n}", n)

    # =========================================================================
    # FAMILY 3: Trend and moving-average structure (~94)
    # =========================================================================
    F3 = (3, "Trend and moving-average structure")
    for n in [5, 10, 20, 50, 60, 90, 120, 200, 252]:
        s = sma_cache[n]
        fb.add(f"f03_sma_dist_{n}", *F3, safe_div(c, s) - 1.0, "C/SMA(n)-1", f"n={n}", n)
        fb.add(f"f03_above_sma_{n}", *F3, (c > s).astype(np.float64), "C>SMA(n)", f"n={n}", n)
        fb.add(f"f03_sma_streak_{n}", *F3, streak(c > s), "Consec(C>SMA(n))", f"n={n}", n)
    for n in [5, 10, 20, 50, 60, 120, 200]:
        e = ema_cache[n]
        fb.add(f"f03_ema_dist_{n}", *F3, safe_div(c, e) - 1.0, "C/EMA(n)-1", f"n={n}", n)
        fb.add(f"f03_above_ema_{n}", *F3, (c > e).astype(np.float64), "C>EMA(n)", f"n={n}", n)
    for n, k in [(10, 3), (20, 5), (50, 10), (120, 20), (200, 20)]:
        fb.add(f"f03_sma_slope_{n}_{k}", *F3, safe_div(sma_cache[n], sma_cache[n].shift(k)) - 1.0, "SMA/SMA[-k]-1", f"n={n},k={k}", n + k)
        fb.add(f"f03_ema_slope_{n}_{k}", *F3, safe_div(ema_cache[n], ema_cache[n].shift(k)) - 1.0, "EMA/EMA[-k]-1", f"n={n},k={k}", n + k)
    for n, m in [(5, 20), (10, 30), (10, 50), (20, 50), (20, 120), (50, 200)]:
        sp_s = safe_div(sma_cache[n], sma_cache[m]) - 1.0
        sp_e = safe_div(ema_cache[n], ema_cache[m]) - 1.0
        fb.add(f"f03_sma_spread_{n}_{m}", *F3, sp_s, "SMA(n)/SMA(m)-1", f"n={n},m={m}", m)
        fb.add(f"f03_ema_spread_{n}_{m}", *F3, sp_e, "EMA(n)/EMA(m)-1", f"n={n},m={m}", m)
        fb.add(f"f03_ma_align_{n}_{m}", *F3, (sma_cache[n] > sma_cache[m]).astype(np.float64), "SMA(n)>SMA(m)", f"n={n},m={m}", m)
        fb.add(f"f03_ma_sep_acc_{n}_{m}", *F3, sp_s - sp_s.shift(5), "Spread-Spread[-5]", f"n={n},m={m}", m + 5)
        cross = ((sma_cache[n] > sma_cache[m]).astype(int).diff().abs()).rolling(60).sum()
        fb.add(f"f03_ma_cross_freq_{n}_{m}", *F3, cross, "CrossCount(60)", f"n={n},m={m}", m + 60)

    trend_eff_cache = {}
    for n in [10, 20, 30, 60, 120]:
        te = safe_div((c - c.shift(n)).abs(), c.diff().abs().rolling(n).sum())
        trend_eff_cache[n] = te
        fb.add(f"f03_trend_eff_{n}", *F3, te, "|C-C[-n]|/Sum(|dC|,n)", f"n={n}", n)
        sl, r2 = rolling_ols_slope_r2(log_c, n)
        fb.add(f"f03_reg_slope_{n}", *F3, sl, "OLS_Slope(lnC,n)", f"n={n}", n)
        fb.add(f"f03_reg_r2_{n}", *F3, r2, "OLS_R2(lnC,n)", f"n={n}", n)
        fb.add(f"f03_dist_hi_{n}", *F3, safe_div(c, h.rolling(n).max()) - 1.0, "C/Max(H,n)-1", f"n={n}", n)
        fb.add(f"f03_dist_lo_{n}", *F3, safe_div(c, l.rolling(n).min()) - 1.0, "C/Min(L,n)-1", f"n={n}", n)
    fb.add("f03_dist_hi_252", *F3, safe_div(c, h.rolling(252).max()) - 1.0, "C/Max(H,252)-1", "n=252", 252)
    fb.add("f03_dist_lo_252", *F3, safe_div(c, l.rolling(252).min()) - 1.0, "C/Min(L,252)-1", "n=252", 252)
    mtf = ((c > sma_cache[20]).astype(float) + (c > sma_cache[50]).astype(float) + (c > sma_cache[200]).astype(float)) / 3.0
    fb.add("f03_mtf_align", *F3, mtf, "Mean(C>SMA20,50,200)", "", 200)

    # =========================================================================
    # FAMILY 4: Momentum and acceleration (~82)
    # =========================================================================
    F4 = (4, "Momentum and acceleration")
    for n, m in [(5, 20), (10, 30), (15, 60), (20, 60), (22, 120), (60, 252)]:
        fb.add(f"f04_mom_spread_{n}_{m}", *F4, roc_cache[n] - roc_cache[m], "ROC(n)-ROC(m)", f"n={n},m={m}", m)
    for n in [5, 7, 10, 14, 21, 30, 60]:
        fb.add(f"f04_rsi_{n}", *F4, rsi_cache[n], "RSI(n)", f"n={n}", n)
        for k in [3, 5]:
            fb.add(f"f04_rsi_slope_{n}_{k}", *F4, rsi_cache[n] - rsi_cache[n].shift(k), "RSI(n)-RSI(n)[-k]", f"n={n},k={k}", n + k)
    for n in [5, 14, 21, 60]:
        lo_n = l.rolling(n).min()
        hi_n = h.rolling(n).max()
        stoch_k = safe_div(c - lo_n, hi_n - lo_n) * 100.0
        fb.add(f"f04_stoch_k_{n}", *F4, stoch_k, "StochK(n)", f"n={n}", n)
        fb.add(f"f04_stoch_d_{n}", *F4, stoch_k.rolling(3).mean(), "SMA(StochK,3)", f"n={n}", n + 3)
        fb.add(f"f04_willr_{n}", *F4, -100.0 * safe_div(hi_n - c, hi_n - lo_n), "WilliamsR(n)", f"n={n}", n)
        tp = (h + l + c) / 3.0
        tp_ma = tp.rolling(n).mean()
        mad = (tp - tp_ma).abs().rolling(n).mean()
        fb.add(f"f04_cci_{n}", *F4, safe_div(tp - tp_ma, 0.015 * mad), "CCI(n)", f"n={n}", n)
    for n, m, k in [(5, 13, 4), (12, 26, 9), (20, 50, 9)]:
        macd = safe_div(ema_cache[n] - ema_cache[m], c)
        sig = macd.ewm(span=k, adjust=False).mean()
        fb.add(f"f04_macd_{n}_{m}", *F4, macd, "(EMA(n)-EMA(m))/C", f"n={n},m={m}", m)
        fb.add(f"f04_macd_gap_{n}_{m}_{k}", *F4, macd - sig, "MACD-Signal", f"n={n},m={m},k={k}", m + k)
    for n, k in [(5, 3), (10, 5), (20, 5), (22, 10), (60, 20)]:
        fb.add(f"f04_mom_acc_{n}_{k}", *F4, roc_cache[n] - roc_cache[n].shift(k), "ROC(n)-ROC(n)[-k]", f"n={n},k={k}", n + k)
        fb.add(f"f04_mom_z_{n}", *F4, zscore(roc_cache[n], 60), "ZScore(ROC(n),60)", f"n={n}", n + 60)
        fb.add(f"f04_vol_adj_mom_{n}", *F4, safe_div(roc_cache[n], vol_cache[20]), "ROC(n)/Vol(20)", f"n={n}", max(n, 20))
    for n in [10, 20, 60]:
        p_sl = safe_div(c, c.shift(n)) - 1.0
        r_sl = (rsi_cache[14] - rsi_cache[14].shift(n)) / 100.0
        fb.add(f"f04_rsi_div_{n}", *F4, p_sl - r_sl, "PriceSlope-RSISlope", f"n={n}", max(n, 14))
        fb.add(f"f04_mom_prank_{n}", *F4, pct_rank(roc_cache[n], 120), "PctRank(ROC(n),120)", f"n={n}", n + 120)
    fb.add("f04_pos_ret_streak", *F4, streak(ret1 > 0), "Consec(Ret>0)", "", 1)
    fb.add("f04_neg_ret_streak", *F4, streak(ret1 < 0), "Consec(Ret<0)", "", 1)
    mom_agree = ((roc_cache[5] > 0).astype(float) + (roc_cache[20] > 0).astype(float) + (roc_cache[60] > 0).astype(float) + (roc_cache[120] > 0).astype(float)) / 4.0
    fb.add("f04_mom_agree", *F4, mom_agree, "Mean(ROC_5,20,60,120>0)", "", 120)

    # =========================================================================
    # FAMILY 5: Volatility and volatility regimes (~90)
    # =========================================================================
    F5 = (5, "Volatility and volatility regimes")
    log_hl = np.log(safe_div(h, l).clip(lower=EPS))
    log_co = np.log(safe_div(c, o).clip(lower=EPS))
    log_ho = np.log(safe_div(h, o).clip(lower=EPS))
    log_lo = np.log(safe_div(l, o).clip(lower=EPS))
    log_hc = np.log(safe_div(h, c).clip(lower=EPS))
    log_lc = np.log(safe_div(l, c).clip(lower=EPS))
    park_sq = (log_hl ** 2) / (4.0 * np.log(2.0))
    gk_sq = (0.5 * (log_hl ** 2) - (2.0 * np.log(2.0) - 1.0) * (log_co ** 2)).clip(lower=0.0)
    rs_sq = (log_ho * log_hc + log_lo * log_lc).clip(lower=0.0)

    for n in [5, 10, 15, 20, 30, 60, 90, 120, 252]:
        fb.add(f"f05_rvol_{n}", *F5, vol_cache[n], "Std(logRet,n)*sqrt(252)", f"n={n}", n)
    for n in [10, 20, 60]:
        fb.add(f"f05_park_vol_{n}", *F5, np.sqrt(park_sq.rolling(n).mean() * 252.0), "ParkinsonVol(n)", f"n={n}", n)
        fb.add(f"f05_gk_vol_{n}", *F5, np.sqrt(gk_sq.rolling(n).mean() * 252.0), "GarmanKlassVol(n)", f"n={n}", n)
        fb.add(f"f05_rs_vol_{n}", *F5, np.sqrt(rs_sq.rolling(n).mean() * 252.0), "RogersSatchellVol(n)", f"n={n}", n)
        fb.add(f"f05_vol_z_{n}", *F5, zscore(vol_cache[20], n), "ZScore(RVol20,n)", f"n={n}", n + 20)
        fb.add(f"f05_vol_prank_{n}", *F5, pct_rank(vol_cache[n], 252), "PctRank(RVol(n),252)", f"n={n}", n + 252)
        fb.add(f"f05_vol_persist_{n}", *F5, ret1.abs().rolling(n).corr(ret1.abs().shift(1)), "AutoCorr(|Ret|,1,n)", f"n={n}", n)
        fb.add(f"f05_tr_std_{n}", *F5, safe_div(tr, c).rolling(n).std(), "Std(TR/C,n)", f"n={n}", n)
        dn_v = ret1.clip(upper=0.0).rolling(n).std() * np.sqrt(252.0)
        up_v = ret1.clip(lower=0.0).rolling(n).std() * np.sqrt(252.0)
        fb.add(f"f05_dn_vol_{n}", *F5, dn_v, "DownsideVol(n)", f"n={n}", n)
        fb.add(f"f05_up_vol_{n}", *F5, up_v, "UpsideVol(n)", f"n={n}", n)
        fb.add(f"f05_vol_asym_{n}", *F5, safe_div(up_v, dn_v), "UpVol/DnVol", f"n={n}", n)

    atr_pct_cache = {}
    for n in [5, 10, 14, 20, 30, 60]:
        ap = safe_div(atr_cache[n], c)
        atr_pct_cache[n] = ap
        fb.add(f"f05_atr_pct_{n}", *F5, ap, "ATR(n)/Close", f"n={n}", n)
        fb.add(f"f05_avg_rng_{n}", *F5, safe_div(rng, c).rolling(n).mean(), "Mean(Range/C,n)", f"n={n}", n)
        fb.add(f"f05_atr_exp_{n}", *F5, safe_div(atr_cache[n], atr_cache[n].shift(5)) - 1.0, "ATR(n)/ATR(n)[-5]-1", f"n={n}", n + 5)

    for n, m in [(5, 20), (10, 30), (10, 60), (20, 60), (20, 120), (60, 252)]:
        fb.add(f"f05_vol_ratio_{n}_{m}", *F5, safe_div(vol_cache[n], vol_cache[m]), "RVol(n)/RVol(m)", f"n={n},m={m}", m)
    for n, m in [(5, 20), (10, 30), (10, 60), (14, 60), (20, 60)]:
        fb.add(f"f05_rng_comp_{n}_{m}", *F5, safe_div(atr_cache[n], atr_cache[m]), "ATR(n)/ATR(m)", f"n={n},m={m}", m)
    for n, k in [(10, 5), (20, 5), (20, 10), (60, 20)]:
        fb.add(f"f05_vol_chg_{n}_{k}", *F5, safe_div(vol_cache[n], vol_cache[n].shift(k)) - 1.0, "RVol/RVol[-k]-1", f"n={n},k={k}", n + k)

    hi_vol_flag = (vol_cache[20] > vol_cache[20].rolling(252, min_periods=60).quantile(0.75)).astype(np.float64)
    lo_vol_flag = (vol_cache[20] < vol_cache[20].rolling(252, min_periods=60).quantile(0.25)).astype(np.float64)
    for n in [20, 60]:
        fb.add(f"f05_hivol_freq_{n}", *F5, hi_vol_flag.rolling(n).mean(), "HiVolFreq(n)", f"n={n}", n + 252)
        fb.add(f"f05_lovol_freq_{n}", *F5, lo_vol_flag.rolling(n).mean(), "LoVolFreq(n)", f"n={n}", n + 252)
    fb.add("f05_vol_reg_trans", *F5, hi_vol_flag.diff().fillna(0.0), "Diff(HiVolRegime)", "", 252)

    # =========================================================================
    # FAMILY 6: Volume, turnover and participation (~100)
    # =========================================================================
    F6 = (6, "Volume and turnover")
    up_v_day = np.where(ret1 > 0, v, 0.0)
    dn_v_day = np.where(ret1 < 0, v, 0.0)
    up_v_s = pd.Series(up_v_day, index=idx)
    dn_v_s = pd.Series(dn_v_day, index=idx)

    for n in [3, 5, 10, 15, 20, 30, 60, 90, 120]:
        v_ma = v.rolling(n, min_periods=max(2, n // 2)).mean()
        to_ma = turnover.rolling(n, min_periods=max(2, n // 2)).mean()
        fb.add(f"f06_rvol_{n}", *F6, safe_div(v, v_ma), "Vol/SMA(Vol,n)", f"n={n}", n)
        fb.add(f"f06_rto_{n}", *F6, safe_div(turnover, to_ma), "TO/SMA(TO,n)", f"n={n}", n)
        fb.add(f"f06_vz_{n}", *F6, zscore(log_v, n), "ZScore(logVol,n)", f"n={n}", n)
        fb.add(f"f06_v_prank_{n}", *F6, pct_rank(v, n), "PctRank(Vol,n)", f"n={n}", n)
        fb.add(f"f06_to_prank_{n}", *F6, pct_rank(turnover, n), "PctRank(TO,n)", f"n={n}", n)
    for n in [5, 10, 20, 60]:
        v_sum = v.rolling(n).sum()
        fb.add(f"f06_v_roc_{n}", *F6, safe_div(v, v.shift(n)) - 1.0, "Vol/Vol[-n]-1", f"n={n}", n)
        fb.add(f"f06_up_v_share_{n}", *F6, safe_div(up_v_s.rolling(n).sum(), v_sum), "UpVol/TotVol", f"n={n}", n)
        fb.add(f"f06_dn_v_share_{n}", *F6, safe_div(dn_v_s.rolling(n).sum(), v_sum), "DnVol/TotVol", f"n={n}", n)
        fb.add(f"f06_v_cv_{n}", *F6, safe_div(v.rolling(n).std(), v.rolling(n).mean()), "Std(V)/Mean(V)", f"n={n}", n)
        fb.add(f"f06_v_consist_{n}", *F6, (v > v.rolling(n).mean()).rolling(n).mean(), "Freq(V>SMA(V))", f"n={n}", n)
        fb.add(f"f06_v_spike_freq_{n}", *F6, (v > 2.0 * v.rolling(20).mean()).rolling(n).mean(), "Freq(V>2*V20)", f"n={n}", max(n, 20))
        fb.add(f"f06_v_max_conc_{n}", *F6, safe_div(v.rolling(n).max(), v_sum), "Max(V)/Sum(V)", f"n={n}", n)
        fb.add(f"f06_to_med_{n}", *F6, np.log1p(turnover.rolling(n).median().clip(lower=0.0)), "log1p(MedTO,n)", f"n={n}", n)
        fb.add(f"f06_to_std_{n}", *F6, log_to.rolling(n).std(), "Std(logTO,n)", f"n={n}", n)
        fb.add(f"f06_v_rng_int_{n}", *F6, zscore(log_v, n) * safe_div(rng, c), "VolZ*RangePct", f"n={n}", n)
        fb.add(f"f06_vp_div_{n}", *F6, zscore(log_v, n) - zscore(ret1.abs(), n), "VolZ-AbsRetZ", f"n={n}", n)
        sl_v, _ = rolling_ols_slope_r2(log_v, n)
        fb.add(f"f06_v_slope_{n}", *F6, sl_v, "OLS_Slope(logV,n)", f"n={n}", n)
    for n, m in [(5, 20), (10, 30), (20, 60)]:
        fb.add(f"f06_v_acc_{n}_{m}", *F6, safe_div(v.rolling(n).mean(), v.rolling(m).mean()) - 1.0, "SMA(V,n)/SMA(V,m)-1", f"n={n},m={m}", m)
        fb.add(f"f06_to_growth_{n}_{m}", *F6, safe_div(turnover.rolling(n).mean(), turnover.rolling(m).mean()) - 1.0, "TO(n)/TO(m)-1", f"n={n},m={m}", m)

    # =========================================================================
    # FAMILY 7: Price-volume relationships (~80)
    # =========================================================================
    F7 = (7, "Price-volume relationships")
    signed_v = np.sign(ret1.fillna(0.0)) * v
    obv = signed_v.cumsum()
    mfm = safe_div((c - l) - (h - c), rng)
    mfv = mfm * v
    adl = mfv.cumsum()
    vpt = (ret1.fillna(0.0) * v).cumsum()
    tp = (h + l + c) / 3.0
    raw_mf = tp * v
    pos_mf = np.where(tp > tp.shift(1), raw_mf, 0.0)
    neg_mf = np.where(tp < tp.shift(1), raw_mf, 0.0)
    pos_mf_s = pd.Series(pos_mf, index=idx)
    neg_mf_s = pd.Series(neg_mf, index=idx)

    for n in [5, 10, 14, 20, 30, 60]:
        fb.add(f"f07_obv_z_{n}", *F7, zscore(obv, n), "ZScore(OBV,n)", f"n={n}", n)
        fb.add(f"f07_obv_chg_{n}", *F7, safe_div(obv - obv.shift(n), v.rolling(n).sum()), "dOBV/SumV", f"n={n}", n)
        mfr = safe_div(pos_mf_s.rolling(n).sum(), neg_mf_s.rolling(n).sum())
        mfi = 100.0 - (100.0 / (1.0 + mfr))
        cmf = safe_div(mfv.rolling(n).sum(), v.rolling(n).sum())
        fb.add(f"f07_mfi_{n}", *F7, mfi, "MFI(n)", f"n={n}", n)
        fb.add(f"f07_mfi_mom_{n}", *F7, mfi - mfi.shift(5), "MFI(n)-MFI(n)[-5]", f"n={n}", n + 5)
        fb.add(f"f07_cmf_{n}", *F7, cmf, "CMF(n)", f"n={n}", n)
        fb.add(f"f07_cmf_mom_{n}", *F7, cmf - cmf.shift(5), "CMF(n)-CMF(n)[-5]", f"n={n}", n + 5)
        fi = (c.diff() * v).ewm(span=n, adjust=False).mean()
        fb.add(f"f07_force_z_{n}", *F7, zscore(fi, max(20, n)), "ZScore(ForceIdx(n))", f"n={n}", max(20, n))
        fb.add(f"f07_vpt_chg_{n}", *F7, safe_div(vpt - vpt.shift(n), v.rolling(n).sum()), "dVPT/SumV", f"n={n}", n)
        fb.add(f"f07_ret_v_corr_{n}", *F7, ret1.rolling(n).corr(log_v), "Corr(Ret,logV,n)", f"n={n}", n)
        fb.add(f"f07_up_dn_v_rat_{n}", *F7, np.log1p(safe_div(up_v_s.rolling(n).sum(), dn_v_s.rolling(n).sum()).clip(lower=0.0, upper=50.0)), "log(UpV/DnV)", f"n={n}", n)
        fb.add(f"f07_clv_vz_{n}", *F7, clv * zscore(log_v, n), "CLV*VolZ(n)", f"n={n}", n)
        fb.add(f"f07_v_conf_{n}", *F7, roc_cache[n] * safe_div(v, v.rolling(n).mean()), "ROC(n)*RVOL(n)", f"n={n}", n)
        fb.add(f"f07_acc_freq_{n}", *F7, (signed_v > 0).rolling(n).mean(), "Freq(SignedV>0,n)", f"n={n}", n)
    for n in [10, 20, 60]:
        sl_obv, _ = rolling_ols_slope_r2(zscore(obv, 60).fillna(0.0), n)
        sl_adl, _ = rolling_ols_slope_r2(zscore(adl, 60).fillna(0.0), n)
        sl_p, _ = rolling_ols_slope_r2(log_c, n)
        fb.add(f"f07_obv_slope_{n}", *F7, sl_obv, "Slope(OBV_Z,n)", f"n={n}", n + 60)
        fb.add(f"f07_adl_slope_{n}", *F7, sl_adl, "Slope(ADL_Z,n)", f"n={n}", n + 60)
        fb.add(f"f07_obv_p_div_{n}", *F7, sl_p * 100.0 - sl_obv, "PriceSlope-OBVSlope", f"n={n}", n + 60)
        fb.add(f"f07_vol_eff_{n}", *F7, safe_div(ret1.abs(), log_to).rolling(n).mean(), "Mean(|Ret|/logTO,n)", f"n={n}", n)

    # =========================================================================
    # FAMILY 8: Breakout, resistance and support (~80) — STRICTLY shift(1)
    # =========================================================================
    F8 = (8, "Breakout, resistance and support")
    bo_dist_cache = {}
    for n in [10, 20, 30, 55, 60, 90, 120, 252]:
        prev_hi = h.shift(1).rolling(n, min_periods=max(5, n // 2)).max()
        prev_lo = l.shift(1).rolling(n, min_periods=max(5, n // 2)).min()
        bo_d = safe_div(c, prev_hi) - 1.0
        bo_dist_cache[n] = bo_d
        bo_flag = (c > prev_hi).astype(np.float64)
        fb.add(f"f08_bo_dist_{n}", *F8, bo_d, "C/PrevMax(H,n)-1", f"n={n}", n)
        fb.add(f"f08_bo_flag_{n}", *F8, bo_flag, "C>PrevMax(H,n)", f"n={n}", n)
        fb.add(f"f08_rng_pos_{n}", *F8, safe_div(c - prev_lo, prev_hi - prev_lo), "(C-PrevLo)/(PrevHi-PrevLo)", f"n={n}", n)
        fb.add(f"f08_bo_persist_{n}", *F8, streak(c > prev_hi), "Consec(C>PrevHi)", f"n={n}", n)
        fb.add(f"f08_res_tests_{n}", *F8, (h >= prev_hi * 0.98).rolling(n).sum(), "Count(H>=0.98*PrevHi)", f"n={n}", n)
        fb.add(f"f08_sup_tests_{n}", *F8, (l <= prev_lo * 1.02).rolling(n).sum(), "Count(L<=1.02*PrevLo)", f"n={n}", n)
        fb.add(f"f08_res_comp_{n}", *F8, bo_d - bo_d.shift(5), "d(BoDist(n),5)", f"n={n}", n + 5)
        sup_d = safe_div(c, prev_lo) - 1.0
        fb.add(f"f08_sup_comp_{n}", *F8, sup_d - sup_d.shift(5), "d(SupDist(n),5)", f"n={n}", n + 5)

    for n in [20, 55, 120, 252]:
        prev_hi = h.shift(1).rolling(n, min_periods=max(5, n // 2)).max()
        bo_flag = (c > prev_hi).astype(np.float64)
        rvol20 = safe_div(v, v.rolling(20).mean())
        fb.add(f"f08_bo_vol_{n}", *F8, bo_flag * rvol20, "BoFlag*RVOL20", f"n={n}", n)
        fb.add(f"f08_bo_clv_{n}", *F8, bo_flag * clv, "BoFlag*CLV", f"n={n}", n)
        fb.add(f"f08_bo_rng_exp_{n}", *F8, bo_flag * safe_div(rng, atr_cache[20]), "BoFlag*Range/ATR20", f"n={n}", n)
        # Failed breakout: broke above prev_hi yesterday, closed back below today
        failed_bo = ((c.shift(1) > prev_hi.shift(1)) & (c < prev_hi.shift(1))).astype(np.float64)
        fb.add(f"f08_failed_bo_cnt_{n}", *F8, failed_bo.rolling(60).sum(), "Sum(FailedBO,60)", f"n={n}", n + 60)
        tot_bo = bo_flag.rolling(60).sum()
        fb.add(f"f08_false_bo_rat_{n}", *F8, safe_div(failed_bo.rolling(60).sum(), tot_bo + 1.0), "FailedBO/(TotBO+1)", f"n={n}", n + 60)
        vol_bo = ((bo_flag > 0) & (rvol20 > 1.5)).astype(np.float64)
        fb.add(f"f08_vol_bo_freq_{n}", *F8, safe_div(vol_bo.rolling(60).sum(), tot_bo + 1.0), "VolConfirmedBO/TotBO", f"n={n}", n + 60)

    # =========================================================================
    # FAMILY 9: Base formation and consolidation (~70)
    # =========================================================================
    F9 = (9, "Base formation and consolidation")
    hl_flag = (l > l.shift(1)).astype(np.float64)
    lh_flag = (h < h.shift(1)).astype(np.float64)
    narrow_flag = (rng < rng.rolling(20).median() * 0.7).astype(np.float64)
    vol_decl_streak = streak(v < v.shift(1))
    fb.add("f09_vol_decl_streak", *F9, vol_decl_streak, "Consec(V<V[-1])", "", 2)

    base_tight_cache = {}
    vol_dry_cache = {}
    for n in [10, 15, 20, 30, 40, 60, 90]:
        hi_n = h.rolling(n).max()
        lo_n = l.rolling(n).min()
        bw = safe_div(hi_n - lo_n, c)
        fb.add(f"f09_base_width_{n}", *F9, bw, "(MaxH-MinL)/C", f"n={n}", n)
        fb.add(f"f09_base_depth_{n}", *F9, 1.0 - safe_div(c, hi_n), "1-C/MaxH", f"n={n}", n)
        fb.add(f"f09_base_contr_{n}", *F9, bw - bw.shift(5), "d(BaseWidth,5)", f"n={n}", n + 5)
        fb.add(f"f09_hl_cnt_{n}", *F9, hl_flag.rolling(n).mean(), "Mean(HigherLow,n)", f"n={n}", n)
        fb.add(f"f09_lh_cnt_{n}", *F9, lh_flag.rolling(n).mean(), "Mean(LowerHigh,n)", f"n={n}", n)
        fb.add(f"f09_price_stab_{n}", *F9, ret1.abs().rolling(n).median(), "Median(|Ret|,n)", f"n={n}", n)
        fb.add(f"f09_tight_freq_{n}", *F9, narrow_flag.rolling(n).mean(), "Mean(NarrowRng,n)", f"n={n}", n)
        fb.add(f"f09_base_bo_pres_{n}", *F9, safe_div(c - lo_n, hi_n - lo_n) / (bw + 0.01), "RngPos/(BaseWidth+0.01)", f"n={n}", n)
        # Base duration: consecutive days inside current 20% band
        in_base = (bw < 0.20)
        fb.add(f"f09_base_dur_{n}", *F9, streak(in_base), "Consec(BaseWidth<20%)", f"n={n}", n)

    for n, m in [(5, 20), (10, 30), (10, 60), (20, 60)]:
        vd = safe_div(v.rolling(n).mean(), v.rolling(m).mean())
        rt = safe_div(tr.rolling(n).mean(), tr.rolling(m).mean())
        vol_dry_cache[(n, m)] = vd
        base_tight_cache[(n, m)] = rt
        fb.add(f"f09_vol_dryup_{n}_{m}", *F9, vd, "SMA(V,n)/SMA(V,m)", f"n={n},m={m}", m)
        fb.add(f"f09_rng_tight_{n}_{m}", *F9, rt, "SMA(TR,n)/SMA(TR,m)", f"n={n},m={m}", m)
        fb.add(f"f09_base_qual_{n}_{m}", *F9, (1.0 / (rt + 0.1)) * (1.0 / (vd + 0.1)), "Tightness*DryUp", f"n={n},m={m}", m)

    # =========================================================================
    # FAMILY 10: Gap and opening behaviour (~45)
    # =========================================================================
    F10 = (10, "Gap and opening behaviour")
    gap = safe_div(o, prev_c) - 1.0
    gap_dir = np.sign(gap.fillna(0.0))
    intraday = safe_div(c, o) - 1.0
    gap_rev = ((gap * intraday) < 0).astype(np.float64)
    gap_cont = ((gap * intraday) > 0).astype(np.float64)
    gap_fill = np.where(gap > 0, safe_div(o - l, o - prev_c), np.where(gap < 0, safe_div(h - o, prev_c - o), 0.0))
    gap_fill_s = pd.Series(np.clip(gap_fill, 0.0, 2.0), index=idx)

    fb.add("f10_gap_pct", *F10, gap, "Open/PrevClose-1", "", 1)
    fb.add("f10_gap_dir", *F10, gap_dir, "Sign(Gap)", "", 1)
    fb.add("f10_gap_fill", *F10, gap_fill_s, "GapFillProxy", "", 1)
    fb.add("f10_gap_ft", *F10, intraday * gap_dir, "IntradayRet*Sign(Gap)", "", 1)
    fb.add("f10_gap_vol", *F10, gap.abs() * safe_div(v, v.rolling(20).mean()), "|Gap|*RVOL20", "", 20)
    for n in [5, 10, 14, 20, 60]:
        fb.add(f"f10_gap_atr_{n}", *F10, safe_div(o - prev_c, atr_cache[n]), "Gap/ATR(n)", f"n={n}", n)
    for n in [10, 20, 60, 120]:
        fb.add(f"f10_gap_rev_freq_{n}", *F10, gap_rev.rolling(n).mean(), "Mean(GapRev,n)", f"n={n}", n)
        fb.add(f"f10_gap_cont_freq_{n}", *F10, gap_cont.rolling(n).mean(), "Mean(GapCont,n)", f"n={n}", n)
        fb.add(f"f10_pos_gap_freq_{n}", *F10, (gap > 0.005).rolling(n).mean(), "Mean(Gap>0.5%,n)", f"n={n}", n)
        fb.add(f"f10_neg_gap_freq_{n}", *F10, (gap < -0.005).rolling(n).mean(), "Mean(Gap<-0.5%,n)", f"n={n}", n)
        fb.add(f"f10_avg_pos_gap_{n}", *F10, gap.clip(lower=0.0).rolling(n).mean(), "Mean(PosGap,n)", f"n={n}", n)
        fb.add(f"f10_avg_neg_gap_{n}", *F10, gap.clip(upper=0.0).rolling(n).mean(), "Mean(NegGap,n)", f"n={n}", n)
        fb.add(f"f10_gap_std_{n}", *F10, gap.rolling(n).std(), "Std(Gap,n)", f"n={n}", n)
        fb.add(f"f10_gap_z_{n}", *F10, zscore(gap, n), "ZScore(Gap,n)", f"n={n}", n)
        fb.add(f"f10_gap_prank_{n}", *F10, pct_rank(gap.abs(), n), "PctRank(|Gap|,n)", f"n={n}", n)

    # =========================================================================
    # FAMILY 11: Drawdown and downside-risk features (~65)
    # =========================================================================
    F11 = (11, "Drawdown and downside risk")
    dd_cache = {}
    for n in [10, 20, 40, 60, 120, 252]:
        roll_max = c.rolling(n, min_periods=max(5, n // 2)).max()
        roll_min = c.rolling(n, min_periods=max(5, n // 2)).min()
        cur_dd = safe_div(c, roll_max) - 1.0
        dd_cache[n] = cur_dd
        max_dd = cur_dd.rolling(n, min_periods=max(5, n // 2)).min()
        ulcer = np.sqrt((cur_dd ** 2).rolling(n, min_periods=max(5, n // 2)).mean())
        recov = safe_div(safe_div(c, roll_min) - 1.0, max_dd.abs() + 0.01)
        fb.add(f"f11_cur_dd_{n}", *F11, cur_dd, "C/RollMax(n)-1", f"n={n}", n)
        fb.add(f"f11_max_dd_{n}", *F11, max_dd, "Min(CurDD,n)", f"n={n}", n)
        fb.add(f"f11_ulcer_{n}", *F11, ulcer, "UlcerIndex(n)", f"n={n}", n)
        fb.add(f"f11_recov_rat_{n}", *F11, recov.clip(upper=10.0), "GainFromTrough/|MaxDD|", f"n={n}", n)
        fb.add(f"f11_dd_acc_{n}", *F11, cur_dd - cur_dd.shift(5), "d(CurDD,5)", f"n={n}", n + 5)
        fb.add(f"f11_dd_dur_{n}", *F11, streak(c < roll_max), "Consec(C<RollMax)", f"n={n}", n)
        # Expected shortfall proxy (mean of returns in bottom 10%)
        q10 = ret1.rolling(n, min_periods=max(5, n // 2)).quantile(0.10)
        es = ret1.where(ret1 <= q10).rolling(n, min_periods=1).mean().fillna(q10)
        fb.add(f"f11_es_proxy_{n}", *F11, es, "Mean(Ret<=Q10,n)", f"n={n}", n)
        fb.add(f"f11_tail_loss_freq_{n}", *F11, (ret1 < -0.03).rolling(n).mean(), "Freq(Ret<-3%,n)", f"n={n}", n)
        fb.add(f"f11_gap_dn_freq_{n}", *F11, (gap < -0.015).rolling(n).mean(), "Freq(Gap<-1.5%,n)", f"n={n}", n)
        fb.add(f"f11_lrg_dn_day_{n}", *F11, ((ret1 < -0.02) & (rng > 1.5 * atr_cache[14])).rolling(n).mean(), "Freq(LargeDnCandle,n)", f"n={n}", n)

    # Downside beta vs benchmark
    dn_b_mask = b_ret1 < 0
    r_dn_b = ret1.where(dn_b_mask)
    b_dn_b = b_ret1.where(dn_b_mask)
    dn_beta_cache = {}
    for n in [60, 120, 252]:
        cov = r_dn_b.rolling(n, min_periods=15).cov(b_dn_b)
        var = b_dn_b.rolling(n, min_periods=15).var()
        db = safe_div(cov, var).clip(-5.0, 5.0)
        dn_beta_cache[n] = db
        fb.add(f"f11_dn_beta_{n}", *F11, db, "DownsideBeta(n)", f"n={n}", n)
    fb.add("f11_dn_vol_rat_20_60", *F11, safe_div(ret1.clip(upper=0).rolling(20).std(), ret1.clip(upper=0).rolling(60).std()), "DnVol20/DnVol60", "", 60)
    fb.add("f11_loss_asym_60", *F11, safe_div(ret1.clip(upper=0).rolling(60).std(), ret1.clip(lower=0).rolling(60).std()), "DnVol60/UpVol60", "", 60)

    # =========================================================================
    # FAMILY 12: Liquidity and tradability (~55)
    # =========================================================================
    F12 = (12, "Liquidity and tradability")
    amihud_day = safe_div(ret1.abs(), turnover / 1e7 + 1.0)
    rng_to = safe_div(safe_div(rng, c), log_to + 1.0)
    fb.add("f12_amihud_1", *F12, amihud_day, "|Ret|/(TO_Cr+1)", "", 1)
    fb.add("f12_rng_to_1", *F12, rng_to, "RangePct/logTO", "", 1)

    for n in [10, 20, 60, 120]:
        fb.add(f"f12_med_to_{n}", *F12, np.log1p(turnover.rolling(n).median().clip(lower=0.0)), "log1p(MedTO,n)", f"n={n}", n)
        fb.add(f"f12_to_q10_{n}", *F12, np.log1p(turnover.rolling(n).quantile(0.10).clip(lower=0.0)), "log1p(TO_Q10,n)", f"n={n}", n)
        fb.add(f"f12_to_min_{n}", *F12, np.log1p(turnover.rolling(n).min().clip(lower=0.0)), "log1p(MinTO,n)", f"n={n}", n)
        fb.add(f"f12_zero_v_frac_{n}", *F12, (v <= 0).rolling(n).mean(), "Freq(Vol==0,n)", f"n={n}", n)
        fb.add(f"f12_amihud_{n}", *F12, amihud_day.rolling(n).mean(), "Mean(Amihud,n)", f"n={n}", n)
        fb.add(f"f12_amihud_z_{n}", *F12, zscore(amihud_day, n), "ZScore(Amihud,n)", f"n={n}", n)
        fb.add(f"f12_to_stab_{n}", *F12, safe_div(turnover.rolling(n).std(), turnover.rolling(n).mean()), "Std(TO)/Mean(TO)", f"n={n}", n)
        fb.add(f"f12_rng_to_mean_{n}", *F12, rng_to.rolling(n).mean(), "Mean(Rng/logTO,n)", f"n={n}", n)
        fb.add(f"f12_low_v_freq_{n}", *F12, (v < 0.5 * v.rolling(60).mean()).rolling(n).mean(), "Freq(V<0.5*V60,n)", f"n={n}", max(n, 60))
        fb.add(f"f12_hi_imp_freq_{n}", *F12, (amihud_day > amihud_day.rolling(60).quantile(0.8)).rolling(n).mean(), "Freq(HiAmihud,n)", f"n={n}", max(n, 60))
        fb.add(f"f12_stag_freq_{n}", *F12, (ret1.abs() < 0.002).rolling(n).mean(), "Freq(|Ret|<0.2%,n)", f"n={n}", n)
        sl_to, _ = rolling_ols_slope_r2(log_to, n)
        fb.add(f"f12_liq_slope_{n}", *F12, sl_to, "OLS_Slope(logTO,n)", f"n={n}", n)
        fb.add(f"f12_to_floor_cons_{n}", *F12, (turnover > turnover.rolling(60).quantile(0.25)).rolling(n).mean(), "Freq(TO>Q25,n)", f"n={n}", max(n, 60))
    fb.add("f12_to_acc_20", *F12, log_to.rolling(20).mean().diff(5), "d(MeanLogTO20,5)", "", 25)

    # =========================================================================
    # FAMILY 13: Statistical and distributional features (~70)
    # =========================================================================
    F13 = (13, "Statistical and distributional features")
    for n in [20, 40, 60, 120, 252]:
        fb.add(f"f13_skew_{n}", *F13, ret1.rolling(n).skew(), "Skew(Ret,n)", f"n={n}", n)
        fb.add(f"f13_kurt_{n}", *F13, ret1.rolling(n).kurt(), "Kurt(Ret,n)", f"n={n}", n)
        med = ret1.rolling(n).median()
        mad = (ret1 - med).abs().rolling(n).median()
        q90 = ret1.rolling(n).quantile(0.90)
        q75 = ret1.rolling(n).quantile(0.75)
        q25 = ret1.rolling(n).quantile(0.25)
        q10 = ret1.rolling(n).quantile(0.10)
        fb.add(f"f13_mad_{n}", *F13, mad, "MAD(Ret,n)", f"n={n}", n)
        fb.add(f"f13_q90_{n}", *F13, q90, "Q90(Ret,n)", f"n={n}", n)
        fb.add(f"f13_q10_{n}", *F13, q10, "Q10(Ret,n)", f"n={n}", n)
        fb.add(f"f13_qspread_{n}", *F13, q90 - q10, "Q90-Q10", f"n={n}", n)
        fb.add(f"f13_iqr_{n}", *F13, q75 - q25, "Q75-Q25", f"n={n}", n)
        fb.add(f"f13_tail_asym_{n}", *F13, safe_div(q90.abs(), q10.abs() + 0.001), "|Q90|/|Q10|", f"n={n}", n)
        fb.add(f"f13_ext_ret_freq_{n}", *F13, (ret1.abs() > 2.0 * ret1.rolling(n).std()).rolling(n).mean(), "Freq(|Ret|>2SD,n)", f"n={n}", n)
        # Variance ratio proxy: Var(k-day ret) / (k * Var(1-day ret))
        vr5 = safe_div(log_c.diff(5).rolling(n).var(), 5.0 * log_ret1.rolling(n).var())
        fb.add(f"f13_var_rat5_{n}", *F13, vr5, "VarRatio(5,n)", f"n={n}", n + 5)
        # Hurst proxy via R/S on rolling window
        r_cum = (ret1 - ret1.rolling(n).mean()).rolling(n).max() - (ret1 - ret1.rolling(n).mean()).rolling(n).min()
        hurst_p = np.log(safe_div(r_cum, ret1.rolling(n).std()).clip(lower=1.0)) / np.log(n)
        fb.add(f"f13_hurst_p_{n}", *F13, hurst_p, "HurstProxy(n)", f"n={n}", n)
        # Distribution shift: recent 10d mean vs n-day mean scaled by std
        fb.add(f"f13_dist_shift_{n}", *F13, safe_div(ret1.rolling(10).mean() - ret1.rolling(n).mean(), ret1.rolling(n).std()), "DistShift(10,n)", f"n={n}", n)
        # Binned sign-entropy proxy (binary entropy of up/down prob)
        p_up = (ret1 > 0).rolling(n).mean().clip(0.01, 0.99)
        ent = -(p_up * np.log2(p_up) + (1.0 - p_up) * np.log2(1.0 - p_up))
        fb.add(f"f13_sign_ent_{n}", *F13, ent, "SignEntropy(n)", f"n={n}", n)
        # Positive/negative tail mean ratio
        fb.add(f"f13_pos_q90_{n}", *F13, ret1.clip(lower=0).rolling(n).quantile(0.90), "Q90(PosRet,n)", f"n={n}", n)

    # =========================================================================
    # FAMILY 14: Autocorrelation and time-series structure (~48)
    # =========================================================================
    F14 = (14, "Autocorrelation and time-series structure")
    up_f = (ret1 > 0).astype(np.float64)
    dn_f = (ret1 < 0).astype(np.float64)
    cont_f = ((ret1 * ret1.shift(1)) > 0).astype(np.float64)
    rev_f = ((ret1 * ret1.shift(1)) < 0).astype(np.float64)

    for n in [20, 60, 120]:
        for lag in [1, 2, 5]:
            fb.add(f"f14_ac_ret_{lag}_{n}", *F14, ret1.rolling(n).corr(ret1.shift(lag)), "AC(Ret,lag,n)", f"lag={lag},n={n}", n + lag)
            fb.add(f"f14_ac_absret_{lag}_{n}", *F14, ret1.abs().rolling(n).corr(ret1.abs().shift(lag)), "AC(|Ret|,lag,n)", f"lag={lag},n={n}", n + lag)
            fb.add(f"f14_ac_sqret_{lag}_{n}", *F14, (ret1 ** 2).rolling(n).corr((ret1 ** 2).shift(lag)), "AC(Ret^2,lag,n)", f"lag={lag},n={n}", n + lag)
            fb.add(f"f14_ac_vol_{lag}_{n}", *F14, log_v.rolling(n).corr(log_v.shift(lag)), "AC(logV,lag,n)", f"lag={lag},n={n}", n + lag)
        fb.add(f"f14_ac_rng_{n}", *F14, safe_div(rng, c).rolling(n).corr(safe_div(rng, c).shift(1)), "AC(Rng,1,n)", f"n={n}", n + 1)
        fb.add(f"f14_p_pos_pos_{n}", *F14, safe_div((up_f * up_f.shift(1)).rolling(n).sum(), up_f.shift(1).rolling(n).sum()), "P(+|+)", f"n={n}", n)
        fb.add(f"f14_p_neg_neg_{n}", *F14, safe_div((dn_f * dn_f.shift(1)).rolling(n).sum(), dn_f.shift(1).rolling(n).sum()), "P(-|-)", f"n={n}", n)
        fb.add(f"f14_cont_freq_{n}", *F14, cont_f.rolling(n).mean(), "Freq(Cont,n)", f"n={n}", n)
        fb.add(f"f14_rev_freq_{n}", *F14, rev_f.rolling(n).mean(), "Freq(Rev,n)", f"n={n}", n)

    # =========================================================================
    # FAMILY 15: Benchmark-relative strength (~56)
    # =========================================================================
    F15 = (15, "Benchmark-relative strength")
    rel_ratio = safe_div(c, b_close)
    log_rel = np.log(rel_ratio.clip(lower=EPS))
    rel_roc_cache = {}
    for n in [5, 10, 20, 22, 40, 60, 120, 252]:
        rroc = roc_cache[n] - b_close.pct_change(n)
        rel_roc_cache[n] = rroc
        fb.add(f"f15_rel_roc_{n}", *F15, rroc, "ROC_s(n)-ROC_b(n)", f"n={n}", n)
        fb.add(f"f15_rel_hi_dist_{n}", *F15, safe_div(rel_ratio, rel_ratio.rolling(n).max()) - 1.0, "RelRatio/Max(RelRatio,n)-1", f"n={n}", n)
        fb.add(f"f15_rel_prank_{n}", *F15, pct_rank(rroc, 120), "PctRank(RelROC,120)", f"n={n}", n + 120)
    for n in [14, 20, 60, 120]:
        fb.add(f"f15_rel_rsi_{n}", *F15, rsi_series(rel_ratio, n), "RSI(RelRatio,n)", f"n={n}", n)
        sl_r, _ = rolling_ols_slope_r2(log_rel, n)
        fb.add(f"f15_rel_slope_{n}", *F15, sl_r, "OLS_Slope(logRel,n)", f"n={n}", n)
        cov = ret1.rolling(n).cov(b_ret1)
        var = b_ret1.rolling(n).var()
        beta = safe_div(cov, var).clip(-5.0, 5.0)
        fb.add(f"f15_beta_{n}", *F15, beta, "Beta(n)", f"n={n}", n)
        fb.add(f"f15_alpha_{n}", *F15, roc_cache[n] - beta * b_close.pct_change(n), "AlphaProxy(n)", f"n={n}", n)
        fb.add(f"f15_b_corr_{n}", *F15, ret1.rolling(n).corr(b_ret1), "Corr(Stock,Bench,n)", f"n={n}", n)
        fb.add(f"f15_rel_vol_{n}", *F15, safe_div(ret1.rolling(n).std(), b_ret1.rolling(n).std()), "Vol_s/Vol_b", f"n={n}", n)
        b_dd = safe_div(b_close, b_close.rolling(n).max()) - 1.0
        s_dd = safe_div(c, c.rolling(n).max()) - 1.0
        fb.add(f"f15_rel_dd_{n}", *F15, s_dd - b_dd, "StockDD-BenchDD", f"n={n}", n)
        dn_rs = (ret1 - b_ret1).where(b_ret1 < 0).rolling(n, min_periods=5).mean()
        fb.add(f"f15_dn_mkt_rs_{n}", *F15, dn_rs, "Mean(RelRet|Bench<0,n)", f"n={n}", n)
    for n in [10, 20, 60]:
        fb.add(f"f15_rel_acc_{n}", *F15, rel_roc_cache[n] - rel_roc_cache[n].shift(5), "d(RelROC(n),5)", f"n={n}", n + 5)

    # =========================================================================
    # FAMILY 16: Sector and industry relative strength (~45)
    # =========================================================================
    F16 = (16, "Sector-relative strength")
    sec_ratio = safe_div(c, sec_close)
    log_sec_r = np.log(sec_ratio.clip(lower=EPS))
    sec_roc_cache = {}
    for n in [5, 10, 20, 40, 60, 120]:
        sroc = roc_cache[n] - sec_close.pct_change(n)
        sec_roc_cache[n] = sroc
        fb.add(f"f16_sec_rel_roc_{n}", *F16, sroc, "ROC_s-ROC_sec", f"n={n}", n)
        fb.add(f"f16_sec_rel_acc_{n}", *F16, sroc - sroc.shift(5), "d(SecRelROC,5)", f"n={n}", n + 5)
    for n in [20, 60, 120]:
        sl_sr, _ = rolling_ols_slope_r2(log_sec_r, n)
        fb.add(f"f16_sec_slope_{n}", *F16, sl_sr, "OLS_Slope(logSecRel,n)", f"n={n}", n)
        cov_s = ret1.rolling(n).cov(sec_ret1)
        var_s = sec_ret1.rolling(n).var()
        s_beta = safe_div(cov_s, var_s).clip(-5.0, 5.0)
        fb.add(f"f16_sec_beta_{n}", *F16, s_beta, "SecBeta(n)", f"n={n}", n)
        fb.add(f"f16_sec_corr_{n}", *F16, ret1.rolling(n).corr(sec_ret1), "Corr(Stock,Sec,n)", f"n={n}", n)
        fb.add(f"f16_sec_resid_{n}", *F16, roc_cache[n] - s_beta * sec_close.pct_change(n), "SecResidRet(n)", f"n={n}", n)
        fb.add(f"f16_sec_leadlag_{n}", *F16, ret1.rolling(n).corr(sec_ret1.shift(1)), "Corr(Stock,Sec[-1],n)", f"n={n}", n + 1)
        fb.add(f"f16_sec_rel_vol_{n}", *F16, safe_div(ret1.rolling(n).std(), sec_ret1.rolling(n).std()), "Vol_s/Vol_sec", f"n={n}", n)
        dn_sec = (ret1 - sec_ret1).where(sec_ret1 < 0).rolling(n, min_periods=5).mean()
        fb.add(f"f16_sec_dn_resil_{n}", *F16, dn_sec, "Mean(SecRelRet|Sec<0,n)", f"n={n}", n)
        fb.add(f"f16_sec_prank_{n}", *F16, pct_rank(sec_roc_cache[n], 120), "PctRank(SecRelROC,120)", f"n={n}", n + 120)
        fb.add(f"f16_sec_breadth_ma_{n}", *F16, sec_breadth.rolling(n).mean(), "Mean(SecBreadth,n)", f"n={n}", n)

    # =========================================================================
    # FAMILY 17: Market breadth and regime (~45)
    # =========================================================================
    F17 = (17, "Market breadth and regime")
    b_sma50 = b_close.rolling(50).mean()
    b_sma200 = b_close.rolling(200).mean()
    mkt_bull_state = (b_close > b_sma200).astype(np.float64)
    b_vol20 = b_ret1.rolling(20).std() * np.sqrt(252.0)
    b_vol60 = b_ret1.rolling(60).std() * np.sqrt(252.0)
    b_vol_hi = (b_vol20 > b_vol20.rolling(252, min_periods=60).median()).astype(np.float64)

    fb.add("f17_mkt_trend_50", *F17, (b_close > b_sma50).astype(np.float64), "Bench>SMA50", "", 50)
    fb.add("f17_mkt_trend_200", *F17, mkt_bull_state, "Bench>SMA200", "", 200)
    fb.add("f17_mkt_dist_50", *F17, safe_div(b_close, b_sma50) - 1.0, "Bench/SMA50-1", "", 50)
    fb.add("f17_mkt_dist_200", *F17, safe_div(b_close, b_sma200) - 1.0, "Bench/SMA200-1", "", 200)
    fb.add("f17_adv_dec_rat", *F17, mkt["adv_dec_ratio"], "Adv/Dec", "", 1)
    fb.add("f17_adv_pct", *F17, mkt["adv_pct"], "Adv/Universe", "", 1)
    fb.add("f17_mkt_disp", *F17, mkt["mkt_dispersion"], "CS_Std(Ret)", "", 1)
    fb.add("f17_sec_breadth", *F17, sec_breadth, "SectorAdvPct", "", 1)
    for w in (20, 50, 200):
        fb.add(f"f17_pct_above_sma_{w}", *F17, mkt[f"pct_above_sma_{w}"], f"PctAboveSMA{w}", f"w={w}", w)
        fb.add(f"f17_pct_above_sma_chg_{w}", *F17, mkt[f"pct_above_sma_{w}"].diff(5), f"d(PctAboveSMA{w},5)", f"w={w}", w + 5)
    for w in (20, 60, 252):
        fb.add(f"f17_new_hl_rat_{w}", *F17, np.log(mkt[f"new_hl_ratio_{w}"].clip(lower=EPS)), f"log(NH/NL,{w})", f"w={w}", w)
        fb.add(f"f17_new_hi_pct_{w}", *F17, mkt[f"new_high_pct_{w}"], f"NewHiPct({w})", f"w={w}", w)
    for n in [5, 10, 20, 60, 120]:
        b_roc = b_close.pct_change(n)
        fb.add(f"f17_mkt_mom_{n}", *F17, b_roc, "BenchROC(n)", f"n={n}", n)
        fb.add(f"f17_mkt_mom_acc_{n}", *F17, b_roc - b_roc.shift(5), "d(BenchROC,5)", f"n={n}", n + 5)
        fb.add(f"f17_mkt_dd_{n}", *F17, safe_div(b_close, b_close.rolling(n).max()) - 1.0, "BenchDD(n)", f"n={n}", n)
        fb.add(f"f17_mkt_dn_freq_{n}", *F17, (b_ret1 < 0).rolling(n).mean(), "BenchNegFreq(n)", f"n={n}", n)
        fb.add(f"f17_adv_pct_ma_{n}", *F17, mkt["adv_pct"].rolling(n).mean(), "SMA(AdvPct,n)", f"n={n}", n)
    fb.add("f17_mkt_vol_20", *F17, b_vol20, "BenchVol20", "", 20)
    fb.add("f17_mkt_vol_60", *F17, b_vol60, "BenchVol60", "", 60)
    fb.add("f17_mkt_vol_prank", *F17, pct_rank(b_vol20, 252), "PctRank(BenchVol20,252)", "", 252)
    fb.add("f17_mkt_vol_rat", *F17, safe_div(b_vol20, b_vol60), "BenchVol20/60", "", 60)
    fb.add("f17_mkt_disp_z20", *F17, zscore(mkt["mkt_dispersion"], 20), "ZScore(MktDisp,20)", "", 20)

    # =========================================================================
    # FAMILY 18: Accumulation and distribution proxies (~56)
    # =========================================================================
    F18 = (18, "Accumulation and distribution proxies")
    signed_to = np.sign(ret1.fillna(0.0)) * turnover
    pos_to = np.where(ret1 > 0, turnover, 0.0)
    neg_to = np.where(ret1 < 0, turnover, 0.0)
    pos_to_s = pd.Series(pos_to, index=idx)
    neg_to_s = pd.Series(neg_to, index=idx)
    acc_day = ((ret1 > 0.005) & (v > 1.2 * v.rolling(20).mean())).astype(np.float64)
    dist_day = ((ret1 < -0.005) & (v > 1.2 * v.rolling(20).mean())).astype(np.float64)

    fb.add("f18_clv_logv", *F18, clv * log_v, "CLV*log(1+V)", "", 1)
    fb.add("f18_acc_day", *F18, acc_day, "HiVolUpDay", "", 20)
    fb.add("f18_dist_day", *F18, dist_day, "HiVolDnDay", "", 20)
    for n in [5, 10, 20, 40, 60]:
        to_sum = turnover.rolling(n).sum()
        v_sum = v.rolling(n).sum()
        fb.add(f"f18_sv_ema_z_{n}", *F18, zscore(signed_v.ewm(span=n, adjust=False).mean(), max(20, n)), "ZScore(EMA(SignedV,n))", f"n={n}", max(20, n))
        fb.add(f"f18_pos_to_sh_{n}", *F18, safe_div(pos_to_s.rolling(n).sum(), to_sum), "PosTO/TotTO", f"n={n}", n)
        fb.add(f"f18_neg_to_sh_{n}", *F18, safe_div(neg_to_s.rolling(n).sum(), to_sum), "NegTO/TotTO", f"n={n}", n)
        fb.add(f"f18_acc_freq_{n}", *F18, acc_day.rolling(n).mean(), "Mean(AccDay,n)", f"n={n}", max(n, 20))
        fb.add(f"f18_dist_freq_{n}", *F18, dist_day.rolling(n).mean(), "Mean(DistDay,n)", f"n={n}", max(n, 20))
        fb.add(f"f18_acc_net_{n}", *F18, (acc_day - dist_day).rolling(n).mean(), "AccFreq-DistFreq", f"n={n}", max(n, 20))
        fb.add(f"f18_net_sv_{n}", *F18, safe_div(signed_v.rolling(n).sum(), v_sum), "Sum(SignedV)/Sum(V)", f"n={n}", n)
        fb.add(f"f18_net_sto_{n}", *F18, safe_div(signed_to.rolling(n).sum(), to_sum), "Sum(SignedTO)/Sum(TO)", f"n={n}", n)
        fb.add(f"f18_dist_acc_{n}", *F18, safe_div(neg_to_s.rolling(n).sum(), to_sum).diff(5), "d(NegTOShare,5)", f"n={n}", n + 5)
    for n in [10, 20, 60]:
        sl_sto, _ = rolling_ols_slope_r2(zscore(signed_to.cumsum(), 60).fillna(0.0), n)
        fb.add(f"f18_acc_slope_{n}", *F18, sl_sto, "Slope(CumSignedTO_Z,n)", f"n={n}", n + 60)
        fb.add(f"f18_vp_div_to_{n}", *F18, zscore(log_to, n) - zscore(ret1.abs(), n), "Z(logTO)-Z(|Ret|)", f"n={n}", n)

    # =========================================================================
    # FAMILY 19: Feature interactions and composites (~100)
    # =========================================================================
    F19 = (19, "Feature interactions and composites")
    for n in [10, 20, 60]:
        for m in [10, 20]:
            fb.add(f"f19_trend_x_vz_{n}_{m}", *F19, (safe_div(c, sma_cache[n]) - 1.0) * vz_cache[m], "SMADist(n)*VolZ(m)", f"n={n},m={m}", max(n, m))
            fb.add(f"f19_mom_div_vol_{n}_{m}", *F19, safe_div(roc_cache[n], vol_cache[m]), "ROC(n)/RVol(m)", f"n={n},m={m}", max(n, m))
            fb.add(f"f19_relmom_x_vz_{n}_{m}", *F19, rel_roc_cache[n] * vz_cache[m], "RelROC(n)*VolZ(m)", f"n={n},m={m}", max(n, m))
            fb.add(f"f19_dd_x_mom_{n}_{m}", *F19, dd_cache[max(n, 20)] * roc_cache[m], "CurDD*ROC(m)", f"n={n},m={m}", max(n, 20))
            fb.add(f"f19_te_div_vol_{n}_{m}", *F19, safe_div(trend_eff_cache[n], vol_cache[m]), "TrendEff(n)/RVol(m)", f"n={n},m={m}", max(n, m))
            fb.add(f"f19_bo_div_atr_{n}_{m}", *F19, safe_div(bo_dist_cache[n], atr_pct_cache[m]), "BoDist(n)/ATRpct(m)", f"n={n},m={m}", max(n, m))
    for n in [10, 20, 55, 120, 252]:
        fb.add(f"f19_bo_x_liq_{n}", *F19, bo_dist_cache[n] * log_to, "BoDist(n)*logTO", f"n={n}", n)
    for n in [5, 10, 20, 60, 120]:
        fb.add(f"f19_mom_x_liq_{n}", *F19, roc_cache[n] * log_to, "ROC(n)*logTO", f"n={n}", n)
        fb.add(f"f19_clv_x_vz_{n}", *F19, clv * vz_cache[20 if n not in vz_cache else n], "CLV*VolZ", f"n={n}", max(n, 20))
    for n in [10, 20, 60]:
        fb.add(f"f19_comp_x_mom_{n}", *F19, base_tight_cache[(10, 60)] * roc_cache[n], "RngComp(10,60)*ROC(n)", f"n={n}", max(n, 60))
        fb.add(f"f19_sec_x_mkt_{n}", *F19, sec_roc_cache[n] * mkt_bull_state, "SecRelROC(n)*MktBull", f"n={n}", max(n, 200))
        fb.add(f"f19_sec_x_ad_{n}", *F19, sec_roc_cache[n] * mkt["adv_pct"], "SecRelROC(n)*AdvPct", f"n={n}", n)
        fb.add(f"f19_rsi_x_vz_{n}", *F19, (rsi_cache[14] - 50.0) * vz_cache[n], "(RSI14-50)*VolZ(n)", f"n={n}", max(n, 14))
        fb.add(f"f19_rs_div_dnbeta_{n}", *F19, safe_div(rel_roc_cache[n], dn_beta_cache[60].abs() + 0.5), "RelROC(n)/(|DnBeta|+0.5)", f"n={n}", max(n, 60))
        fb.add(f"f19_masp_div_vol_{n}", *F19, safe_div(safe_div(sma_cache[20], sma_cache[50]) - 1.0, vol_cache[n]), "MASpread(20,50)/Vol(n)", f"n={n}", max(n, 50))
        fb.add(f"f19_base_x_dry_{n}", *F19, base_tight_cache[(10, 30)] * vol_dry_cache[(10, 30)] * (1.0 + bo_dist_cache[n]), "Tight*Dry*(1+BoDist)", f"n={n}", max(n, 30))
        fb.add(f"f19_ulcer_x_mom_{n}", *F19, safe_div(roc_cache[n], np.sqrt((dd_cache[60] ** 2).rolling(60).mean()) + 0.01), "ROC(n)/(Ulcer60+0.01)", f"n={n}", max(n, 60))
        fb.add(f"f19_acc_x_bo_{n}", *F19, acc_day.rolling(20).mean() * (bo_dist_cache[n] + 0.1), "AccFreq20*(BoDist+0.1)", f"n={n}", max(n, 20))
        fb.add(f"f19_mfi_x_rel_{n}", *F19, (rsi_cache[14] / 100.0) * rel_roc_cache[n], "RSI14*RelROC(n)", f"n={n}", max(n, 14))
        fb.add(f"f19_skew_x_mom_{n}", *F19, ret1.rolling(60).skew() * roc_cache[n], "Skew60*ROC(n)", f"n={n}", max(n, 60))
        fb.add(f"f19_dd_x_rel_{n}", *F19, dd_cache[60] * rel_roc_cache[n], "DD60*RelROC(n)", f"n={n}", max(n, 60))
        fb.add(f"f19_vol_asym_x_mom_{n}", *F19, safe_div(ret1.clip(lower=0).rolling(20).std(), ret1.clip(upper=0).rolling(20).std()) * roc_cache[n], "VolAsym20*ROC(n)", f"n={n}", max(n, 20))
        fb.add(f"f19_obv_x_trend_{n}", *F19, zscore(obv, 20) * trend_eff_cache[n], "OBV_Z20*TrendEff(n)", f"n={n}", max(n, 20))
        fb.add(f"f19_gap_x_vz_{n}", *F19, gap.rolling(n).mean() * vz_cache[20], "MeanGap(n)*VolZ20", f"n={n}", max(n, 20))
        fb.add(f"f19_amihud_x_mom_{n}", *F19, safe_div(roc_cache[n], amihud_day.rolling(20).mean() + 0.01), "ROC(n)/(Amihud20+0.01)", f"n={n}", max(n, 20))

    # =========================================================================
    # FAMILY 20: Regime-conditioned and adaptive features (~100)
    # =========================================================================
    F20 = (20, "Regime-conditioned and adaptive features")
    vol_regime_scale = (vol_cache[20] / (vol_cache[120] + EPS)).clip(0.3, 3.0)
    # Adaptive EMA (KAMA-style efficiency-weighted blend between EMA10 and EMA50)
    er10 = trend_eff_cache[10].fillna(0.5).clip(0.0, 1.0)
    adapt_ma = er10 * ema_cache[10] + (1.0 - er10) * ema_cache[50]
    adapt_rsi = np.where(vol_regime_scale > 1.2, rsi_cache[7], np.where(vol_regime_scale < 0.8, rsi_cache[21], rsi_cache[14]))
    fb.add("f20_adapt_ma_dist", *F20, safe_div(c, adapt_ma) - 1.0, "C/AdaptEMA-1", "", 50)
    fb.add("f20_adapt_rsi", *F20, adapt_rsi, "VolAdaptiveRSI", "", 120)
    fb.add("f20_vol_reg_scale", *F20, vol_regime_scale, "Clip(Vol20/Vol120)", "", 120)

    for n in [5, 10, 20, 22, 40, 60, 120]:
        fb.add(f"f20_bull_roc_{n}", *F20, roc_cache[n] * mkt_bull_state, "ROC(n)*BullRegime", f"n={n}", max(n, 200))
        fb.add(f"f20_bear_roc_{n}", *F20, roc_cache[n] * (1.0 - mkt_bull_state), "ROC(n)*BearRegime", f"n={n}", max(n, 200))
        fb.add(f"f20_hivol_roc_{n}", *F20, roc_cache[n] * b_vol_hi, "ROC(n)*HiMktVol", f"n={n}", max(n, 252))
        fb.add(f"f20_lovol_roc_{n}", *F20, roc_cache[n] * (1.0 - b_vol_hi), "ROC(n)*LoMktVol", f"n={n}", max(n, 252))
        fb.add(f"f20_vscaled_ret_{n}", *F20, safe_div(roc_cache[n], vol_cache[20] * np.sqrt(n / 252.0)), "Ret(n)/(Vol20*sqrt(n/252))", f"n={n}", max(n, 20))
        fb.add(f"f20_reg_rel_str_{n}", *F20, rel_roc_cache[n] * (2.0 * mkt_bull_state - 1.0), "RelROC(n)*MktSign", f"n={n}", max(n, 200))
        fb.add(f"f20_mom_prank_252_{n}", *F20, pct_rank(roc_cache[n], 252), "PctRank(ROC(n),252)", f"n={n}", n + 252)
        fb.add(f"f20_adapt_rng_{n}", *F20, safe_div(tr, tr.rolling(n).median()), "TR/RollMed(TR,n)", f"n={n}", n)
        fb.add(f"f20_bull_bo_{n}", *F20, bo_dist_cache[20 if n not in bo_dist_cache else n] * mkt_bull_state, "BoDist*BullRegime", f"n={n}", max(n, 200))
        fb.add(f"f20_hivol_vz_{n}", *F20, vz_cache[20 if n not in vz_cache else n] * b_vol_hi, "VolZ*HiMktVol", f"n={n}", max(n, 252))
        fb.add(f"f20_lovol_vz_{n}", *F20, vz_cache[20 if n not in vz_cache else n] * (1.0 - b_vol_hi), "VolZ*LoMktVol", f"n={n}", max(n, 252))
        fb.add(f"f20_bull_vz_{n}", *F20, vz_cache[20 if n not in vz_cache else n] * mkt_bull_state, "VolZ*BullRegime", f"n={n}", max(n, 200))
        fb.add(f"f20_mom_stab_reg_{n}", *F20, safe_div(roc_cache[n], roc_cache[n].rolling(60).std() + 0.01) * mkt_bull_state, "MomSharpe*Bull", f"n={n}", max(n, 200))

    for n in [10, 20, 60, 120]:
        fb.add(f"f20_vol_prank_252_{n}", *F20, pct_rank(vol_cache[n], 252), "PctRank(RVol(n),252)", f"n={n}", n + 252)
        fb.add(f"f20_breadth_x_mom_{n}", *F20, roc_cache[n] * mkt["pct_above_sma_50"], "ROC(n)*PctAbove50", f"n={n}", max(n, 50))
        fb.add(f"f20_disp_x_rel_{n}", *F20, rel_roc_cache[n] * mkt["mkt_dispersion"], "RelROC(n)*MktDisp", f"n={n}", n)

    return fb.to_dataframe(), fb.registry
