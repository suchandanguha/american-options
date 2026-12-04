import marimo

__generated_with = "0.26.1"
app = marimo.App(width="medium")


@app.cell
def _():
    import time

    import altair as alt
    import marimo as mo
    import numpy as np
    import pandas as pd

    from american_options.coarse_lsm_heston import (
        coarse_lsm_surface,
        price_by_stopping,
        price_with_coarse_surface,
    )
    from american_options.heston import HestonModel, european_price
    from american_options.papers.aitsahlia_goswami_guha_2008 import (
        CONFIGS,
        METHOD_COLUMNS,
        SUMMARY_TABLES,
        SV_TABLES,
    )

    return (
        CONFIGS,
        HestonModel,
        METHOD_COLUMNS,
        SUMMARY_TABLES,
        SV_TABLES,
        alt,
        coarse_lsm_surface,
        european_price,
        mo,
        np,
        pd,
        price_by_stopping,
        price_with_coarse_surface,
        time,
    )


@app.cell
def _(mo):
    mo.md(r"""
    # American calls under Heston: coarse LSM surface + decomposition formula

    Reproduces **Tables 2–7** and the exercise-surface figures of AitSahlia, Goswami &
    Guha (2008), *American option pricing under stochastic volatility: an efficient
    numerical approach*, Computational Management Science,
    [doi:10.1007/s10287-008-0082-3](https://doi.org/10.1007/s10287-008-0082-3).

    **Model** (Heston 1993): $dS = (r-q)S\,dt + \sqrt{V}S\,dW_1$,
    $dV = \kappa(\theta - V)dt + \sigma_v\sqrt{V}\,dW_2$, with $\rho = 0$.

    **Method.**

    1. Simulate a few thousand paths over 5–25 dates from spread-out starting prices and
       variances, and run Longstaff–Schwartz with the basis
       $1, L_0(S/K), L_1(S/K), L_0(SV/(K\theta))$.
    2. Split the variance range $[0, 0.7]$ into 10 classes. At each date, the boundary of a
       class is the lowest exercised price.
    3. Fit $\ln b(v, t) \approx b_0(t) + b_1(t)\,v$ across the classes.
    4. Price with the Chiarella–Ziogas (2005) decomposition:

    $$
    C(S, v_0) = C_E(S, v_0) + \int_0^T \Big[ qS e^{-qs} P_1(s) - rK e^{-rs} P_2(s) \Big] ds
    $$

    where $P_j(s)$ is the probability, under the stock ($j=1$) or risk-neutral ($j=2$)
    measure, that $\ln S_s - b_1(s) V_s > b_0(s)$. Both come from Fourier inversion of
    Heston's affine transform.

    The benchmark ("LSM") is a large LSM run whose class boundaries then stop a fresh set
    of paths; it is a tight lower bound on the true price.
    """)
    return


@app.cell
def _(SV_TABLES, mo):
    table_picker = mo.ui.dropdown(
        options={f"{t.name}: θ = {t.theta}, v₀ = {t.v0}": t for t in SV_TABLES},
        value=f"{SV_TABLES[1].name}: θ = {SV_TABLES[1].theta}, v₀ = {SV_TABLES[1].v0}",
        label="Paper table",
    )
    seed = mo.ui.number(value=2008, start=0, stop=10**9, label="Random seed")
    rule = mo.ui.dropdown(["trapezoid", "simpson"], value="trapezoid", label="Time integral")
    mo.hstack([table_picker, seed, rule], justify="start")
    return rule, seed, table_picker


@app.cell
def _(HestonModel, table_picker):
    table = table_picker.value
    model = HestonModel(table.kappa, table.theta, table.sigma_v, table.rho, table.r, table.q)
    return model, table


@app.cell
def _(mo):
    mo.md(r"""
    ## The exercise surface (Figures 1 and 2)

    The fitted boundary $b(v, t) = e^{b_0(t) + b_1(t) v}$ for a few variance levels.
    More paths and dates give a smoother surface; the price is not very sensitive to its
    roughness.
    """)
    return


@app.cell
def _(mo):
    surface_maturity = mo.ui.dropdown(
        {"0.2": 0.2, "0.6": 0.6, "1.0": 1.0}, value="1.0", label="Maturity T"
    )
    surface_configs = mo.ui.multiselect(
        ["1k5", "10k5", "10k10", "50k10", "100k5", "100k10", "100k25"],
        value=["1k5", "10k10", "100k25"],
        label="Coarse runs",
    )
    mo.hstack([surface_maturity, surface_configs], justify="start")
    return surface_configs, surface_maturity


@app.cell
def _(
    CONFIGS,
    alt,
    coarse_lsm_surface,
    model,
    np,
    pd,
    seed,
    surface_configs,
    surface_maturity,
    table,
):
    _rng = np.random.default_rng(seed.value)
    _levels = {"v = θ/2": table.theta / 2, "v = θ": table.theta, "v = 2θ": 2 * table.theta}
    _frames = []
    for _label in surface_configs.value:
        _sf = coarse_lsm_surface(model, 100, surface_maturity.value, *CONFIGS[_label], _rng)
        _b = _sf.boundary(list(_levels.values()))
        for _k, _name in enumerate(_levels):
            _frames.append(
                pd.DataFrame(
                    {"t": _sf.times, "boundary": _b[:, _k], "variance": _name, "run": _label}
                )
            )
    _data = pd.concat(_frames).replace([np.inf, -np.inf], np.nan).dropna()
    (
        alt.Chart(_data)
        .mark_line(point=True)
        .encode(
            x=alt.X("t:Q", title="Time t (years)"),
            y=alt.Y("boundary:Q", title="Exercise boundary b(v, t)", scale=alt.Scale(zero=False)),
            color=alt.Color("variance:N", title=None, legend=alt.Legend(orient="top")),
        )
        .properties(width=170, height=220)
        .facet(column=alt.Column("run:N", title=None, sort=list(surface_configs.value)))
        .properties(title=f"{table.name} parameters, T = {surface_maturity.value}")
    )
    return


@app.cell
def _(mo):
    mo.md(r"""
    ## Reproducing the price table

    For every maturity and `MkN` column, one surface is estimated from $M \times 1000$
    paths and $N$ dates and reused for all five spot prices. This takes a few seconds.
    """)
    return


@app.cell
def _(
    CONFIGS,
    METHOD_COLUMNS,
    coarse_lsm_surface,
    model,
    np,
    pd,
    price_with_coarse_surface,
    rule,
    seed,
    table,
    time,
):
    published = pd.DataFrame(table.rows, columns=table.columns)
    _rng = np.random.default_rng(seed.value)
    _blocks, _timings = [], []
    for _maturity in sorted(published["T"].unique(), reverse=True):
        _rows = published[published["T"] == _maturity]
        _block = _rows[["T", "S0", "LSM", "CI_low", "CI_high"]].copy()
        for _label in METHOD_COLUMNS:
            _start = time.perf_counter()
            _sf = coarse_lsm_surface(model, 100, _maturity, *CONFIGS[_label], _rng)
            _block[_label] = price_with_coarse_surface(
                model, _rows["S0"], table.v0, 100, _sf, rule.value
            )
            _timings.append({"config": _label, "seconds": time.perf_counter() - _start})
        _blocks.append(_block)
    reproduced = pd.concat(_blocks, ignore_index=True)
    timings = pd.DataFrame(_timings).groupby("config", sort=False)["seconds"].mean()
    return published, reproduced, timings


@app.cell
def _(mo, published, reproduced, table):
    mo.vstack(
        [
            mo.md(f"**{table.name} — this implementation** (depends on the seed)"),
            mo.ui.table(reproduced.round(3), selection=None, pagination=False),
            mo.md(f"**{table.name} — as published**"),
            mo.ui.table(published.round(3), selection=None, pagination=False),
        ]
    )
    return


@app.cell
def _(METHOD_COLUMNS, pd):
    def ci_summary(prices: pd.DataFrame, timings: pd.Series | None = None) -> pd.DataFrame:
        """Distance of each price from the benchmark 95% CI, as in Tables 5–7."""
        cols = list(METHOD_COLUMNS)
        below = prices["CI_low"].to_numpy()[:, None] - prices[cols].to_numpy()
        above = prices[cols].to_numpy() - prices["CI_high"].to_numpy()[:, None]
        miss = pd.DataFrame(
            (below.clip(min=0) + above.clip(min=0)), columns=cols, index=prices.index
        )
        rows = {
            "Max distance from CI of LSM": miss.max(),
            "Average distance from CI of LSM": miss.mean(),
            "Percentage in CI of LSM": (miss == 0).mean() * 100,
        }
        if timings is not None:
            rows["Average computation time (s)"] = timings[cols]
        return pd.DataFrame(rows).T.round(3)

    return (ci_summary,)


@app.cell
def _(SUMMARY_TABLES, ci_summary, mo, pd, reproduced, table, timings):
    _published = next(t for t in SUMMARY_TABLES if t.theta == table.theta)
    mo.vstack(
        [
            mo.md(f"## Accuracy against the LSM benchmark ({_published.name})"),
            mo.md("**This implementation** (computation time per maturity, on this machine)"),
            ci_summary(reproduced, timings),
            mo.md("**Published** (2008, Pentium M 1.6 GHz)"),
            pd.DataFrame(_published.rows, index=list(_published.columns)).T,
        ]
    )
    return


@app.cell
def _(mo):
    mo.md(r"""
    ## Recomputing a benchmark price

    The paper's benchmark used a 1 000 000-path LSM surface with dates every 0.01 years,
    then 10 000 000 fresh paths. A scaled-down version for one row is below.
    """)
    return


@app.cell
def _(mo, table):
    bench_row = mo.ui.dropdown(
        {f"T = {r[0]}, S0 = {r[1]}": r for r in table.rows},
        value=f"T = {table.rows[-3][0]}, S0 = {table.rows[-3][1]}",
        label="Row",
    )
    bench_paths = mo.ui.dropdown(
        {"200k LSM / 400k stopped": (200_000, 400_000), "1M / 2M (slower)": (1_000_000, 2_000_000)},
        value="200k LSM / 400k stopped",
        label="Size",
    )
    bench_go = mo.ui.run_button(label="Run benchmark")
    mo.hstack([bench_row, bench_paths, bench_go], justify="start")
    return bench_go, bench_paths, bench_row


@app.cell
def _(
    bench_go,
    bench_paths,
    bench_row,
    coarse_lsm_surface,
    european_price,
    mo,
    model,
    np,
    price_by_stopping,
    seed,
    table,
):
    mo.stop(not bench_go.value, mo.md("_Press **Run benchmark** to start._"))
    _maturity, _spot = bench_row.value[0], bench_row.value[1]
    _n_lsm, _n_stop = bench_paths.value
    _rng = np.random.default_rng(seed.value + 1)
    _steps = max(5, round(_maturity / 0.01))
    _sf = coarse_lsm_surface(model, 100, _maturity, _n_lsm, _steps, _rng)
    _res = price_by_stopping(model, _spot, table.v0, 100, _sf, _n_stop, _rng)
    _low, _high = _res.confidence_interval
    mo.md(
        f"""
        | | Price | 95% CI |
        |---|---|---|
        | Recomputed benchmark | {_res.price:.3f} | {_low:.3f}–{_high:.3f} |
        | Published LSM | {bench_row.value[2]:.3f} | {bench_row.value[3]:.3f}–{bench_row.value[4]:.3f} |
        | European price | {european_price(model, _spot, 100, table.v0, _maturity):.3f} | |
        """
    )
    return


@app.cell
def _(mo):
    mo.md(r"""
    ## Notes on reproducing the paper

    - **Starting variance.** The paper does not state $v_0$. Tables 2 and 4 match
      $v_0 = \theta$, but Table 3 ($\theta = 0.09$) only matches $v_0 = 0.04$, the value in
      the original code: with $v_0 = \theta$ its European prices would exceed the published
      American prices.
    - **Parameters in the text.** Section 4.2 says $\kappa = 1$ and $T = 0.25$; the table
      captions and the original code use $\kappa = 4$ and $T \in \{0.2, \dots, 1\}$, which
      reproduce the numbers.
    - **Time integral.** The paper says Simpson's rule; the original code used the
      trapezoidal rule (the default here). Both are available above.
    - **Typo.** Table 4, $T = 0.4$, $S_0 = 90$: the LSM price is printed as 7.1375 but its
      own confidence interval is 6.069–6.13.
    - Exact digits differ from the paper because the random numbers differ.
    """)
    return


if __name__ == "__main__":
    app.run()
