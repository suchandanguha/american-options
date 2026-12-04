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

    from american_options import (
        coarse_lsm_boundary,
        crr_american,
        from_canonical,
        price_with_coarse_boundary,
    )
    from american_options.papers.aitsahlia_goswami_guha_2008 import (
        CONFIGS,
        METHOD_COLUMNS,
        TABLE_1,
    )

    return (
        CONFIGS,
        METHOD_COLUMNS,
        TABLE_1,
        alt,
        coarse_lsm_boundary,
        crr_american,
        from_canonical,
        mo,
        np,
        pd,
        price_with_coarse_boundary,
        time,
    )


@app.cell
def _(mo):
    mo.md(r"""
    # Coarse LSM boundary + decomposition formula: constant volatility test

    Reproduces **Table 1** of AitSahlia, Goswami & Guha (2008),
    *American option pricing under stochastic volatility: an efficient numerical approach*,
    Computational Management Science,
    [doi:10.1007/s10287-008-0082-3](https://doi.org/10.1007/s10287-008-0082-3).

    The method prices an American put in two steps:

    1. **Coarse boundary.** Run least-squares Monte Carlo (Longstaff & Schwartz 2001)
       with very few paths and exercise dates, with paths starting from a spread of
       prices. At each date the boundary $B(t_i)$ is the highest price at which the
       regression rule exercises. At maturity $B(T) = K\min(1, r/q)$.
    2. **Decomposition formula.** Plug the boundary into the early-exercise-premium
       representation (Kim 1990):

    $$
    P(S) = p_E(S) + \int_0^T \Big[ rK e^{-rs} N\big(-d_2(S, B(s), s)\big) - qS e^{-qs} N\big(-d_1(S, B(s), s)\big) \Big]\, ds
    $$

    The price is not very sensitive to errors in the boundary (AitSahlia & Lai 1999), so
    a rough boundary is enough. Under constant volatility accurate benchmarks exist:
    BM and SA from AitSahlia & Lai (1999), with $\sigma = 0.4$, $\rho = r/\sigma^2 = 1.22$
    and canonical times $s = -\sigma^2 T$.
    """)
    return


@app.cell
def _(mo):
    seed = mo.ui.number(value=2008, start=0, stop=10**9, label="Random seed")
    seed
    return (seed,)


@app.cell
def _(mo):
    mo.md(r"""
    ## The coarse boundary

    Coarse LSM boundaries of different sizes, against the boundary read off a 4000-step
    binomial tree (Cox, Ross & Rubinstein 1979).
    """)
    return


@app.cell
def _(TABLE_1, mo):
    maturity_picker = mo.ui.dropdown(
        options={f"s = {s}": s for s in TABLE_1.canonical_s},
        value=f"s = {TABLE_1.canonical_s[-1]}",
        label="Canonical time",
    )
    configs_picker = mo.ui.multiselect(
        options=["1k5", "10k5", "10k10", "100k25"],
        value=["1k5", "10k10", "100k25"],
        label="Coarse LSM runs",
    )
    mo.hstack([maturity_picker, configs_picker], justify="start")
    return configs_picker, maturity_picker


@app.cell
def _(
    CONFIGS,
    TABLE_1,
    alt,
    coarse_lsm_boundary,
    configs_picker,
    crr_american,
    from_canonical,
    maturity_picker,
    np,
    pd,
    seed,
):
    _t = TABLE_1
    _r, _maturity = from_canonical(_t.rho, maturity_picker.value, _t.sigma)
    _tree = crr_american(100.0, _t.strike, _r, 0.0, _t.sigma, _maturity, 4000)
    _frames = [
        pd.DataFrame({"t": _tree.times, "boundary": _tree.boundary, "source": "Binomial tree"})
    ]
    _rng = np.random.default_rng(seed.value)
    for _label in configs_picker.value:
        _n_paths, _n_steps = CONFIGS[_label]
        _b = coarse_lsm_boundary(_t.strike, _r, 0.0, _t.sigma, _maturity, _n_paths, _n_steps, _rng)
        _frames.append(
            pd.DataFrame({"t": _b.times, "boundary": _b.values, "source": f"Coarse LSM {_label}"})
        )
    _data = pd.concat(_frames).dropna()

    _tree_line = (
        alt.Chart(_data[_data["source"] == "Binomial tree"])
        .mark_line(color="black", strokeDash=[4, 3])
        .encode(x="t:Q", y="boundary:Q")
    )
    _coarse = (
        alt.Chart(_data[_data["source"] != "Binomial tree"])
        .mark_line(point=True)
        .encode(
            x=alt.X("t:Q", title="Time t (years)"),
            y=alt.Y("boundary:Q", title="Exercise boundary B(t)", scale=alt.Scale(zero=False)),
            color=alt.Color("source:N", title=None),
        )
    )
    (_tree_line + _coarse).properties(
        title=f"r = {_r:.4f}, T = {_maturity:.3f}, σ = {_t.sigma} (dashed: binomial tree)",
        width=600,
        height=320,
    )
    return


@app.cell
def _(mo):
    mo.md(r"""
    ## Reproducing Table 1

    Each column `MkN` uses a boundary from $M \times 1000$ paths and $N$ time steps. One
    boundary is built per maturity and column and reused for every spot price.
    """)
    return


@app.cell
def _(
    CONFIGS,
    METHOD_COLUMNS,
    TABLE_1,
    coarse_lsm_boundary,
    from_canonical,
    np,
    pd,
    price_with_coarse_boundary,
    seed,
    time,
):
    published = pd.DataFrame(TABLE_1.rows, columns=TABLE_1.columns)
    _rng = np.random.default_rng(seed.value)
    _blocks, _timings = [], []
    for _s in TABLE_1.canonical_s:
        _r, _maturity = from_canonical(TABLE_1.rho, _s, TABLE_1.sigma)
        _rows = published[published["T"] == round(_maturity, 3)]
        _block = _rows[["T", "S0", "BM", "SA"]].copy()
        for _label in METHOD_COLUMNS:
            _start = time.perf_counter()
            _b = coarse_lsm_boundary(
                TABLE_1.strike, _r, 0.0, TABLE_1.sigma, _maturity, *CONFIGS[_label], _rng
            )
            _block[_label] = price_with_coarse_boundary(
                _rows["S0"], TABLE_1.strike, _r, 0.0, TABLE_1.sigma, _b
            )
            _timings.append({"config": _label, "seconds": time.perf_counter() - _start})
        _blocks.append(_block)
    reproduced = pd.concat(_blocks, ignore_index=True)
    timings = pd.DataFrame(_timings).groupby("config", sort=False)["seconds"].sum()
    return published, reproduced, timings


@app.cell
def _(mo, published, reproduced):
    mo.vstack(
        [
            mo.md("**This implementation** (depends on the seed)"),
            mo.ui.table(reproduced.round(3), selection=None, pagination=False),
            mo.md("**As published**"),
            mo.ui.table(published.round(3), selection=None, pagination=False),
        ]
    )
    return


@app.cell
def _(METHOD_COLUMNS, pd):
    def deviation_summary(prices: pd.DataFrame) -> pd.DataFrame:
        """Maximum and average absolute deviation from BM and SA per column."""
        rows = {}
        for ref in ("BM", "SA"):
            dev = prices[list(METHOD_COLUMNS)].sub(prices[ref], axis=0).abs()
            rows[f"Max deviation from {ref}"] = dev.max()
            rows[f"Average deviation from {ref}"] = dev.mean()
        return pd.DataFrame(rows).T.round(3)

    return (deviation_summary,)


@app.cell
def _(deviation_summary, mo, published, reproduced, timings):
    mo.vstack(
        [
            mo.md("## Accuracy against the benchmarks"),
            mo.hstack(
                [
                    mo.vstack([mo.md("**This implementation**"), deviation_summary(reproduced)]),
                    mo.vstack([mo.md("**Published**"), deviation_summary(published)]),
                ],
                justify="start",
                gap=2,
            ),
            mo.md("**Seconds to build the boundaries and price all spots, per column**"),
            timings.round(3).to_frame().T,
        ]
    )
    return


@app.cell
def _(mo):
    mo.md(r"""
    ## Notes

    - Exact digits differ from the paper because the random numbers differ; the size of
      the errors, and how they shrink with more paths and steps, is what to compare.
    - With 1 000 paths the boundary is noisy, and deep in-the-money prices can fall
      slightly below the intrinsic value (as in the published 1k5 column).
    """)
    return


if __name__ == "__main__":
    app.run()
