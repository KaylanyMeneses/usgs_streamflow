"""Exploratory-analysis tables for the article (LaTeX), from the shared ``serie``.

- ``autocorrelation_table``: per-station correlation between y(t) and y(t+h), h = 1, 7, 30, with and
  without the station's weekly median profile (median and quartiles over stations, training block).
- ``tail_table``: share of visible training days with |y| > k (and above / below the mean) against
  the Gaussian share, k = 2..5.
- ``spike_table``: how often a real training day already jumps or departs from its two neighbours
  as much as an injected one-day spike (justifies the +3 and +5 spikes).
- ``hidden_table``: y on hidden days against visible unlabeled days, per block, with the
  Kolmogorov-Smirnov distance (are the hidden days representative?).

Reads only; writes ``tab_autocorrelacao.tex``, ``tab_cauda.tex``, ``tab_picos.tex`` and
``tab_escondidos.tex`` to ``data/exports/<name>/figuras_artigo/``.
"""

import pandas as pd
from scipy.stats import norm

from . import article_figures as af
from . import exploration as ex

LAGS = (1, 7, 30)
THRESHOLDS = (2, 3, 4, 5)
HEADER = "% Gerado por src/article_eda.py (notebook 19). Não edite à mão."


def _fmt(value: float, digits: int) -> str:
    return af._num(value, digits).replace("-", "$-$")


def _median_iqr(values: pd.Series) -> str:
    q1, med, q3 = values.quantile([0.25, 0.5, 0.75])
    return f"{_fmt(med, 2)} [{_fmt(q1, 2)}; {_fmt(q3, 2)}]"


# ---------------------------------------------------------------- autocorrelation

def autocorrelation_table(serie: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Median, Q1 and Q3 over stations of the autocorrelation at each lag, with and without season;
    also returns the per-station tables (raw and without season)."""
    raw = ex.autocorrelation(serie, lags=LAGS)
    des = ex.autocorrelation(serie, lags=LAGS, deseasonalize=True)
    rows = {}
    for h in LAGS:
        for name, table in (("y", raw), ("y sem sazonalidade", des)):
            q = table[f"lag_{h}"].quantile([0.25, 0.5, 0.75])
            rows[(h, name)] = {"q1": q[0.25], "mediana": q[0.5], "q3": q[0.75]}
    return pd.DataFrame(rows).T.rename_axis(["h", "serie"]), raw, des


def autocorrelation_latex(raw: pd.DataFrame, des: pd.DataFrame) -> str:
    lines = [HEADER, r"\begin{table}[!htbp]",
             r"\caption{Autocorrelação de $y$ por estação, no treino: correlação entre a vazão de um "
             r"dia, $y(t)$, e a de $h$ dias depois, $y(t+h)$, na mesma estação. Mediana entre as 200 "
             r"estações, com o 1º e o 3º quartis entre colchetes. Sem sazonalidade: $y$ menos a mediana "
             r"da sua semana do ano na estação. 1 indica que $y(t+h)$ é determinado por $y(t)$; 0, que "
             r"não há relação.}",
             r"\label{tab:eda_autocorr}", r"\centering", r"\footnotesize", r"\setlength{\tabcolsep}{4pt}",
             r"\begin{tabular}{lcc}", r"\toprule",
             r"Horizonte & $y$ & $y$ sem sazonalidade \\", r"\midrule"]
    for h in LAGS:
        unit = "dia" if h == 1 else "dias"
        lines.append(rf"$h={h}$ {unit} & {_median_iqr(raw[f'lag_{h}'])} & {_median_iqr(des[f'lag_{h}'])} \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------- tails

def tail_table(serie: pd.DataFrame) -> pd.DataFrame:
    """Share (%) of visible training days with |y| > k, above and below the mean, and the Gaussian
    share of the same event."""
    y = serie.loc[(serie["split"] == "treino") & (serie["visivel"] == 1), "y"]
    rows = {}
    for k in THRESHOLDS:
        total = 100 * (y.abs() > k).mean()
        gauss = 100 * 2 * norm.sf(k)
        rows[k] = {"total": total, "acima": 100 * (y > k).mean(), "abaixo": 100 * (y < -k).mean(),
                   "gaussiana": gauss, "vezes_a_gaussiana": total / gauss}
    return pd.DataFrame(rows).T.rename_axis("k")


def _pct(value: float) -> str:
    """Two significant decimals for small shares, so 0,0063 and 0,0001 stay visible."""
    digits = 2 if value >= 0.1 else 3 if value >= 0.01 else 4
    return _fmt(value, digits)


def tail_latex(table: pd.DataFrame) -> str:
    lines = [HEADER, r"\begin{table}[!htbp]",
             r"\caption{Frequência de valores extremos de $y$ nos dias visíveis do treino, comparada com "
             r"a da Gaussiana. Como $y$ é padronizado por estação, $|y|>k$ é um dia a mais de $k$ "
             r"desvios-padrão da média da sua estação; acima são cheias, abaixo são vazões baixas.}",
             r"\label{tab:eda_cauda}", r"\centering", r"\footnotesize", r"\setlength{\tabcolsep}{4pt}",
             r"\begin{tabular}{lccccc}", r"\toprule",
             r" & \multicolumn{3}{c}{Observado (\%)} & & \\", r"\cmidrule(lr){2-4}",
             r"Dias com & total & acima & abaixo & Gaussiana (\%) & Razão \\", r"\midrule"]
    for k, r in table.iterrows():
        ratio = af._num(r["vezes_a_gaussiana"], 1 if r["vezes_a_gaussiana"] < 10 else 0)
        lines.append(rf"$|y|>{int(k)}$ & {_pct(r['total'])} & {_pct(r['acima'])} & {_pct(r['abaixo'])} & "
                     rf"{_pct(r['gaussiana'])} & {ratio} \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------- synthetic spikes

SPIKE_THRESHOLDS = (1, 2, 3, 5)


def spike_table(serie: pd.DataFrame) -> pd.DataFrame:
    """How often a real training day already looks like an injected one-day spike.

    For each visible training day with visible neighbours on both sides: the jump from the previous
    day, y(t) - y(t-1), and the departure from its two neighbours, y(t) - [y(t-1) + y(t+1)] / 2.
    A synthetic spike of +A raises both by A. Shares (%) of days above each threshold, upward
    (as the synthetic spikes) and in absolute value."""
    d = serie[serie["split"] == "treino"].sort_values(["sensor_id", "t"])
    y = d["y"].where(d["visivel"] == 1)
    by = y.groupby(d["sensor_id"], observed=True)
    prev, nxt = by.shift(1), by.shift(-1)
    ok = y.notna() & prev.notna() & nxt.notna()
    jump = (y - prev)[ok]
    departure = (y - (prev + nxt) / 2)[ok]
    rows = {}
    for k in SPIKE_THRESHOLDS:
        rows[k] = {"salto_acima": 100 * (jump > k).mean(), "salto_abs": 100 * (jump.abs() > k).mean(),
                   "desvio_acima": 100 * (departure > k).mean(),
                   "desvio_abs": 100 * (departure.abs() > k).mean()}
    table = pd.DataFrame(rows).T.rename_axis("k")
    table.attrs["dias"] = int(ok.sum())
    table.attrs["mediana_desvio_abs"] = float(departure.abs().median())
    table.attrs["p99_desvio_abs"] = float(departure.abs().quantile(0.99))
    return table


def spike_latex(table: pd.DataFrame) -> str:
    med = af._num(table.attrs["mediana_desvio_abs"], 3)
    p99 = af._num(table.attrs["p99_desvio_abs"], 2)
    lines = [HEADER, r"\begin{table}[!htbp]",
             r"\caption{Com que frequência um dia real do treino já se parece com um pico sintético. "
             r"Salto: $y(t)-y(t-1)$. Desvio dos vizinhos: $y(t)-\tfrac12[y(t-1)+y(t+1)]$, que um pico "
             r"de $+A$ inserido no dia $t$ aumenta exatamente em $A$. Porcentagem dos "
             + af._num(table.attrs["dias"]) + r" dias visíveis com os dois vizinhos visíveis. O desvio "
             r"típico é pequeno: mediana de " + med + r" e quantil 99\% de " + p99 + r" em $|\cdot|$.}",
             r"\label{tab:eda_picos}", r"\centering", r"\footnotesize", r"\setlength{\tabcolsep}{4pt}",
             r"\begin{tabular}{lcccc}", r"\toprule",
             r" & \multicolumn{2}{c}{Salto (\%)} & \multicolumn{2}{c}{Desvio dos vizinhos (\%)} \\",
             r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}",
             r"Maior que & para cima & $|\cdot|$ & para cima & $|\cdot|$ \\", r"\midrule"]
    for k, r in table.iterrows():
        lines.append(rf"${int(k)}$ & {_pct(r['salto_acima'])} & {_pct(r['salto_abs'])} & "
                     rf"{_pct(r['desvio_acima'])} & {_pct(r['desvio_abs'])} \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------- hidden days

QUANTILES = (0.05, 0.25, 0.5, 0.75, 0.95)


def hidden_table(serie: pd.DataFrame) -> pd.DataFrame:
    """Per block outside training: distribution of y on hidden days against visible days without a
    problem label (the pool the hidden days were drawn from), and the Kolmogorov-Smirnov distance
    between the two (largest gap between their cumulative distributions; 0 = identical)."""
    from scipy.stats import ks_2samp

    rows = {}
    for split in ("validacao", "calibracao", "teste"):
        b = serie[serie["split"] == split]
        groups = {"escondidos": b.loc[b["escondido_aval"] == 1, "y"],
                  "visíveis normais": b.loc[(b["visivel"] == 1) & (b["anomalia"] == 0), "y"]}
        ks = ks_2samp(groups["escondidos"], groups["visíveis normais"]).statistic
        for name, y in groups.items():
            q = y.quantile(list(QUANTILES))
            rows[(split, name)] = {"dias": len(y), "media": y.mean(), "desvio": y.std(),
                                   **{f"p{int(100 * p)}": q[p] for p in QUANTILES}, "ks": ks}
    return pd.DataFrame(rows).T.rename_axis(["bloco", "grupo"])


def hidden_latex(table: pd.DataFrame) -> str:
    names = {"validacao": "Validação", "calibracao": "Calibração", "teste": "Teste"}
    lines = [HEADER, r"\begin{table*}[!htbp]",
             r"\caption{Os dias escondidos são representativos? Distribuição de $y$ nos dias escondidos "
             r"e nos dias visíveis sem rótulo de problema (o conjunto de onde foram sorteados), em cada "
             r"bloco. P5 a P95: quantis. KS: distância de Kolmogorov--Smirnov entre as duas "
             r"distribuições, a maior diferença entre as suas funções acumuladas (0 = idênticas).}",
             r"\label{tab:eda_escondidos}", r"\centering", r"\footnotesize", r"\setlength{\tabcolsep}{4pt}",
             r"\begin{tabular}{llrrrrrrrrr}", r"\toprule",
             r"Bloco & Dias & $n$ & Média & Desvio & P5 & P25 & Mediana & P75 & P95 & KS \\", r"\midrule"]
    for split in ("validacao", "calibracao", "teste"):
        for i, group in enumerate(("escondidos", "visíveis normais")):
            r = table.loc[(split, group)]
            first = names[split] if i == 0 else ""
            ks = af._num(r["ks"], 3) if i == 0 else ""
            values = " & ".join(_fmt(r[c], 2) for c in ("media", "desvio", "p5", "p25", "p50", "p75", "p95"))
            lines.append(rf"{first} & {group} & {af._num(r['dias'])} & {values} & {ks} \\")
        if split != "teste":
            lines.append(r"\addlinespace")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table*}"]
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------- all

def build_all(name: str) -> dict:
    """Compute every table and write them as LaTeX."""
    serie, _ = ex.load(name)
    folder = af.output_dir(name)
    summary, raw, des = autocorrelation_table(serie)
    tails = tail_table(serie)
    spikes = spike_table(serie)
    hidden = hidden_table(serie)
    outputs = {"tab_autocorrelacao.tex": autocorrelation_latex(raw, des), "tab_cauda.tex": tail_latex(tails),
               "tab_picos.tex": spike_latex(spikes), "tab_escondidos.tex": hidden_latex(hidden)}
    for file, text in outputs.items():
        (folder / file).write_text(text, encoding="utf-8")
    return {"pasta": folder, "autocorrelacao": summary, "cauda": tails, "picos": spikes,
            "escondidos": hidden}


__all__ = ["autocorrelation_table", "build_all", "hidden_table", "spike_table", "tail_table"]
