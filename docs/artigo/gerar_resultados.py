"""Writes docs/artigo/resultados.md from the saved files of the case study (no model is run).

Sources: data/exports/<base>.parquet and _stats.csv (data), caso_unico/<modelo>/ (config.json,
referencia.json, busca.csv, teste_*.csv, picos*, fator_projecao.json, projecao_teste.parquet),
data/usgs/processed/catalog_stations.csv (station name) and notebooks/11 (search space of Model 3).
Hardware and package versions are read from the machine that runs this script.

    python docs/artigo/gerar_resultados.py
"""

import ast
import importlib.metadata as md
import inspect
import json
import os
import platform
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

RAIZ = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(RAIZ))
import src.caso_unico as cu                      # noqa: E402
from src.config import EXPORT_ROOT               # noqa: E402
from src.forecast import climatology_forecast    # noqa: E402

MODELOS = {"modelo1_gp": "M1 GP Student‑t", "modelo2_rgp": "M2 RGP‑t", "modelo3_gplvm": "M3 GPLVM"}
HIPER = {"modelo1_gp": ["nu", "M", "curto"], "modelo2_rgp": ["nu", "lags", "M"], "modelo3_gplvm": ["Q", "M", "W", "nu"]}
NOME_BLOCO = {"treino": "treino", "validacao": "validação", "calibracao": "calibração", "teste": "teste"}


def num(x, d=3):
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return "—"
    if isinstance(x, (bool, np.bool_)):
        return "sim" if x else "não"
    if isinstance(x, (int, np.integer)):
        return f"{int(x):,}".replace(",", ".")
    return f"{x:.{d}f}".replace(".", ",")


def pct(x, d=1):
    return num(100 * x, d) + "%"


def tabela(df: pd.DataFrame) -> str:
    cab = "| " + " | ".join(map(str, df.columns)) + " |"
    sep = "|" + "|".join("---" for _ in df.columns) + "|"
    return "\n".join([cab, sep] + ["| " + " | ".join(map(str, r)) + " |" for r in df.itertuples(index=False)])


def ler(m, arq, **kw):
    return pd.read_csv(cu.PASTA / m / arq, **kw)


def hp(v):
    """A hyperparameter value: sim/não, whole numbers without decimals."""
    if isinstance(v, (bool, np.bool_)):
        return "sim" if v else "não"
    if isinstance(v, (float, np.floating)) and float(v).is_integer():
        return num(int(v))
    return num(v)


def hiper_txt(h):
    return ", ".join(f"{k} = {hp(v)}" for k, v in h.items())


# ---------------------------------------------------------------- read
serie_est, stats, alvos = cu.carregar()
cfg = {m: json.loads((cu.PASTA / m / "config.json").read_text(encoding="utf-8")) for m in MODELOS}
ref = {m: json.loads((cu.PASTA / m / "referencia.json").read_text(encoding="utf-8")) for m in MODELOS}
busca = {m: ler(m, "busca.csv") for m in MODELOS}
cat = pd.read_csv(RAIZ / "data/usgs/processed/catalog_stations.csv")
est = cat[cat["monitoring_location_id"] == cu.ESTACAO].iloc[0]
mu, sd = stats.loc[cu.ESTACAO, "mean"], stats.loc[cu.ESTACAO, "std"]
z = np.log1p(serie_est["y_bruto"])
assert np.allclose(((z - mu) / sd).dropna(), serie_est["y"].dropna())      # the transformation below is the one in the data
L = []
w = L.append

w("# Resultados do estudo de caso numa estação\n")
w(f"Gerado por `docs/artigo/gerar_resultados.py` a partir dos arquivos gravados em `data/exports/{cu.NOME}/caso_unico/` "
  "e da base comum; nenhum modelo foi rodado. Valores na escala de `y`, salvo indicação. Protocolo e decisões em `docs/caso_unico.md`.\n")

# ---------------------------------------------------------------- 1. data
w("## 1. Dados\n")
w(f"- **Estação:** `{cu.ESTACAO}`, {est['monitoring_location_name']} ({est['county_name']}, {est['state_name']}); "
  f"área de drenagem {num(float(est['drainage_area']), 1)} mi².")
w("- **Variável:** vazão média diária (USGS, parâmetro 00060, estatística 00003), em ft³/s.")
w(f"- **Período:** {serie_est['data'].min():%d/%m/%Y} a {serie_est['data'].max():%d/%m/%Y} ({num(len(serie_est))} dias).")
w(f"- **Transformação:** y = (log(1 + Q) − μ) / σ, com μ = {num(mu, 4)} e σ = {num(sd, 4)} (média e desvio de log(1 + Q) "
  "nos dias visíveis do treino). As métricas em ft³/s desfazem essa transformação.")
w("- **Rótulos:** dia com qualificador USGS de problema de medição (gelo, equipamento, remanso, manutenção, cheia); "
  "esses dias não entram nas métricas de reconstrução e de forecast.\n")
linhas = []
for b, g in serie_est.groupby("split", sort=False):
    tipos = g.loc[g["anomalia"] == 1, "qualificador"].value_counts()
    linhas.append({"bloco": NOME_BLOCO[b], "início": f"{g['data'].min():%d/%m/%Y}", "fim": f"{g['data'].max():%d/%m/%Y}",
                   "dias": num(len(g)), "observados": num(int(g["observado"].sum())), "visíveis": num(int(g["visivel"].sum())),
                   "escondidos": num(int(g["escondido_aval"].sum())), "rotulados": num(int(g["anomalia"].sum())),
                   "tipos de rótulo": ", ".join(f"`{k}` ({v})" for k, v in tipos.items()) or "—"})
w(tabela(pd.DataFrame(linhas)) + "\n")

# ---------------------------------------------------------------- 2. protocol
from src import model1_gp                         # noqa: E402  (only for the default of ctx_years)
ctx = inspect.signature(model1_gp.run_forecast).parameters["ctx_years"].default
c0 = cfg["modelo1_gp"]
orig = alvos.groupby("split")["origem"].nunique()
w("## 2. Protocolo\n")
w(f"- **Semente:** {c0['semente']} (ajuste, amostras preditivas, picos e BoTorch).")
w(f"- **Contexto do M1 (`ctx_years`):** {num(ctx, 1)} anos antes do bloco ou da origem.")
w(f"- **Forecast:** origens a cada {c0['forecast']['origin_step']} dias em cada bloco, h = 1 a {max(c0['forecast']['horizons'])}; "
  f"horizontes oficiais {', '.join(map(str, c0['h_oficiais']))}. Origens: validação {orig['validacao']}, "
  f"calibração {orig['calibracao']}, teste {orig['teste']}.")
w(f"- **α:** {num(c0['alpha'], 2)} (intervalos de 95%). **Limiar de alerta:** quantil {num(c0['quantil_limiar'], 2)} do escore nos dias visíveis da calibração.")
w(f"- **Regra de seleção:** {c0['regra']}. Orçamento: 12 avaliações por modelo, só na validação.")
ic = c0["iters_convergencia"]
w(f"- **Regra das iterações:** numa rodada de referência longa, a primeira iteração em que a média móvel da loss do treino "
  f"(janela {ic['janela']}) fez {pct(ic['fracao'], 0)} da queda total (da média das 50 primeiras à média das {ic['janela']} últimas), "
  "arredondada para cima a um múltiplo de 100. O mesmo ITERS vale na busca e no ajuste final.\n")
w(tabela(pd.DataFrame([{"modelo": MODELOS[m], "rodada de referência": hiper_txt(ref[m]["hiper"]),
                        "iterações da referência": num(ref[m]["iters"]), "ITERS": num(cfg[m]["iters"])} for m in MODELOS])) + "\n")

# ---------------------------------------------------------------- 3. search
nb11 = json.loads((RAIZ / "notebooks/11_caso_unico_modelo3.ipynb").read_text(encoding="utf-8"))
fonte = next("".join(c["source"]) for c in nb11["cells"] if "ESPACO = " in "".join(c["source"]))
espaco3 = ast.literal_eval(re.search(r"ESPACO = (\{.*?\})", fonte).group(1))
w("## 3. Busca de hiperparâmetros\n")
for m in MODELOS:
    b = busca[m]
    nomes = HIPER[m]
    if m == "modelo3_gplvm":
        esp = espaco3
        n_comb = int(np.prod([len(v) for v in esp.values()]))
        origem = b["origem_tentativa"].value_counts()
        metodo = (f"BoTorch: {origem.get('Sobol', 0)} pontos Sobol + {origem.get('qLogNEHVI', 0)} propostas qLogNEHVI "
                  f"(aquisição de `src/gplvm3/search.py`), entre {n_comb} combinações")
    else:
        esp = {k: sorted(b[k].unique().tolist()) for k in nomes}
        n_comb = int(np.prod([len(v) for v in esp.values()]))
        metodo = f"grade completa ({n_comb} combinações)" + (", hidden = 32 fixo" if m == "modelo2_rgp" else "")
    w(f"### {MODELOS[m]}\n")
    w("- **Espaço:** " + " × ".join(f"{k} {{{', '.join(hp(x) for x in v)}}}" for k, v in esp.items()))
    w(f"- **Método:** {metodo}.")
    esc = b.iloc[0]
    w(f"- **Escolhida (média dos postos):** {hiper_txt(cfg[m]['hiperparametros'])}. "
      f"Regra dos 2% (sensibilidade): {hiper_txt({k: b.loc[b['vencedor_2pct'], k].item() for k in nomes})}.\n")
    t = b.copy()
    cols = (["tentativa", "origem_tentativa"] if "tentativa" in t else []) + nomes
    out = t[cols].copy()
    for k in nomes:
        out[k] = [hp(x) for x in t[k]]
    for c, d in (("nlpd", 3), ("is_h1", 3), ("is_h7", 3), ("is_h30", 3), ("is_forecast", 3), ("nota", 2), ("minutos", 1)):
        out[c] = [num(float(x), d) for x in t[c]]
    out["2%"] = ["vence" if v else ("elegível" if e else "") for v, e in zip(t["vencedor_2pct"], t["elegivel_2pct"])]
    out = out.rename(columns={"origem_tentativa": "origem", "nlpd": "NLPD", "is_h1": "IS h=1", "is_h7": "IS h=7",
                              "is_h30": "IS h=30", "is_forecast": "IS médio", "nota": "nota (postos)", "minutos": "min"})
    w("Ordem da regra (a primeira linha é a escolhida); NLPD nos dias escondidos da validação, IS do forecast sem o fator conformal.\n")
    w(tabela(out) + "\n")

# ---------------------------------------------------------------- 4. test
w("## 4. Teste\n")
w("Medido uma vez, no fim de cada notebook (09–11). \"Bruto\" é o intervalo do próprio modelo; \"conformal\", depois do fator da calibração.\n")
w("### 4.1 Reconstrução (dias escondidos do teste)\n")
linhas = []
for m in MODELOS:
    r = ler(m, "teste_reconstrucao.csv")
    cfs = r[r["escala"] != "y"].set_index("intervalo")
    for iv, g in r[r["escala"] == "y"].set_index("intervalo").iterrows():
        linhas.append({"modelo": MODELOS[m], "intervalo": iv, "n": num(int(g["n"])), "RMSE": num(g["rmse"]),
                       "RMSE (ft³/s)": num(cfs.loc[iv, "rmse"], 1), "NLPD": num(g["nlpd"]), "cobertura 95%": pct(g["cobertura_95"]),
                       "largura média": num(g["largura_media"]), "IS": num(g["interval_score"])})
w(tabela(pd.DataFrame(linhas)) + "\n")

w("### 4.2 Forecast (h = 1, 7 e 30)\n")
w("O NLPD do forecast não está disponível: a saída de forecast grava só a média e os quantis 2,5% e 97,5%.\n")
fc = {m: ler(m, "teste_forecast.csv") for m in MODELOS}
linhas = []
for h in c0["h_oficiais"]:
    blocos = [(MODELOS[m], fc[m][~fc[m]["modelo"].isin(["persistência", "climatologia"])]) for m in MODELOS]
    blocos += [(n, fc["modelo1_gp"][fc["modelo1_gp"]["modelo"] == n]) for n in ("persistência", "climatologia")]
    for nome, d in blocos:
        d = d[(d["escala"] == "y") & (d["h"] == h)].set_index("intervalo")
        linhas.append({"h": h, "modelo": nome, "n": num(int(d.loc["bruto", "n"])), "RMSE": num(d.loc["bruto", "rmse"]),
                       "IS bruto": num(d.loc["bruto", "interval_score"]), "cobertura bruto": pct(d.loc["bruto", "cobertura_95"]),
                       "IS conformal": num(d.loc["conformal", "interval_score"]),
                       "cobertura conformal": pct(d.loc["conformal", "cobertura_95"])})
w(tabela(pd.DataFrame(linhas)) + "\n")
vp = {MODELOS[m]: ler(m, "teste_vence_persistencia.csv").set_index("h") for m in MODELOS}
w("Origens do teste em que o modelo erra menos que a persistência: " + "; ".join(
    f"{k}: " + ", ".join(f"h = {h} {int(r['modelo_vence'])}/{int(r['origens'])}" for h, r in v.iterrows()) for k, v in vp.items()) + ".\n")

w("### 4.3 Detecção contra os rótulos da USGS (teste)\n")
linhas = []
for m in MODELOS:
    d = ler(m, "teste_deteccao.csv", index_col=0)["valor"]
    linhas.append({"modelo": MODELOS[m], "dias": num(int(d["dias"])), "rotulados": num(int(d["anomalias"])),
                   "taxa base": num(d["taxa_base"]), "AUC": num(d["auc"]), "AP": num(d["average_precision"]),
                   "alertas": num(int(d["alertas"])), "precisão": num(d["precisao"]), "recall": num(d["recall"])})
w(tabela(pd.DataFrame(linhas)) + "\n")
w("Todos os rótulos do teste são `ESTIMATED;ICE` (tabela da seção 1).\n")

w("### 4.4 Picos sintéticos (teste)\n")
p = cfg["modelo1_gp"]["picos"]
w(f"{len(p['sementes'])} sementes; em cada uma, dias do teste visíveis, sem rótulo e não escondidos, espaçados pelo menos "
  f"{p['espaco']} dias, metade com pico e metade de controle; AUC entre os escores dos dias com pico e de controle. "
  f"Amplitudes originais: {', '.join(num(a, 0) for a in p['amplitudes_original'])} em y. Amplitudes novas: "
  f"{', '.join(num(k, 0) for k in p['multiplos_sigma'])} × σ_Δ, com σ_Δ = {num(p['sigma_delta'], 4)} "
  "(desvio padrão das diferenças diárias de y no treino, pares de dias consecutivos observados e visíveis). "
  "As amplitudes foram trocadas depois do teste, porque a AUC saturava em 1,0; só os picos foram refeitos.\n")
linhas = []
for m in MODELOS:
    for versao, arq in (("original", "teste_picos_amplitude_original.csv"), ("nova", "teste_picos.csv")):
        t = ler(m, arq)
        for _, r in t.iterrows():
            amp = f"{num(r['multiplo_sigma'], 0)} σ_Δ = {num(r['amplitude'], 3)}" if "multiplo_sigma" in t else num(r["amplitude"], 0)
            linhas.append({"modelo": MODELOS[m], "amplitudes": versao, "amplitude (y)": amp, "AUC média": num(r["auc_media"]),
                           "AUC mínima": num(r["auc_min"]), "AUC máxima": num(r["auc_max"]), "sementes": num(int(r["sementes"]))})
w(tabela(pd.DataFrame(linhas)) + "\n")

w("### 4.5 Projeção longa (notebook 13)\n")
at = cu.alvos_projecao(serie_est, "teste")
clima = at.merge(climatology_forecast(serie_est, at, cu.ALPHA), on=["sensor_id", "origem", "h"], how="left")
ca = clima[clima["avaliar"] == 1]
fp = {m: json.loads((cu.PASTA / m / "fator_projecao.json").read_text(encoding="utf-8")) for m in MODELOS}
o_teste = int(at["origem"].iloc[0])
w(f"Uma única previsão do último dia da calibração ({serie_est.set_index('t').loc[o_teste, 'data']:%d/%m/%Y}) até o fim do teste (h = 1 a {int(at['h'].max())}), lendo só os dias visíveis até a origem. "
  f"Fator conformal único, de uma projeção do fim da validação até o fim da calibração ({fp['modelo1_gp']['dias_avaliados']} dias avaliados). "
  "Métricas nos dias avaliados do teste (com valor e sem rótulo).\n")
linhas = []
for m in MODELOS:
    pr = at.merge(pd.read_parquet(cu.PASTA / m / "projecao_teste.parquet"), on="data", validate="one_to_one")
    r = cu.metricas_projecao(pr)
    linhas.append({"modelo": MODELOS[m], "n": num(r["n"]), "RMSE": num(r["rmse"]), "cobertura (modelo)": pct(r["cobertura_modelo"]),
                   "cobertura (conformal)": pct(r["cobertura_conformal"]), "fator": num(fp[m]["fator"])})
linhas.append({"modelo": "climatologia", "n": num(len(ca)), "RMSE": num(float(np.sqrt(((ca["y"] - ca["media"]) ** 2).mean()))),
               "cobertura (modelo)": "—", "cobertura (conformal)": "—", "fator": "—"})
w(tabela(pd.DataFrame(linhas)) + "\n")

# ---------------------------------------------------------------- 5. factors
w("## 5. Fatores conformais e limiar\n")
w("Todos tirados do bloco de calibração da estação. O fator multiplica a meia‑largura do intervalo em torno da média (> 1 alarga, < 1 estreita).\n")
linhas = []
for m in MODELOS:
    c = cfg[m]
    f = pd.Series(c["fatores_forecast"]["modelo"]).astype(float)
    linhas.append({"modelo": MODELOS[m], "limiar (escore)": num(c["limiar"]), "fator reconstrução": num(c["fator_reconstrucao"]),
                   **{f"fator h = {h}": num(f[str(h)]) for h in c0["h_oficiais"]},
                   "fator h = 1–30 (mín–máx)": f"{num(f.min())} – {num(f.max())}", "fator projeção longa": num(fp[m]["fator"])})
for n in ("persistência", "climatologia"):
    f = pd.Series(c0["fatores_forecast"][n]).astype(float)
    linhas.append({"modelo": n, "limiar (escore)": "—", "fator reconstrução": "—",
                   **{f"fator h = {h}": num(f[str(h)]) for h in c0["h_oficiais"]},
                   "fator h = 1–30 (mín–máx)": f"{num(f.min())} – {num(f.max())}", "fator projeção longa": "—"})
w(tabela(pd.DataFrame(linhas)) + "\n")

# ---------------------------------------------------------------- 6. time and hardware
w("## 6. Tempo e hardware\n")
try:
    cpu = subprocess.run(["powershell", "-NoProfile", "-Command", "(Get-CimInstance Win32_Processor).Name"],
                         capture_output=True, text=True, timeout=30).stdout.strip() or platform.processor()
    nucleos = subprocess.run(["powershell", "-NoProfile", "-Command", "(Get-CimInstance Win32_Processor).NumberOfCores"],
                             capture_output=True, text=True, timeout=30).stdout.strip()
except Exception:
    cpu, nucleos = platform.processor(), "?"
w(f"- **CPU:** {cpu}, {nucleos} núcleos físicos, {os.cpu_count()} lógicos; sem GPU (PyTorch para CPU). Sistema: {platform.platform()}.")
w("- **Threads:** busca do M1 em 4 processos e do M2 em 6 processos, 1 thread cada; M3 em sequência, com 4 threads "
  "(`cu.THREADS_AJUSTE` registra as threads do ajuste final de cada modelo).")
w("- O M2 rodou com o computador entrando em suspensão em dois intervalos; os tempos do M2 na busca podem incluir esse tempo parado.\n")
linhas = []
for m in MODELOS:
    b = busca[m]
    esc = b.iloc[0]
    linhas.append({"modelo": MODELOS[m], "ITERS": num(cfg[m]["iters"]),
                   "referência: iterações": num(ref[m]["iters"]), "referência: min": num(ref[m]["segundos"] / 60, 1),
                   "referência: s/iteração": num(ref[m]["segundos"] / ref[m]["iters"], 3),
                   "escolhido na busca: min (ajuste + validação)": num(float(esc["minutos"]), 1),
                   "busca: soma dos 12 candidatos (min)": num(float(b["minutos"].sum()), 1),
                   "threads do ajuste final": num(cu.THREADS_AJUSTE[m])})
w(tabela(pd.DataFrame(linhas)) + "\n")

# ---------------------------------------------------------------- 7. versions
w("## 7. Versões\n")
pacotes = ["torch", "gpytorch", "botorch", "numpy", "pandas", "scipy", "matplotlib"]
w(tabela(pd.DataFrame([{"pacote": "Python", "versão": platform.python_version()}]
                      + [{"pacote": p, "versão": md.version(p)} for p in pacotes])) + "\n")

(RAIZ / "docs/artigo/resultados.md").write_text("\n".join(L), encoding="utf-8")
print("escrito docs/artigo/resultados.md")
