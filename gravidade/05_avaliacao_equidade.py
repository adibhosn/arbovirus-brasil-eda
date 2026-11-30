"""ETAPA 5 – Auditoria de equidade do modelo proposto (RN + RB) no teste (2020).

Raça/cor é recuperada da coluna separada guardada na etapa 2; ela nunca foi feature.
Por raça/cor e por sexo: AUC (IC de Hanley e McNeil), sensibilidade, VPP e taxa de
falso negativo (IC de Wilson) no limiar escolhido na validação, e calibração
(média prevista recalibrada vs taxa observada). Grupos com poucos casos são sinalizados.
A regressão logística entra como comparação da AUC por grupo.

Saída: resultados/05_equidade_*.csv, resultados/05_resumo.txt, figuras/05_*.png
"""
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import roc_auc_score
from sklearn.calibration import calibration_curve
from comum import DADOS, RES, FIG, ORDEM_RACA, wilson, auc_ic

MODELO, CHAVE = "RN + RB", "rn_mais_rb"
N_MIN, EVENTOS_MIN = 5_000, 100
d = pd.read_parquet(DADOS / "predicoes_teste.parquet")
lim = json.load(open(RES / "04_limiares.json"))[MODELO]
d["prev"] = (d[f"p_{CHAVE}"] >= lim).astype(int)


def metricas(g, chave=CHAVE):
    y, p, prev, pcal = g.y.to_numpy(), g[f"p_{chave}"].to_numpy(), g.prev.to_numpy(), g[f"pcal_{chave}"].to_numpy()
    n, pos = len(g), int(y.sum())
    vp, fn, fp = int(((prev == 1) & (y == 1)).sum()), int(((prev == 0) & (y == 1)).sum()), int(((prev == 1) & (y == 0)).sum())
    auc = roc_auc_score(y, p) if 0 < pos < n else np.nan
    a_lo, a_hi = auc_ic(auc, pos, n - pos) if 0 < pos < n else (np.nan, np.nan)
    s, s_lo, s_hi = wilson(vp, vp + fn)
    v, v_lo, v_hi = wilson(vp, vp + fp)
    return pd.Series({
        "n": n, "internações": pos, "prevalência_%": pos / n * 100,
        "AUC": auc, "AUC_inf": a_lo, "AUC_sup": a_hi,
        "sensibilidade": s, "sens_inf": s_lo, "sens_sup": s_hi,
        "taxa_falso_negativo": 1 - s, "TFN_inf": 1 - s_hi, "TFN_sup": 1 - s_lo,
        "VPP": v, "VPP_inf": v_lo, "VPP_sup": v_hi,
        "prevista_média_%": pcal.mean() * 100, "observada_%": pos / n * 100,
        "razão_O/E": (pos / n) / pcal.mean() if pcal.mean() > 0 else np.nan,
        "alerta": "n pequeno, IC largo" if (n < N_MIN or pos < EVENTOS_MIN) else "",
    })


saidas = {}
out = open(RES / "05_resumo.txt", "w")
for var, ordem in [("raca", ORDEM_RACA), ("sexo", ["Feminino", "Masculino", "Ignorado"])]:
    t = pd.DataFrame({g: metricas(d[d[var] == g]) for g in ordem if (d[var] == g).any()}).T
    t.loc["Todos"] = metricas(d)
    t.loc[t.index[:-1], "AUC regressão logística"] = [
        roc_auc_score(d.loc[d[var] == g, "y"], d.loc[d[var] == g, "p_regressão_logística"])
        if d.loc[d[var] == g, "y"].nunique() == 2 else np.nan for g in t.index[:-1]]
    t.loc["Todos", "AUC regressão logística"] = roc_auc_score(d.y, d["p_regressão_logística"])
    t["IC_largo"] = ((t.AUC_sup - t.AUC_inf) > 0.1) | ((t.sens_sup - t.sens_inf) > 0.1)
    saidas[var] = t
    t.to_csv(RES / f"05_equidade_{var}.csv")
    cols = ["n", "internações", "prevalência_%", "AUC", "AUC_inf", "AUC_sup", "sensibilidade", "taxa_falso_negativo",
            "VPP", "prevista_média_%", "observada_%", "razão_O/E", "AUC regressão logística", "alerta", "IC_largo"]
    texto = f"\n=== Por {var} (modelo {MODELO}, limiar {lim:.3f}) ===\n" + t[cols].to_string(
        float_format=lambda v: f"{v:.3f}")
    print(texto); print(texto, file=out)
out.close()

# ------------------------------------------------------------ figuras
t = saidas["raca"].drop("Todos")
fig, axs = plt.subplots(1, 4, figsize=(19, 4.6))
for ax, (m, lo, hi, tit) in zip(axs, [("AUC", "AUC_inf", "AUC_sup", "AUC-ROC"),
                                      ("sensibilidade", "sens_inf", "sens_sup", "Sensibilidade"),
                                      ("VPP", "VPP_inf", "VPP_sup", "VPP"),
                                      ("taxa_falso_negativo", "TFN_inf", "TFN_sup", "Taxa de falso negativo")]):
    x = np.arange(len(t))
    cores = ["#E07A2E" if a else "#2F6690" for a in t.alerta.astype(bool)]
    ax.bar(x, t[m].astype(float), color=cores)
    ax.errorbar(x, t[m].astype(float), yerr=[(t[m] - t[lo]).astype(float), (t[hi] - t[m]).astype(float)],
                fmt="none", ecolor="#222", capsize=4)
    ax.axhline(float(saidas["raca"].loc["Todos", m]), ls="--", color="gray")
    ax.set_xticks(x, t.index, rotation=30); ax.set_title(tit)
axs[0].set_ylim(0.5, 0.85)
fig.suptitle(f"Desempenho por raça/cor no teste (2020) – {MODELO}. Laranja: n pequeno; tracejado: todos", y=1.02)
fig.tight_layout(); fig.savefig(FIG / "05_equidade_raca.png", dpi=130, bbox_inches="tight"); plt.close(fig)

fig, axs = plt.subplots(1, 2, figsize=(13, 5.2))
for ax, (var, ordem) in zip(axs, [("raca", ORDEM_RACA), ("sexo", ["Feminino", "Masculino"])]):
    for g in ordem:
        s = d[d[var] == g]
        if s.y.sum() < 30:
            continue
        obs, prev = calibration_curve(s.y, s[f"pcal_{CHAVE}"], n_bins=5 if len(s) < N_MIN else 10, strategy="quantile")
        ax.plot(prev * 100, obs * 100, marker="o", label=f"{g} (n={len(s):,})")
    mx = ax.get_xlim()[1]
    ax.plot([0, mx], [0, mx], "--", color="gray"); ax.set_xlabel("Prevista (%)"); ax.set_ylabel("Observada (%)")
    ax.set_title(f"Calibração por {'raça/cor' if var == 'raca' else 'sexo'} (probabilidade recalibrada)"); ax.legend(fontsize=8)
fig.tight_layout(); fig.savefig(FIG / "05_calibracao_grupos.png", dpi=130); plt.close(fig)
