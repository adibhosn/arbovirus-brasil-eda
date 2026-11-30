"""ETAPA 1 – Análise exploratória de sexo, gestação e raça/cor.

Desfechos disponíveis na base (o arquivo pré-processado pelos autores NÃO traz
sinais de alarme, classificação de dengue grave nem plaquetas):
  - internação: HOSPITALIZ = 1, entre registros com HOSPITALIZ em {1, 2};
  - óbito por dengue: EVOLUCAO = 2, entre registros com evolução conhecida (1 a 4).
População dos desfechos: casos confirmados de Dengue, 2013–2020.
Qualidade do registro de raça/cor: todas as notificações.

Saídas: figuras/01_*.png e resultados/01_*.csv | resultados/01_resumo.txt
"""
import warnings
import numpy as np
import pandas as pd
import matplotlib
import matplotlib.ticker
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import statsmodels.api as sm
from comum import (carregar_base, taxa_por_grupo, qui_quadrado, cramers_v, grupo_escolaridade,
                   grupo_gestacao, FIG, RES, SEED, ORDEM_RACA, ROT_FAIXAS)

warnings.filterwarnings("ignore", category=FutureWarning)
sns.set_theme(style="whitegrid")
out = open(RES / "01_resumo.txt", "w")
def log(*a):
    print(*a); print(*a, file=out, flush=True)
pd.set_option("display.width", 220, "display.max_columns", 30)

todas = carregar_base()
todas["escolaridade"] = grupo_escolaridade(todas.CS_ESCOL_N)
todas["gestacao"] = grupo_gestacao(todas.CS_GESTANT)
todas["hosp_conhecida"] = todas.HOSPITALIZ.isin([1, 2])
todas["internacao"] = (todas.HOSPITALIZ == 1).astype(int)
todas["evol_conhecida"] = todas.EVOLUCAO.isin([1, 2, 3, 4])
todas["obito"] = (todas.EVOLUCAO == 2).astype(int)
den = todas[todas.CLASSI_FIN == "Dengue"].copy()
log(f"Notificações válidas: {len(todas):,} | casos confirmados de Dengue: {len(den):,}")
log(f"Dengue com internação conhecida: {den.hosp_conhecida.sum():,} ({den.internacao.sum():,} internações)")
log(f"Dengue com evolução conhecida: {den.evol_conhecida.sum():,} ({den.obito.sum():,} óbitos por dengue)")


def barras_ic(ax, tab, titulo, cor="#2F6690"):
    x = np.arange(len(tab))
    ax.bar(x, tab.taxa * 100, color=cor)
    ax.errorbar(x, tab.taxa * 100, yerr=[(tab.taxa - tab.ic_inf) * 100, (tab.ic_sup - tab.taxa) * 100],
                fmt="none", ecolor="#222", capsize=4)
    ax.set_xticks(x, tab.index, rotation=0)
    ax.set_title(titulo); ax.set_ylabel("%")


def fmt(tab):
    t = tab.copy()
    for c in ["taxa", "ic_inf", "ic_sup"]:
        t[c] = (t[c] * 100).round(3)
    return t

# ---------------------------------------------------------------- 1. SEXO
log("\n=== 1. SEXO ===")
casos = den.sexo.value_counts()
log("Casos por sexo:", casos.to_dict(), "| %:", (casos / casos.sum() * 100).round(2).to_dict())
sx = den[den.sexo != "Ignorado"]
res_sexo = {}
for nome, ev, con in [("internação", "internacao", "hosp_conhecida"), ("óbito", "obito", "evol_conhecida")]:
    t = taxa_por_grupo(sx, "sexo", ev, sx[con])
    chi2, p, gl = qui_quadrado(sx, "sexo", ev, sx[con])
    res_sexo[nome] = t
    log(f"\n{nome} por sexo (%, IC 95%):"); log(fmt(t).to_string())
    log(f"qui-quadrado = {chi2:.1f}, gl = {gl}, p = {p:.2g}")
    fmt(t).to_csv(RES / f"01_sexo_{ev}.csv")

log("\nInternação por sexo e faixa etária (%):")
estr = []
for f in ROT_FAIXAS:
    d = sx[sx.faixa_etaria == f]
    t = taxa_por_grupo(d, "sexo", "internacao", d.hosp_conhecida)
    chi2, p, _ = qui_quadrado(d, "sexo", "internacao", d.hosp_conhecida)
    t["faixa"] = f; t["p_qui2"] = p
    estr.append(t.reset_index())
estr = pd.concat(estr)
log(fmt(estr.set_index(["faixa", "sexo"])).to_string())
fmt(estr.set_index(["faixa", "sexo"])).to_csv(RES / "01_sexo_faixa_internacao.csv")

log("\nLetalidade por sexo e faixa etária (%):")
estr_ob = []
for f in ROT_FAIXAS:
    d = sx[sx.faixa_etaria == f]
    t = taxa_por_grupo(d, "sexo", "obito", d.evol_conhecida); t["faixa"] = f
    estr_ob.append(t.reset_index())
estr_ob = pd.concat(estr_ob)
log(fmt(estr_ob.set_index(["faixa", "sexo"])).to_string())

log("\nGestantes vs não gestantes (mulheres de 10 a 49 anos, gestação informada):")
fert = den[(den.sexo == "Feminino") & den.idade.between(10, 49) & den.gestacao.isin(["Sim", "Não"])]
res_gest = {}
for nome, ev, con in [("internação", "internacao", "hosp_conhecida"), ("óbito", "obito", "evol_conhecida")]:
    t = taxa_por_grupo(fert, "gestacao", ev, fert[con])
    chi2, p, gl = qui_quadrado(fert, "gestacao", ev, fert[con])
    res_gest[nome] = t
    log(f"{nome}:"); log(fmt(t).to_string()); log(f"qui-quadrado = {chi2:.1f}, p = {p:.2g}")
    fmt(t).to_csv(RES / f"01_gestacao_{ev}.csv")
log("Gestação 'ignorado' entre mulheres 10–49:",
    f"{(den[(den.sexo=='Feminino') & den.idade.between(10,49)].gestacao=='Ignorado').mean()*100:.1f}%")

fig, axs = plt.subplots(1, 4, figsize=(18, 4.2))
barras_ic(axs[0], res_sexo["internação"], "Internação por sexo")
barras_ic(axs[1], res_sexo["óbito"], "Letalidade por sexo", "#B5541A")
for s, cor in [("Feminino", "#B5541A"), ("Masculino", "#2F6690")]:
    e = estr[estr.sexo == s]
    axs[2].errorbar(e.faixa, e.taxa * 100, yerr=[(e.taxa - e.ic_inf) * 100, (e.ic_sup - e.taxa) * 100],
                    marker="o", capsize=3, label=s, color=cor)
axs[2].set_title("Internação por sexo e faixa etária"); axs[2].set_ylabel("%"); axs[2].legend()
barras_ic(axs[3], res_gest["internação"], "Internação: gestantes vs não (10–49 anos)", "#6A4C93")
fig.tight_layout(); fig.savefig(FIG / "01_sexo_gestacao.png", dpi=130); plt.close(fig)

# ---------------------------------------------------------------- 2a. RAÇA: DISTRIBUIÇÃO E QUALIDADE
log("\n=== 2a. RAÇA/COR: distribuição e registro ===")
dist = pd.DataFrame({"todas_notif_%": todas.raca.value_counts(normalize=True) * 100,
                     "dengue_%": den.raca.value_counts(normalize=True) * 100}).reindex(ORDEM_RACA).round(2)
log(dist.to_string()); dist.to_csv(RES / "01_raca_distribuicao.csv")
todas["raca_ign"] = (todas.raca == "Ignorado").astype(int)
por_ano = todas.groupby("ano").raca_ign.mean() * 100
log("\n% raça ignorada por ano:", por_ano.round(1).to_dict())

def eta2(grupo, minimo=0):
    """Fração da variância do indicador 'raça ignorada' explicada pelo agrupamento."""
    d = todas[[grupo, "raca_ign"]].dropna()
    tam = d.groupby(grupo).raca_ign.transform("size")
    d = d[tam >= minimo]
    m = d.groupby(grupo).raca_ign.transform("mean")
    return ((m - d.raca_ign.mean())**2).sum() / ((d.raca_ign - d.raca_ign.mean())**2).sum()

log("\nVariância de 'raça ignorada' explicada (eta²):")
for g, nome in [("ano", "ano"), ("SG_UF_NOT", "UF"), ("ID_MUNICIP", "município notificador"), ("ID_UNIDADE", "unidade notificadora")]:
    log(f"  {nome}: {eta2(g, 30):.3f}")
quant = {}
for g, nome in [("ID_MUNICIP", "município"), ("ID_UNIDADE", "unidade")]:
    agg = todas.groupby(g).raca_ign.agg(["mean", "size"])
    agg = agg[agg["size"] >= 100]
    quant[nome] = agg["mean"] * 100
    q = agg["mean"].quantile([.1, .25, .5, .75, .9]) * 100
    log(f"% ignorado entre {nome}s com ≥100 notificações (n={len(agg)}): P10 {q[.1]:.0f} | P25 {q[.25]:.0f} | "
        f"mediana {q[.5]:.0f} | P75 {q[.75]:.0f} | P90 {q[.9]:.0f} | com >80% ignorado: {(agg['mean']>.8).mean()*100:.0f}%")

fig, axs = plt.subplots(1, 3, figsize=(17, 4.2))
dist["todas_notif_%"].plot.bar(ax=axs[0], color="#2F6690", rot=0); axs[0].set_title("Raça/cor (todas as notificações)"); axs[0].set_ylabel("%")
axs[1].plot(por_ano.index, por_ano.values, marker="o", color="#B5541A"); axs[1].axvline(2017, ls="--", color="gray")
axs[1].text(2017.1, por_ano.max() * .97, "Portaria MS 344/2017", fontsize=9, color="gray")
axs[1].set_title("% raça/cor ignorada por ano"); axs[1].set_ylabel("%")
axs[2].hist([quant["município"], quant["unidade"]], bins=20, label=["municípios", "unidades"], color=["#2F6690", "#E07A2E"])
axs[2].set_title("% ignorado por município/unidade (≥100 notif.)"); axs[2].set_xlabel("% ignorado"); axs[2].legend()
fig.tight_layout(); fig.savefig(FIG / "01_raca_registro.png", dpi=130); plt.close(fig)

# ---------------------------------------------------------------- 2b. RAÇA: DESFECHOS
log("\n=== 2b. RAÇA/COR: gravidade (internação) e letalidade ===")
res_raca = {}
for nome, ev, con in [("internação", "internacao", "hosp_conhecida"), ("óbito", "obito", "evol_conhecida")]:
    t = taxa_por_grupo(den, "raca", ev, den[con]).reindex(ORDEM_RACA)
    sem_ign = den[den.raca != "Ignorado"]
    chi2, p, gl = qui_quadrado(sem_ign, "raca", ev, sem_ign[con])
    res_raca[nome] = t
    log(f"{nome} por raça/cor (%):"); log(fmt(t).to_string())
    log(f"qui-quadrado (sem 'Ignorado') = {chi2:.1f}, gl = {gl}, p = {p:.2g} | maior taxa: "
        f"{t.drop('Ignorado').taxa.idxmax()}")
    fmt(t).to_csv(RES / f"01_raca_{ev}.csv")
log("% de internação 'ignorada' por raça/cor:",
    (den.groupby("raca").HOSPITALIZ.apply(lambda s: (s == 9).mean()) * 100).reindex(ORDEM_RACA).round(1).to_dict())

fig, axs = plt.subplots(1, 2, figsize=(13, 4.2))
barras_ic(axs[0], res_raca["internação"], "Internação por raça/cor (Dengue)")
barras_ic(axs[1], res_raca["óbito"], "Letalidade por raça/cor (Dengue)", "#B5541A")
fig.tight_layout(); fig.savefig(FIG / "01_raca_desfechos.png", dpi=130); plt.close(fig)

# ---------------------------------------------------------------- 2c. REGRESSÃO LOGÍSTICA
log("\n=== 2c. Regressão logística: raça/cor → desfecho, com e sem ajuste ===")
log("Referências: raça Branca, sexo Feminino, faixa 20-39, UF 35 (SP), ano 2019, escolaridade 'Médio completo ou mais'.")


def dummies(s, ref, prefixo=None):
    d = pd.get_dummies(s.astype(str), dtype=float).drop(columns=str(ref))
    return d.add_prefix(f"{prefixo}=") if prefixo else d


def ajustar(d, y, blocos):
    X = pd.concat([dummies(d.raca, "Branca")] + [dummies(d[c], r, c) for c, r in blocos], axis=1)
    X = X.loc[:, X.sum() > 0]
    X = sm.add_constant(X)
    m = sm.Logit(d[y].values, X).fit(disp=0, maxiter=100)
    ic = np.exp(m.conf_int())
    racas = [r for r in ORDEM_RACA if r in X.columns]
    return pd.DataFrame({"OR": np.exp(m.params[racas]), "IC_inf": ic.loc[racas, 0], "IC_sup": ic.loc[racas, 1],
                         "p": m.pvalues[racas]})


base_int = den[den.hosp_conhecida & (den.sexo != "Ignorado")].copy()
base_int["UF"] = base_int.SG_UF_NOT.astype(int)
modelos = {
    "M0 bruto": [],
    "M1 + idade e sexo": [("faixa_etaria", "20-39"), ("sexo", "Feminino")],
    "M2 + UF e ano": [("faixa_etaria", "20-39"), ("sexo", "Feminino"), ("UF", 35), ("ano", 2019)],
    "M3 + escolaridade": [("faixa_etaria", "20-39"), ("sexo", "Feminino"), ("UF", 35), ("ano", 2019),
                          ("escolaridade", "Médio completo ou mais")],
}
ors = []
for nome, bl in modelos.items():
    r = ajustar(base_int, "internacao", bl); r["modelo"] = nome; r["desfecho"] = "internação"
    ors.append(r.reset_index(names="raca"))
    log(f"Internação – {nome}:"); log(r.round(3).to_string())

base_ob = den[den.evol_conhecida & (den.sexo != "Ignorado")].copy()
modelos_ob = {  # poucos óbitos: região em vez de UF para evitar células sem eventos
    "M0 bruto": [],
    "M1 + idade e sexo": [("faixa_etaria", "20-39"), ("sexo", "Feminino")],
    "M2 + região e ano": [("faixa_etaria", "20-39"), ("sexo", "Feminino"), ("regiao", "SE"), ("ano", 2019)],
}
for nome, bl in modelos_ob.items():
    r = ajustar(base_ob, "obito", bl); r["modelo"] = nome; r["desfecho"] = "óbito"
    ors.append(r.reset_index(names="raca"))
    log(f"Óbito – {nome}:"); log(r.round(3).to_string())
ors = pd.concat(ors); ors.to_csv(RES / "01_raca_odds_ratios.csv", index=False)

fig, axs = plt.subplots(1, 2, figsize=(14, 5), sharey=True)
for ax, desf in zip(axs, ["internação", "óbito"]):
    d = ors[ors.desfecho == desf]
    mods = d.modelo.unique()
    for i, mod in enumerate(mods):
        e = d[d.modelo == mod].set_index("raca").reindex([r for r in ORDEM_RACA if r != "Branca"])
        y = np.arange(len(e)) + i * 0.18
        ax.errorbar(e.OR, y, xerr=[e.OR - e.IC_inf, e.IC_sup - e.OR], fmt="o", capsize=3, label=mod)
    ax.axvline(1, color="gray", ls="--"); ax.set_xscale("log")
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
    ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.set_xticks([0.25, 0.5, 0.75, 1, 1.5, 2, 3, 5])
    ax.set_yticks(np.arange(len(e)) + 0.27, e.index); ax.set_title(f"OR de {desf} (ref.: Branca)"); ax.legend(fontsize=8)
fig.tight_layout(); fig.savefig(FIG / "01_raca_odds_ratios.png", dpi=130); plt.close(fig)

# ---------------------------------------------------------------- 2d. PERFIL: IGNORADO VS PREENCHIDO
log("\n=== 2d. Perfil dos registros com raça/cor ignorada vs preenchida (todas as notificações) ===")
todas["ign_txt"] = np.where(todas.raca_ign == 1, "Ignorado", "Preenchido")
perfil = {}
for nome, serie in {
    "idade média": todas.idade, "% feminino": (todas.sexo == "Feminino") * 100,
    "% ficha clínica preenchida": todas.ficha_clinica * 100,
    "% escolaridade ignorada": (todas.escolaridade == "Ignorado") * 100,
    "% internação ignorada": (todas.HOSPITALIZ == 9) * 100,
    "% evolução ignorada": (todas.EVOLUCAO == 9) * 100,
    "% confirmados Dengue": (todas.CLASSI_FIN == "Dengue") * 100,
    "% notificação 2013–2016": todas.ano.le(2016) * 100,
    **{f"% região {r}": (todas.regiao == r) * 100 for r in ["N", "NE", "SE", "S", "CO"]},
}.items():
    g = serie.groupby(todas.ign_txt)
    m, s = g.mean(), g.std()
    perfil[nome] = {"Ignorado": m["Ignorado"], "Preenchido": m["Preenchido"],
                    "SMD": (m["Ignorado"] - m["Preenchido"]) / np.sqrt((s["Ignorado"]**2 + s["Preenchido"]**2) / 2)}
perfil = pd.DataFrame(perfil).T.round(2)
log(perfil.to_string()); perfil.to_csv(RES / "01_raca_perfil_ignorado.csv")
log("(|SMD| > 0,1 costuma indicar diferença relevante entre os grupos)")

# ---------------------------------------------------------------- 3. MAPA DE FALTANTES E V DE CRAMÉR
falt = pd.DataFrame({
    "Raça/cor": todas.raca_ign, "Escolaridade": todas.escolaridade.eq("Ignorado"),
    "Gestação (mulheres)": todas.gestacao.eq("Ignorado").where(todas.sexo == "Feminino"),
    "Sexo": todas.sexo.eq("Ignorado"), "Data de nascimento": todas.DT_NASC.isna(),
    "Ficha clínica (21 col.)": ~todas.ficha_clinica, "Internação": todas.HOSPITALIZ.eq(9),
    "Evolução": todas.EVOLUCAO.eq(9), "Sorologia": todas.RESUL_SORO.eq(4), "NS1": todas.RESUL_NS1.eq(4),
}).astype(float).groupby(todas.ano).mean().T * 100
falt.to_csv(RES / "01_mapa_faltantes.csv")
fig, ax = plt.subplots(figsize=(11, 5.5))
sns.heatmap(falt, annot=True, fmt=".0f", cmap="Oranges", cbar_kws={"label": "% ignorado/ausente"}, ax=ax)
ax.set_title("Mapa de faltantes: % ignorado ou ausente por ano (todas as notificações)"); ax.set_xlabel("")
fig.tight_layout(); fig.savefig(FIG / "01_mapa_faltantes.png", dpi=130); plt.close(fig)

am = todas.sample(500_000, random_state=SEED)
cats = pd.DataFrame({"Sexo": am.sexo, "Faixa etária": am.faixa_etaria, "Gestação": am.gestacao, "Raça/cor": am.raca,
                     "Escolaridade": am.escolaridade, "Região": am.regiao, "Ano": am.ano,
                     "Ficha clínica": am.ficha_clinica, "Internação": am.HOSPITALIZ.map({1: "sim", 2: "não", 9: "ign"}),
                     "Classe final": am.CLASSI_FIN.astype(str)})
v = pd.DataFrame(index=cats.columns, columns=cats.columns, dtype=float)
for a in cats.columns:
    for b in cats.columns:
        v.loc[a, b] = 1.0 if a == b else cramers_v(cats[a], cats[b])
v.to_csv(RES / "01_cramers_v.csv")
fig, ax = plt.subplots(figsize=(9, 7.5))
sns.heatmap(v, annot=True, fmt=".2f", cmap="Blues", vmin=0, vmax=1, ax=ax, square=True)
ax.set_title("V de Cramér entre variáveis categóricas (amostra de 500 mil)")
fig.tight_layout(); fig.savefig(FIG / "01_cramers_v.png", dpi=130); plt.close(fig)
log("\nV de Cramér com raça/cor:", v["Raça/cor"].drop("Raça/cor").round(2).sort_values(ascending=False).to_dict())
out.close()
