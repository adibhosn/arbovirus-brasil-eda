"""Análise exploratória por localidade: onde a dengue confirmada é mais frequente.

Fontes:
- SINAN (este dataset), limpo pelo pipeline principal (gravidade/comum.carregar_base);
- IBGE: população residente estimada por município, 2013–2020 (SIDRA, tabela 6579),
  e malhas de municípios e UFs (API de malhas v3). Arquivos em data/externo/ibge/.

Indicadores:
- incidência: casos confirmados de dengue por 100 mil habitantes, pelo município de
  RESIDÊNCIA; média anual = casos 2013–2020 / soma das populações dos 8 anos;
- incidência municipal suavizada por Bayes empírico (Marshall, 1991), que puxa para a
  média nacional as taxas de municípios pequenos, cujas taxas brutas são instáveis;
- positividade: % de notificações de dengue (agravo A90) confirmadas, com IC 95%;
- sazonalidade, curvas epidêmicas, casos importados e notificação fora do município.
Os casos desta base são só os encerrados por critério laboratorial (filtro dos autores do
dataset), então as taxas NÃO são a incidência oficial: servem para comparar lugares.

Saída: localidade/figuras/*.png, localidade/resultados/*.csv e resumo.txt
"""
import sys
import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection
from matplotlib.colors import LogNorm
import seaborn as sns

AQUI = Path(__file__).resolve().parent
sys.path.insert(0, str(AQUI.parent / "gravidade"))
from comum import carregar_base, wilson, REGIAO  # noqa: E402

IBGE = AQUI.parent / "data" / "externo" / "ibge"
FIG, RES = AQUI / "figuras", AQUI / "resultados"
FIG.mkdir(exist_ok=True); RES.mkdir(exist_ok=True)
sns.set_theme(style="whitegrid")
pd.set_option("display.width", 200)
out = open(RES / "resumo.txt", "w")
def log(*a):
    print(*a); print(*a, file=out, flush=True)

UF_SIGLA = {11: "RO", 12: "AC", 13: "AM", 14: "RR", 15: "PA", 16: "AP", 17: "TO", 21: "MA", 22: "PI", 23: "CE",
            24: "RN", 25: "PB", 26: "PE", 27: "AL", 28: "SE", 29: "BA", 31: "MG", 32: "ES", 33: "RJ", 35: "SP",
            41: "PR", 42: "SC", 43: "RS", 50: "MS", 51: "MT", 52: "GO", 53: "DF"}
MESES = ["jan", "fev", "mar", "abr", "mai", "jun", "jul", "ago", "set", "out", "nov", "dez"]

# ------------------------------------------------------------ dados
df = carregar_base()
den = df[df.CLASSI_FIN == "Dengue"].copy()
den["mun_resi"] = den.ID_MN_RESI.astype("Int64")
den["uf_resi"] = (den.mun_resi // 10000).astype("Int64")

bruto = json.load(open(IBGE / "pop_municipios.json"))[1:]
pop = pd.DataFrame(bruto)[["D1C", "D1N", "D3C", "V"]]
pop["mun"] = pop.D1C.str[:6].astype(int)          # SINAN usa o código de 6 dígitos
pop["ano"] = pop.D3C.astype(int)
pop["pop"] = pd.to_numeric(pop.V, errors="coerce")
pop = pop.dropna(subset=["pop"])
nomes = pop.drop_duplicates("mun").set_index("mun").D1N
pop["uf"] = pop.mun // 10000

casos_mun_ano = den.groupby(["mun_resi", "ano"]).size().rename("casos").reset_index().rename(columns={"mun_resi": "mun"})
sem_par = ~casos_mun_ano.mun.isin(pop.mun)
log(f"Casos confirmados de dengue: {len(den):,} | com município de residência sem população no IBGE: "
    f"{casos_mun_ano[sem_par].casos.sum():,}")

# ------------------------------------------------------------ 1. UF: incidência média e por ano
pop_uf_ano = pop.groupby(["uf", "ano"])["pop"].sum()
casos_uf_ano = den.groupby(["uf_resi", "ano"]).size()
casos_uf_ano.index.names = ["uf", "ano"]
inc_uf_ano = (casos_uf_ano / pop_uf_ano * 1e5).unstack().fillna(0)
inc_uf_ano.index = inc_uf_ano.index.map(UF_SIGLA)
uf = pd.DataFrame({"casos": casos_uf_ano.groupby("uf").sum(), "pop_anos": pop_uf_ano.groupby("uf").sum()}).dropna()
uf["incidência_média_anual"] = uf.casos / uf.pop_anos * 1e5
uf["regiao"] = (uf.index // 10).map(REGIAO)
uf.index = uf.index.map(UF_SIGLA)
uf = uf.sort_values("incidência_média_anual", ascending=False)
uf.round(1).to_csv(RES / "incidencia_uf.csv")
inc_uf_ano.round(1).to_csv(RES / "incidencia_uf_ano.csv")
reg = uf.groupby("regiao")[["casos", "pop_anos"]].sum()
reg["incidência_média_anual"] = reg.casos / reg.pop_anos * 1e5
log("\nIncidência média anual por região (por 100 mil):", reg["incidência_média_anual"].round(0).sort_values(ascending=False).to_dict())
log("Incidência média anual por UF (por 100 mil):"); log(uf[["regiao", "casos", "incidência_média_anual"]].round(1).to_string())
log("\nAno de maior incidência por UF:", inc_uf_ano.idxmax(axis=1).to_dict())

# ------------------------------------------------------------ 2. Municípios: bruta e Bayes empírico
mun = casos_mun_ano[~sem_par].groupby("mun").casos.sum().to_frame()
mun = mun.join(pop.groupby("mun")["pop"].sum().rename("pop_anos"), how="right").fillna({"casos": 0})
mun["pop_media"] = mun.pop_anos / 8
mun["taxa"] = mun.casos / mun.pop_anos
m = mun.casos.sum() / mun.pop_anos.sum()
s2 = (mun.pop_anos * (mun.taxa - m) ** 2).sum() / mun.pop_anos.sum() - m / mun.pop_anos.mean()
peso = s2 / (s2 + m / mun.pop_anos)
mun["taxa_bayes"] = m + peso * (mun.taxa - m)
mun["incidência_bruta"] = mun.taxa * 1e5
mun["incidência_suavizada"] = mun.taxa_bayes * 1e5
mun["nome"] = nomes.reindex(mun.index)
mun.round(2).to_csv(RES / "incidencia_municipios.csv")
log(f"\nMunicípios: {len(mun):,} | sem nenhum caso confirmado em 8 anos: {(mun.casos == 0).sum():,} "
    f"| incidência nacional média: {m*1e5:.0f} por 100 mil/ano")
q = mun["incidência_suavizada"].quantile([.1, .5, .9, .99])
log(f"Incidência suavizada (por 100 mil/ano): P10 {q[.1]:.0f} | mediana {q[.5]:.0f} | P90 {q[.9]:.0f} | P99 {q[.99]:.0f}")
for corte, rot in [(100_000, "≥ 100 mil habitantes"), (20_000, "20 mil a 100 mil habitantes")]:
    sel = mun[(mun.pop_media >= corte) & ((mun.pop_media < 100_000) | (corte == 100_000))]
    top = sel.sort_values("incidência_suavizada", ascending=False).head(15)
    log(f"\nTop 15 municípios {rot} (incidência suavizada por 100 mil/ano):")
    log(top[["nome", "pop_media", "casos", "incidência_bruta", "incidência_suavizada"]].round(0).to_string())
    top.round(1).to_csv(RES / f"top_municipios_{corte}.csv")

ordenado = np.sort(mun.casos.to_numpy())[::-1]
acum = ordenado.cumsum() / ordenado.sum()
log(f"\nConcentração: 1% dos municípios ({int(len(mun)*.01)}) somam {acum[int(len(mun)*.01)-1]*100:.0f}% dos casos; "
    f"10% somam {acum[int(len(mun)*.1)-1]*100:.0f}%; população desses 10%: "
    f"{mun.sort_values('casos', ascending=False).head(int(len(mun)*.1)).pop_anos.sum()/mun.pop_anos.sum()*100:.0f}% do total")

# ------------------------------------------------------------ mapas
def poligonos(caminho):
    geo = json.load(open(caminho))
    polis, codigos = [], []
    for f in geo["features"]:
        g = f["geometry"]
        partes = [g["coordinates"]] if g["type"] == "Polygon" else g["coordinates"]
        for p in partes:
            polis.append(np.asarray(p[0])); codigos.append(int(f["properties"]["codarea"]))
    return polis, np.array(codigos)


def mapa(ax, polis, valores, titulo, rotulo, norm, cmap="YlOrRd", borda="none", contorno=None):
    cores = np.array([np.nan if v is None else v for v in valores], dtype=float)
    pc = PolyCollection(polis, array=np.ma.masked_invalid(cores), cmap=cmap, norm=norm,
                        edgecolors=borda, linewidths=0.1)
    pc.cmap.set_bad("#DDDDDD")
    ax.add_collection(pc)
    if contorno is not None:
        ax.add_collection(PolyCollection(contorno, facecolors="none", edgecolors="#333333", linewidths=0.5))
    ax.autoscale_view(); ax.set_aspect("equal"); ax.axis("off"); ax.set_title(titulo)
    plt.colorbar(pc, ax=ax, shrink=0.6, label=rotulo)


poli_uf, cod_uf = poligonos(IBGE / "malha_uf.geojson")
poli_mun, cod_mun = poligonos(IBGE / "malha_municipios.geojson")
inc_uf_cod = (uf.rename(index={v: k for k, v in UF_SIGLA.items()})["incidência_média_anual"])
fig, axs = plt.subplots(1, 2, figsize=(17, 8))
mapa(axs[0], poli_uf, [inc_uf_cod.get(c) for c in cod_uf], "Incidência média anual por UF (2013–2020)",
     "casos por 100 mil hab./ano", None, borda="#333333")
maior = {}
for p, c in zip(poli_uf, cod_uf):          # rotula só o maior polígono de cada UF (sem ilhas)
    if c in UF_SIGLA and len(p) > len(maior.get(c, [])):
        maior[c] = p
for c, p in maior.items():
    x, y = p.mean(axis=0)
    if c == 53:                             # DF fica dentro de GO: rótulo deslocado
        axs[0].annotate("DF", (x, y), xytext=(x + 3, y + 1.5), fontsize=8, arrowprops={"arrowstyle": "-", "lw": 0.6})
    else:
        axs[0].text(x, y, UF_SIGLA[c], ha="center", va="center", fontsize=8)
inc_mun = mun["incidência_suavizada"].where(mun.casos > 0)
mapa(axs[1], poli_mun, [inc_mun.get(c // 10) for c in cod_mun],
     "Incidência média anual por município (suavizada, Bayes empírico)", "casos por 100 mil hab./ano (escala log)",
     LogNorm(vmin=max(1, inc_mun.min()), vmax=inc_mun.max()), contorno=poli_uf)
fig.text(0.5, 0.02, "Casos confirmados por critério laboratorial nesta base (não é a incidência oficial). "
         "Cinza: sem caso confirmado.", ha="center", fontsize=10)
fig.tight_layout(); fig.savefig(FIG / "01_mapas_incidencia.png", dpi=140); plt.close(fig)

fig, ax = plt.subplots(figsize=(11, 9))
ordem_uf = uf.index.tolist()
sns.heatmap(inc_uf_ano.loc[ordem_uf], cmap="YlOrRd", annot=True, fmt=".0f", norm=LogNorm(vmin=1),
            cbar_kws={"label": "casos por 100 mil hab. (escala log)"}, ax=ax)
ax.set_title("Incidência por UF e ano (UFs ordenadas pela média do período)"); ax.set_xlabel(""); ax.set_ylabel("")
fig.tight_layout(); fig.savefig(FIG / "02_incidencia_uf_ano.png", dpi=140); plt.close(fig)

fig, ax = plt.subplots(figsize=(12, 5))
cores_reg = {"N": "#2F6690", "NE": "#E07A2E", "SE": "#7A8A90", "S": "#9CC3E6", "CO": "#B5541A"}
ax.bar(uf.index, uf["incidência_média_anual"], color=uf.regiao.map(cores_reg))
for r, c in cores_reg.items():
    ax.bar(0, 0, color=c, label=r)
ax.legend(title="Região"); ax.set_ylabel("casos por 100 mil hab./ano"); ax.set_title("Incidência média anual por UF (2013–2020)")
fig.tight_layout(); fig.savefig(FIG / "03_incidencia_uf_barras.png", dpi=140); plt.close(fig)

# ------------------------------------------------------------ 3. Positividade (notificações de dengue, A90)
a90 = df[df.ID_AGRAVO == "A90"].copy()
a90["confirmado"] = (a90.CLASSI_FIN == "Dengue").astype(int)
a90["uf"] = (a90.ID_MN_RESI // 10000).map(UF_SIGLA)
p = a90.groupby("uf").confirmado.agg(["sum", "size"])
p["positividade"], p["ic_inf"], p["ic_sup"] = wilson(p["sum"], p["size"])
p = p.sort_values("positividade", ascending=False)
p.round(4).to_csv(RES / "positividade_uf.csv")
nac = a90.confirmado.mean()
log(f"\nPositividade nacional (notificações de dengue confirmadas): {nac*100:.1f}%")
log("Positividade por UF (%):", (p.positividade * 100).round(1).to_dict())
log(f"Correlação de Spearman entre positividade e incidência por UF: "
    f"{p.positividade.corr(uf['incidência_média_anual'].reindex(p.index), method='spearman'):.2f}")

pm = a90.groupby("ID_MN_RESI").confirmado.agg(["sum", "size"])
pm = pm[pm["size"] >= 30]
n = np.linspace(30, pm["size"].max(), 400)
lim_sup = nac + 1.96 * np.sqrt(nac * (1 - nac) / n); lim_inf = nac - 1.96 * np.sqrt(nac * (1 - nac) / n)
pm["pos"] = pm["sum"] / pm["size"]
lim3 = 3.09 * np.sqrt(nac * (1 - nac) / pm["size"])
log(f"Municípios com ≥30 notificações: {len(pm):,} | acima do limite de 99,8%: {(pm.pos > nac + lim3).mean()*100:.0f}% "
    f"| abaixo: {(pm.pos < nac - lim3).mean()*100:.0f}% (sob variação só aleatória, seriam ~0,1% de cada lado)")
fig, axs = plt.subplots(1, 2, figsize=(16, 5.5))
x = np.arange(len(p))
axs[0].bar(x, p.positividade * 100, color="#2F6690")
axs[0].errorbar(x, p.positividade * 100, yerr=[(p.positividade - p.ic_inf) * 100, (p.ic_sup - p.positividade) * 100],
                fmt="none", ecolor="#222", capsize=2)
axs[0].axhline(nac * 100, ls="--", color="gray"); axs[0].set_xticks(x, p.index)
axs[0].set_title("Positividade por UF: % das notificações de dengue confirmadas"); axs[0].set_ylabel("%")
axs[1].scatter(pm["size"], pm.pos * 100, s=6, alpha=0.4, color="#2F6690")
axs[1].plot(n, lim_sup * 100, "--", color="#B5541A", label="limites de 95% (variação aleatória)")
axs[1].plot(n, lim_inf * 100, "--", color="#B5541A"); axs[1].axhline(nac * 100, color="gray")
axs[1].set_xscale("log"); axs[1].set_xlabel("notificações no município (escala log)"); axs[1].set_ylabel("positividade (%)")
axs[1].set_title("Gráfico de funil: positividade por município"); axs[1].legend()
fig.tight_layout(); fig.savefig(FIG / "04_positividade.png", dpi=140); plt.close(fig)

# ------------------------------------------------------------ 4. Sazonalidade e curvas epidêmicas
den["mes"] = den.DT_SIN_PRI.dt.month.where(den.DT_SIN_PRI.dt.year.between(2012, 2021))
den["reg_resi"] = (den.uf_resi // 10).map(REGIAO)
saz = pd.crosstab(den.reg_resi, den.mes, normalize="index") * 100
saz = saz.reindex(["N", "NE", "CO", "SE", "S"]); saz.columns = MESES
saz.round(1).to_csv(RES / "sazonalidade_regiao.csv")
log("\nMês de pico (início dos sintomas) por região:", saz.idxmax(axis=1).to_dict())
log("% dos casos de fevereiro a maio por região:", saz[["fev", "mar", "abr", "mai"]].sum(axis=1).round(0).to_dict())
fig, axs = plt.subplots(2, 1, figsize=(13, 9), gridspec_kw={"height_ratios": [1, 1.3]})
sns.heatmap(saz, annot=True, fmt=".0f", cmap="YlOrRd", ax=axs[0], cbar_kws={"label": "% dos casos da região"})
axs[0].set_title("Sazonalidade: % dos casos por mês de início dos sintomas (2013–2020)"); axs[0].set_ylabel("")
sem = den[den.DT_SIN_PRI.dt.year.between(2013, 2020)]
curva = sem.groupby([pd.Grouper(key="DT_SIN_PRI", freq="W"), "reg_resi"]).size().unstack().fillna(0)
for r in ["N", "NE", "CO", "SE", "S"]:
    axs[1].plot(curva.index, curva[r], label=r, color=cores_reg[r], lw=1)
axs[1].set_title("Curva epidêmica: casos confirmados por semana de início dos sintomas"); axs[1].legend(title="Região")
axs[1].set_ylabel("casos por semana")
fig.tight_layout(); fig.savefig(FIG / "05_sazonalidade_curvas.png", dpi=140); plt.close(fig)

# ------------------------------------------------------------ 5. Local de infecção e de notificação
den["autoctonia"] = den.TPAUTOCTO.map({1: "Autóctone", 2: "Importado", 3: "Indeterminado"}).fillna("Ignorado")
aut = pd.crosstab(den.uf_resi.map(UF_SIGLA), den.autoctonia, normalize="index") * 100
aut = aut.reindex(uf.index)
aut.round(1).to_csv(RES / "autoctonia_uf.csv")
log("\nAutoctonia (todos os casos, %):", (den.autoctonia.value_counts(normalize=True) * 100).round(1).to_dict())
conhecido = den[den.autoctonia.isin(["Autóctone", "Importado"])]
imp = (conhecido.autoctonia == "Importado").groupby(conhecido.uf_resi.map(UF_SIGLA)).mean() * 100
log("% importados entre casos com autoctonia conhecida, por UF:", imp.round(1).sort_values(ascending=False).to_dict())

inf = den[(den.COMUNINF > 100000) & (den.mun_resi > 100000)]
inf_fora = (inf.COMUNINF != inf.mun_resi)
log(f"Com município de infecção informado: {len(inf):,} | infectados fora do município de residência: {inf_fora.mean()*100:.1f}%")
fluxo = inf[inf_fora].groupby("COMUNINF").size().sort_values(ascending=False).head(10)
log("Municípios que mais 'exportam' casos (infecção fora da residência):",
    {nomes.get(int(k), int(k)): int(v) for k, v in fluxo.items()})

fora = den[den.mun_resi > 100000]
not_fora = (fora.ID_MUNICIP != fora.mun_resi).groupby(fora.uf_resi.map(UF_SIGLA)).mean() * 100
log(f"Notificados fora do município de residência: {(fora.ID_MUNICIP != fora.mun_resi).mean()*100:.1f}% no Brasil; "
    f"por UF: {not_fora.round(1).sort_values(ascending=False).to_dict()}")

fig, axs = plt.subplots(1, 2, figsize=(17, 6))
aut[["Autóctone", "Importado", "Indeterminado", "Ignorado"]].plot.bar(
    stacked=True, ax=axs[0], color=["#2F6690", "#E07A2E", "#9CC3E6", "#DDDDDD"], rot=0, width=0.85)
axs[0].set_title("Local de infecção registrado, por UF de residência"); axs[0].set_ylabel("% dos casos"); axs[0].legend(fontsize=9)
not_fora.reindex(uf.index).plot.bar(ax=axs[1], color="#7A8A90", rot=0)
axs[1].set_title("% notificados fora do município de residência"); axs[1].set_ylabel("%")
fig.tight_layout(); fig.savefig(FIG / "06_infeccao_notificacao.png", dpi=140); plt.close(fig)

# ------------------------------------------------------------ 6. Dengue vs Chikungunya por UF
chik = df[df.CLASSI_FIN == "Chikungunya"]
chik_uf = chik.groupby((chik.ID_MN_RESI // 10000).map(UF_SIGLA)).size()
pop_uf_total = pd.Series(uf.pop_anos.values, index=uf.index)
comp = pd.DataFrame({"Dengue": uf["incidência_média_anual"], "Chikungunya": chik_uf / pop_uf_total * 1e5}).fillna(0)
comp.round(1).to_csv(RES / "dengue_vs_chik_uf.csv")
log("\nChikungunya – incidência média anual por UF (por 100 mil):", comp.Chikungunya.round(1).sort_values(ascending=False).head(10).to_dict())
fig, ax = plt.subplots(figsize=(8, 7))
ax.scatter(comp.Dengue, comp.Chikungunya, s=60, c=uf.regiao.map(cores_reg))
for s, r in comp.iterrows():
    ax.annotate(s, (r.Dengue, r.Chikungunya), textcoords="offset points", xytext=(4, 3), fontsize=9)
ax.set_xlabel("Dengue: casos por 100 mil hab./ano"); ax.set_ylabel("Chikungunya: casos por 100 mil hab./ano")
ax.set_title("Dengue vs Chikungunya por UF (cores = região)")
fig.tight_layout(); fig.savefig(FIG / "07_dengue_vs_chik.png", dpi=140); plt.close(fig)
out.close()
