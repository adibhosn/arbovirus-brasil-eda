"""Constantes, rótulos e funções compartilhadas pelos scripts de gravidade (01 a 05).

Reaproveita a limpeza já feita no pipeline principal (src/02_preprocess.py):
remoção dos cabeçalhos repetidos, anos fora de 2013–2020 e duplicatas exatas.
"""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parent.parent
RAW_PARQUET = ROOT / "data" / "raw.parquet"
BASE = Path(__file__).resolve().parent
FIG = BASE / "figuras"
RES = BASE / "resultados"
DADOS = ROOT / "data" / "gravidade"          # fora do Git (data/ está no .gitignore)
for d in (FIG, RES, DADOS):
    d.mkdir(parents=True, exist_ok=True)

SEED = 42
ALVO = "INTERNACAO"

SINTOMAS = ["FEBRE", "MIALGIA", "CEFALEIA", "EXANTEMA", "VOMITO", "NAUSEA", "DOR_COSTAS", "CONJUNTVIT",
            "ARTRITE", "ARTRALGIA", "PETEQUIA_N", "LEUCOPENIA", "LACO", "DOR_RETRO"]
COMORB = ["DIABETES", "HEMATOLOG", "HEPATOPAT", "RENAL", "HIPERTENSA", "ACIDO_PEPT", "AUTO_IMUNE"]

# CS_SEXO foi recodificado pelos autores do dataset; o cruzamento com CS_GESTANT
# (todas as gestantes têm código 0) confirma: 0 = feminino, 1 = masculino.
SEXO = {0: "Feminino", 1: "Masculino", 2: "Ignorado", 9: "Ignorado"}
RACA = {1: "Branca", 2: "Preta", 3: "Amarela", 4: "Parda", 5: "Indígena", 9: "Ignorado"}
ORDEM_RACA = ["Branca", "Preta", "Parda", "Amarela", "Indígena", "Ignorado"]
REGIAO = {1: "N", 2: "NE", 3: "SE", 4: "S", 5: "CO"}
FAIXAS = [-1, 1, 9, 19, 39, 59, 79, 200]
ROT_FAIXAS = ["<2", "2-9", "10-19", "20-39", "40-59", "60-79", "80+"]


def carregar_base():
    """Todas as notificações válidas e sem duplicatas, com colunas derivadas."""
    df = pd.read_parquet(RAW_PARQUET)
    df = df[df.CLASSI_FIN.isin(["Dengue", "Chikungunya", "Discarded/Inconclusive"])]
    df = df[df.NU_ANO.between(2013, 2020)].drop_duplicates().reset_index(drop=True)
    df["sexo"] = df.CS_SEXO.map(SEXO).fillna("Ignorado")
    df["raca"] = df.CS_RACA.map(RACA).fillna("Ignorado")
    df["idade"] = df.NU_IDADE_N.where(df.NU_IDADE_N.between(0, 110))
    df["faixa_etaria"] = pd.cut(df.idade, FAIXAS, labels=ROT_FAIXAS).astype(object).fillna("Ignorado").astype(str)
    df["regiao"] = (df.SG_UF_NOT // 10).map(REGIAO).fillna("Ignorado")
    df["ficha_clinica"] = df[SINTOMAS + COMORB].ne(9).all(axis=1)
    df["ano"] = df.NU_ANO.astype(int)
    return df


def wilson(k, n, z=1.96):
    """IC 95% de Wilson para uma proporção. Aceita escalares ou arrays."""
    k, n = np.asarray(k, float), np.asarray(n, float)
    with np.errstate(invalid="ignore", divide="ignore"):
        p = k / n
        den = 1 + z**2 / n
        centro = (p + z**2 / (2 * n)) / den
        meia = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / den
    return p, centro - meia, centro + meia


def taxa_por_grupo(df, grupo, evento, conhecido):
    """Taxa de `evento` entre os registros com desfecho `conhecido`, por grupo, com IC 95%."""
    d = df[conhecido]
    g = d.groupby(grupo, observed=True)[evento].agg(["sum", "size"]).rename(columns={"sum": "eventos", "size": "n"})
    g["taxa"], g["ic_inf"], g["ic_sup"] = wilson(g.eventos, g.n)
    return g


def qui_quadrado(df, grupo, evento, conhecido):
    tab = pd.crosstab(df.loc[conhecido, grupo], df.loc[conhecido, evento])
    chi2, p, gl, _ = stats.chi2_contingency(tab)
    return chi2, p, gl


def cramers_v(x, y):
    tab = pd.crosstab(x, y)
    chi2 = stats.chi2_contingency(tab, correction=False)[0]
    n = tab.values.sum()
    r, k = tab.shape
    return np.sqrt(chi2 / n / max(1, min(r - 1, k - 1)))


def auc_ic(auc, n_pos, n_neg, z=1.96):
    """IC 95% da AUC pelo método de Hanley e McNeil (1982)."""
    q1, q2 = auc / (2 - auc), 2 * auc**2 / (1 + auc)
    se = np.sqrt((auc * (1 - auc) + (n_pos - 1) * (q1 - auc**2) + (n_neg - 1) * (q2 - auc**2)) / (n_pos * n_neg))
    return auc - z * se, auc + z * se


def grupo_escolaridade(s):
    m = {0: "Até fund. incompleto", 1: "Até fund. incompleto", 2: "Até fund. incompleto", 3: "Até fund. incompleto",
         4: "Fund. completo", 5: "Fund. completo", 6: "Médio completo ou mais", 7: "Médio completo ou mais",
         8: "Médio completo ou mais", 9: "Ignorado", 10: "Não se aplica"}
    return s.map(m).fillna("Ignorado")


def grupo_gestacao(s):
    m = {1: "Sim", 2: "Sim", 3: "Sim", 4: "Sim", 5: "Não", 6: "Não se aplica", 9: "Ignorado"}
    return s.map(m).fillna("Ignorado")
