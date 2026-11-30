"""ETAPA 2 – Pré-processamento para o modelo de gravidade (internação por dengue).

População: casos confirmados de Dengue com ficha clínica preenchida e internação
conhecida (HOSPITALIZ 1 = sim, 2 = não), notificados de 2015 a 2020.
- Raça/cor sai das features e fica na coluna separada `raca`, usada só na etapa 5.
- Divisão temporal ANTES de qualquer ajuste: teste = 2020; 2015–2019 = treino,
  do qual 15% (estratificado) vira validação para early stopping e limiar.
- Contínuas discretizadas por cortes clínicos fixos (nada é ajustado aos dados).
- "Ignorado" é uma categoria própria; nada é imputado.
- Fora (vazamento ou pós-notificação): exames, evolução, encerramento, investigação,
  classificação final, identificadores e ano.

Saída: data/gravidade/{treino,validacao,teste}.parquet e resultados/02_resumo.txt
"""
import json
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from comum import (carregar_base, grupo_escolaridade, grupo_gestacao, SINTOMAS, COMORB, ALVO, SEED, DADOS, RES)

df = carregar_base()
pop = df[(df.CLASSI_FIN == "Dengue") & df.ficha_clinica & df.HOSPITALIZ.isin([1, 2]) & df.ano.between(2015, 2020)]
pop = pop.reset_index(drop=True)

X = pd.DataFrame(index=pop.index)
X["sexo"] = pop.sexo
X["gestacao"] = grupo_gestacao(pop.CS_GESTANT)
X["faixa_etaria"] = pop.faixa_etaria
X["escolaridade"] = grupo_escolaridade(pop.CS_ESCOL_N)
X["regiao"] = pop.regiao
X["trimestre"] = "T" + ((pop.DT_NOTIFIC.dt.month - 1) // 3 + 1).astype("Int64").astype(str)
dias = (pop.DT_NOTIFIC - pop.DT_SIN_PRI).dt.days
X["dias_sintoma"] = pd.cut(dias.where(dias.between(0, 30)), [-1, 1, 3, 6, 30],
                           labels=["0-1", "2-3", "4-6", "7+"]).astype(object).fillna("Ignorado").astype(str)
for c in SINTOMAS + COMORB:          # ficha preenchida: só 1 = sim e 2 = não
    X[c] = np.where(pop[c] == 1, "sim", "nao")
X[ALVO] = np.where(pop.HOSPITALIZ == 1, "sim", "nao")
X["raca"] = pop.raca                 # NÃO é feature: só para a auditoria de equidade
X["ano"] = pop.ano

teste = X[X.ano == 2020]
anterior = X[X.ano <= 2019]
idx_tr, idx_va = train_test_split(anterior.index, test_size=0.15, stratify=anterior[ALVO], random_state=SEED)
partes = {"treino": anterior.loc[idx_tr], "validacao": anterior.loc[idx_va], "teste": teste}
for nome, d in partes.items():
    d.reset_index(drop=True).to_parquet(DADOS / f"{nome}.parquet", index=False)

features = [c for c in X.columns if c not in (ALVO, "raca", "ano")]
json.dump(features, open(DADOS / "features.json", "w"), indent=1)
with open(RES / "02_resumo.txt", "w") as f:
    for linha in [f"População do modelo: {len(pop):,} casos (internação: {(X[ALVO]=='sim').mean()*100:.2f}%)",
                  f"Features ({len(features)}): {features}",
                  *[f"{n}: {len(d):,} registros, internação {(d[ALVO]=='sim').mean()*100:.2f}%, anos {sorted(d.ano.unique())}"
                    for n, d in partes.items()],
                  "Categorias por feature: " + json.dumps({c: sorted(X[c].unique().tolist()) for c in features[:8]},
                                                         ensure_ascii=False)]:
        print(linha); print(linha, file=f)
