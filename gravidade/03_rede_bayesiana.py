"""ETAPA 3 – Rede Bayesiana para a internação por dengue.

- Estrutura: HillClimbSearch + BIC, com o treino inteiro.
  Proibido: qualquer aresta apontando para sexo ou faixa etária.
  Obrigatório: sexo → gestação e gestação → internação (gestantes são grupo de risco
  para formas graves, e a EDA mostrou o dobro de internação entre elas).
- Parâmetros: BayesianEstimator com priori BDeu.
- Probabilidades: P(internação | todas as features), calculada pelo cobertor de Markov
  do alvo (todas as features são observadas; "Ignorado" é um estado). O desfecho
  nunca entra como evidência.
  Treino: out-of-fold (5 folds, parâmetros reajustados em cada fold com a estrutura fixa).
  Validação e teste: RB ajustada no treino inteiro.

Saída: data/gravidade/rb_probs_*.parquet, resultados/03_*.{json,txt}, figuras/03_grafo_rb.png
"""
import os
import sys
# A busca de estrutura desempata pela ordem de iteração de conjuntos, que depende da
# semente de hash do Python. Fixá-la torna a estrutura reprodutível entre execuções.
if os.environ.get("PYTHONHASHSEED") != "0":
    os.environ["PYTHONHASHSEED"] = "0"
    os.execv(sys.executable, [sys.executable] + sys.argv)
import json
import time
import warnings
import numpy as np
import pandas as pd
import networkx as nx
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score, average_precision_score
from pgmpy.estimators import HillClimbSearch, BayesianEstimator
from pgmpy.causal_discovery import ExpertKnowledge
from pgmpy.models import DiscreteBayesianNetwork
from comum import ALVO, SEED, DADOS, RES, FIG

warnings.filterwarnings("ignore")
MAX_PAIS = 5                # escolhido na validação: AUC 0,672 (3), 0,712 (5), 0,711 (7)
ESS = 10                   # tamanho amostral equivalente da priori BDeu

feats = json.load(open(DADOS / "features.json"))
cols = feats + [ALVO]
treino = pd.read_parquet(DADOS / "treino.parquet")
val = pd.read_parquet(DADOS / "validacao.parquet")
teste = pd.read_parquet(DADOS / "teste.parquet")
estados = {c: sorted(pd.concat([treino[c], val[c], teste[c]]).unique().tolist()) for c in cols}

# ------------------------------------------------------------ estrutura
proibidas = [(v, alvo) for alvo in ("sexo", "faixa_etaria") for v in cols if v != alvo]
obrigatorias = [("sexo", "gestacao"), ("gestacao", ALVO)]
t0 = time.time()
dag = HillClimbSearch(treino[cols]).estimate(
    scoring_method="bic-d", max_indegree=MAX_PAIS, show_progress=False,
    expert_knowledge=ExpertKnowledge(forbidden_edges=proibidas, required_edges=obrigatorias))
arestas = sorted(dag.edges())
print(f"Estrutura: {len(arestas)} arestas em {time.time()-t0:.0f}s")
modelo_base = DiscreteBayesianNetwork(arestas)
modelo_base.add_nodes_from(cols)
cobertor = sorted(modelo_base.get_markov_blanket(ALVO))
print("Cobertor de Markov da internação:", cobertor)


def ajustar(dados):
    m = DiscreteBayesianNetwork(arestas)
    m.add_nodes_from(cols)
    est = BayesianEstimator(m, dados[cols], state_names=estados)
    m.add_cpds(*est.get_parameters(prior_type="BDeu", equivalent_sample_size=ESS))
    return m


def prob_internacao(m, dados):
    """P(ALVO = sim | features) somando os fatores do cobertor de Markov, vetorizado."""
    logp = np.zeros((len(dados), len(estados[ALVO])))
    for cpd in m.get_cpds():
        if ALVO not in cpd.variables:
            continue
        idx_por_var = {v: dados[v].map({s: i for i, s in enumerate(cpd.state_names[v])}).to_numpy()
                       for v in cpd.variables if v != ALVO}
        for k, estado in enumerate(estados[ALVO]):
            pos = cpd.state_names[ALVO].index(estado)
            idx = tuple(np.full(len(dados), pos) if v == ALVO else idx_por_var[v] for v in cpd.variables)
            logp[:, k] += np.log(cpd.values[idx])
    logp -= logp.max(axis=1, keepdims=True)
    p = np.exp(logp); p /= p.sum(axis=1, keepdims=True)
    return p[:, estados[ALVO].index("sim")]

# ------------------------------------------------------------ out-of-fold no treino
oof = np.zeros(len(treino))
for i, (a, b) in enumerate(StratifiedKFold(5, shuffle=True, random_state=SEED).split(treino, treino[ALVO])):
    oof[b] = prob_internacao(ajustar(treino.iloc[a]), treino.iloc[b])
    print(f"fold {i+1}/5 ok")
final = ajustar(treino)
p_val, p_te = prob_internacao(final, val), prob_internacao(final, teste)

for nome, d, p in [("treino", treino, oof), ("validacao", val, p_val), ("teste", teste, p_te)]:
    pd.DataFrame({"p_rb": p}).to_parquet(DADOS / f"rb_probs_{nome}.parquet", index=False)

y = lambda d: (d[ALVO] == "sim").astype(int)
linhas = [f"Arestas ({len(arestas)}): {arestas}", f"Cobertor de Markov de {ALVO}: {cobertor}",
          f"Pais de {ALVO}: {sorted(final.get_parents(ALVO))} | filhos: {sorted(final.get_children(ALVO))}"]
for nome, d, p in [("treino (OOF)", treino, oof), ("validacao", val, p_val), ("teste", teste, p_te)]:
    linhas.append(f"{nome}: AUC-ROC {roc_auc_score(y(d), p):.4f} | AUC-PR {average_precision_score(y(d), p):.4f}")
cpd_alvo = final.get_cpds(ALVO)
linhas.append(f"P(internação | gestação), quando a internação tem só esse pai, ou a CPD completa:\n{cpd_alvo}")
open(RES / "03_resumo.txt", "w").write("\n".join(map(str, linhas)))
print("\n".join(map(str, linhas[:5])))
json.dump({"arestas": arestas, "cobertor": cobertor}, open(RES / "03_estrutura.json", "w"), indent=1, ensure_ascii=False)

# ------------------------------------------------------------ figura do grafo
G = nx.DiGraph(arestas); G.add_nodes_from(cols)
cores = ["#E07A2E" if n == ALVO else "#9CC3E6" if n in cobertor else "#DDDDDD" for n in G.nodes]
pos = nx.kamada_kawai_layout(G)
fig, ax = plt.subplots(figsize=(15, 11))
nx.draw_networkx(G, pos, ax=ax, node_color=cores, node_size=2300, font_size=8, arrowsize=14,
                 edge_color="#555555", width=1.1)
ax.set_title("Rede Bayesiana (HillClimbSearch + BIC). Laranja: internação; azul: cobertor de Markov", fontsize=13)
ax.axis("off"); fig.tight_layout(); fig.savefig(FIG / "03_grafo_rb.png", dpi=130); plt.close(fig)

# ------------------------------------------------------------ figura do cobertor de Markov
sub = G.subgraph(cobertor + [ALVO])
pos = nx.shell_layout(sub, nlist=[[ALVO], cobertor])
fig, ax = plt.subplots(figsize=(10, 8))
nx.draw_networkx(sub, pos, ax=ax, node_color=["#E07A2E" if n == ALVO else "#9CC3E6" for n in sub.nodes],
                 node_size=3600, font_size=10, arrowsize=18, edge_color="#555555", width=1.4)
ax.set_title("Cobertor de Markov da internação: as variáveis que a RB usa para prever", fontsize=13)
ax.axis("off"); fig.tight_layout(); fig.savefig(FIG / "03_grafo_cobertor.png", dpi=130); plt.close(fig)
