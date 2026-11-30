"""ETAPA 4 – Rede Neural (RB → RN) e linhas de base.

Modelos comparados no teste (2020):
  1. RB sozinha                  – P(internação) da Rede Bayesiana (etapa 3)
  2. Regressão logística         – features one-hot, pesos de classe balanceados
  3. RN sem RB                   – MLP com as features one-hot
  4. RN + RB (proposta)          – MLP com as features one-hot + probabilidade da RB
Desbalanceamento: pesos de classe ("balanced") via sample_weight.
Early stopping: perda (log loss ponderada) na validação separada; paciência de 4 épocas.
Limiar de decisão: escolhido na validação (máximo do índice de Youden) e só então
aplicado ao teste. Calibração: os pesos de classe inflam as probabilidades, então a
curva e o Brier são mostrados também após recalibração isotônica ajustada na validação.

Saída: resultados/04_metricas.csv, figuras/04_*.png, data/gravidade/predicoes_teste.parquet
"""
import copy
import json
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.neural_network import MLPClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.isotonic import IsotonicRegression
from sklearn.calibration import calibration_curve
from sklearn.metrics import (roc_auc_score, average_precision_score, roc_curve, precision_recall_curve,
                             brier_score_loss, log_loss)
from sklearn.utils.class_weight import compute_sample_weight
from comum import ALVO, SEED, DADOS, RES, FIG, auc_ic

warnings.filterwarnings("ignore")
rng = np.random.default_rng(SEED)
feats = json.load(open(DADOS / "features.json"))
partes = {n: pd.read_parquet(DADOS / f"{n}.parquet") for n in ("treino", "validacao", "teste")}
rb = {n: pd.read_parquet(DADOS / f"rb_probs_{n}.parquet").p_rb.to_numpy() for n in partes}
y = {n: (d[ALVO] == "sim").astype(int).to_numpy() for n, d in partes.items()}
cats = {c: sorted(pd.concat([d[c] for d in partes.values()]).unique()) for c in feats}


def onehot(d):
    return pd.get_dummies(pd.DataFrame({c: pd.Categorical(d[c], categories=cats[c]) for c in feats}),
                          dtype=np.float32).to_numpy()


def feats_rb(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.column_stack([p, np.log(p / (1 - p))]).astype(np.float32)


X = {n: onehot(d) for n, d in partes.items()}
mu_l, sd_l = feats_rb(rb["treino"])[:, 1].mean(), feats_rb(rb["treino"])[:, 1].std()
def com_rb(n):
    f = feats_rb(rb[n]); f[:, 1] = (f[:, 1] - mu_l) / sd_l    # padronização ajustada no treino
    return np.hstack([X[n], f])
X_rb = {n: com_rb(n) for n in partes}
w_tr = compute_sample_weight("balanced", y["treino"])
w_va = compute_sample_weight("balanced", y["validacao"])


def treinar_rn(Xtr, Xva, nome, max_epocas=40, paciencia=4):
    rn = MLPClassifier(hidden_layer_sizes=(64, 32), alpha=1e-4, batch_size=2048, learning_rate_init=1e-3,
                       random_state=SEED)
    melhor, melhor_perda, sem_melhora, hist = None, np.inf, 0, []
    for ep in range(max_epocas):
        ordem = rng.permutation(len(Xtr))
        rn.partial_fit(Xtr[ordem], y["treino"][ordem], sample_weight=w_tr[ordem], classes=[0, 1])
        perda = log_loss(y["validacao"], rn.predict_proba(Xva)[:, 1], sample_weight=w_va)
        hist.append(perda)
        if perda < melhor_perda - 1e-4:
            melhor, melhor_perda, sem_melhora = copy.deepcopy(rn), perda, 0
        else:
            sem_melhora += 1
        print(f"{nome} época {ep+1}: perda val {perda:.4f}")
        if sem_melhora >= paciencia:
            break
    return melhor, hist


rn_sem, hist_sem = treinar_rn(X["treino"], X["validacao"], "RN sem RB")
rn_com, hist_com = treinar_rn(X_rb["treino"], X_rb["validacao"], "RN + RB")
lr = LogisticRegression(class_weight="balanced", max_iter=2000, random_state=SEED).fit(X["treino"], y["treino"])

pred = {  # probabilidades brutas na validação e no teste
    "RB sozinha": (rb["validacao"], rb["teste"]),
    "Regressão logística": (lr.predict_proba(X["validacao"])[:, 1], lr.predict_proba(X["teste"])[:, 1]),
    "RN sem RB": (rn_sem.predict_proba(X["validacao"])[:, 1], rn_sem.predict_proba(X["teste"])[:, 1]),
    "RN + RB": (rn_com.predict_proba(X_rb["validacao"])[:, 1], rn_com.predict_proba(X_rb["teste"])[:, 1]),
}

yv, yt = y["validacao"], y["teste"]
linhas, saida, limiares = [], partes["teste"][["raca", "sexo", "faixa_etaria", "regiao"]].copy(), {}
saida["y"] = yt
for nome, (pv, pt) in pred.items():
    fpr, tpr, thr = roc_curve(yv, pv)
    lim = float(thr[np.argmax(tpr - fpr)])                     # Youden na validação
    iso = IsotonicRegression(out_of_bounds="clip").fit(pv, yv)  # recalibração na validação
    pt_cal = iso.predict(pt)
    prev = (pt >= lim).astype(int)
    vp, fp = int(((prev == 1) & (yt == 1)).sum()), int(((prev == 1) & (yt == 0)).sum())
    vn, fn = int(((prev == 0) & (yt == 0)).sum()), int(((prev == 0) & (yt == 1)).sum())
    auc = roc_auc_score(yt, pt)
    lo, hi = auc_ic(auc, yt.sum(), (1 - yt).sum())
    linhas.append({"modelo": nome, "AUC-ROC": auc, "AUC-ROC IC inf": lo, "AUC-ROC IC sup": hi,
                   "AUC-PR": average_precision_score(yt, pt), "limiar (validação)": lim,
                   "sensibilidade": vp / (vp + fn), "especificidade": vn / (vn + fp), "VPP": vp / (vp + fp),
                   "VPN": vn / (vn + fn), "Brier (bruto)": brier_score_loss(yt, pt),
                   "Brier (recalibrado)": brier_score_loss(yt, pt_cal)})
    limiares[nome] = lim
    chave = nome.replace(" ", "_").replace("+", "mais").lower()
    saida[f"p_{chave}"], saida[f"pcal_{chave}"] = pt, pt_cal

met = pd.DataFrame(linhas).set_index("modelo")
met.round(4).to_csv(RES / "04_metricas.csv")
prev_teste = yt.mean()
with open(RES / "04_resumo.txt", "w") as f:
    for l in [f"Prevalência de internação no teste (2020): {prev_teste*100:.2f}% | Brier de referência "
              f"(prever sempre a prevalência): {prev_teste*(1-prev_teste):.4f}",
              f"Épocas: RN sem RB {len(hist_sem)}, RN + RB {len(hist_com)}", met.round(4).to_string()]:
        print(l); print(l, file=f)
saida.to_parquet(DADOS / "predicoes_teste.parquet", index=False)
json.dump(limiares, open(RES / "04_limiares.json", "w"), indent=1, ensure_ascii=False)

# ------------------------------------------------------------ figuras
cores = {"RB sozinha": "#7A8A90", "Regressão logística": "#2F6690", "RN sem RB": "#9CC3E6", "RN + RB": "#E07A2E"}
fig, axs = plt.subplots(1, 2, figsize=(13, 5.5))
for nome, (_, pt) in pred.items():
    fpr, tpr, _ = roc_curve(yt, pt); axs[0].plot(fpr, tpr, color=cores[nome], label=f"{nome} ({met.loc[nome,'AUC-ROC']:.3f})")
    pr, rc, _ = precision_recall_curve(yt, pt); axs[1].plot(rc, pr, color=cores[nome], label=f"{nome} ({met.loc[nome,'AUC-PR']:.3f})")
axs[0].plot([0, 1], [0, 1], "--", color="gray"); axs[0].set_xlabel("1 − especificidade"); axs[0].set_ylabel("Sensibilidade")
axs[0].set_title("Curva ROC no teste (2020)"); axs[0].legend(fontsize=9)
axs[1].axhline(prev_teste, ls="--", color="gray"); axs[1].set_xlabel("Sensibilidade (recall)"); axs[1].set_ylabel("VPP (precisão)")
axs[1].set_title("Curva precisão–recall no teste (2020)"); axs[1].legend(fontsize=9)
fig.tight_layout(); fig.savefig(FIG / "04_roc_pr.png", dpi=130); plt.close(fig)

fig, axs = plt.subplots(1, 2, figsize=(13, 5.5))
for ax, cal, titulo in [(axs[0], False, "Probabilidades brutas (com pesos de classe)"),
                        (axs[1], True, "Após recalibração isotônica (validação)")]:
    for nome, (pv, pt) in pred.items():
        p = IsotonicRegression(out_of_bounds="clip").fit(pv, yv).predict(pt) if cal else pt
        obs, prev = calibration_curve(yt, p, n_bins=10, strategy="quantile")
        ax.plot(prev, obs, marker="o", color=cores[nome], label=nome)
    lim_ax = 1 if not cal else max(0.3, ax.get_xlim()[1])
    ax.plot([0, lim_ax], [0, lim_ax], "--", color="gray"); ax.set_title(titulo)
    ax.set_xlabel("Probabilidade prevista (média do decil)"); ax.set_ylabel("Proporção observada"); ax.legend(fontsize=9)
fig.tight_layout(); fig.savefig(FIG / "04_calibracao.png", dpi=130); plt.close(fig)

fig, ax = plt.subplots(figsize=(7, 4))
ax.plot(range(1, len(hist_sem) + 1), hist_sem, marker="o", label="RN sem RB", color="#9CC3E6")
ax.plot(range(1, len(hist_com) + 1), hist_com, marker="o", label="RN + RB", color="#E07A2E")
ax.set_xlabel("Época"); ax.set_ylabel("Log loss ponderada (validação)"); ax.set_title("Early stopping"); ax.legend()
fig.tight_layout(); fig.savefig(FIG / "04_early_stopping.png", dpi=130); plt.close(fig)
