"""
Gráficos da apresentação final (deck = relatório do projeto), no estilo do
modelo NOVA IMS usado no deck e com as regras IBCS da W8.

Cada gráfico sai do código e não de números escritos à mão: lê os dados de
treino, as previsões out-of-fold do v1 (reports/oof_v1.csv), os relatórios em
reports/ e o modelo gravado (models/v1). O teste (D13) não é lido, com duas exceções
assinaladas: os descritivos dos slides 3 e 4 (todas as altas, sem modelo) e o slide 7,
que usa o relatório da avaliação única (reports/test_results_v1.json).

Um ficheiro por gráfico do deck: S03, S04, S07, S08 = slides 3, 4, 7 e 8 (desenhados
no PowerPoint a partir destes PNG e de deck_numbers.json); A9 = anexo A9; os restantes
são as imagens inseridas no deck tal como saem daqui.

Estilo (igual ao deck):
- preto = valor medido (AC); cinzento claro = contexto (ao acaso, restantes);
- verde = destaque (o modelo escolhido, o que fica na lista);
- verde/vermelho só nas variações (Δ) melhor/pior; azul = variação neutra;
- tracejado = previsto (FC); rótulos diretos, sem eixo de valores nem grelha;
- título, "quem / o quê / quando" e fonte ficam no diapositivo, não na imagem.

Correr a partir da raiz do repositório (escreve em reports/figures/deck/):
    python -m src.deck_figures

Nos notebooks, cada gráfico aparece a seguir ao resultado de onde vem: importam a função
daqui e desenham-na dentro de `with deck_style():` (o estilo do deck só vale nesse bloco).
"""

import json
from contextlib import contextmanager
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.data.population import follow_up_eligible
from src.features.build import model_frame
from src.models.evaluate import calibration_table, metrics_by_group
from src.models.threshold import rank_baseline_at_k
from src.models.train import MODEL_DIR, load_model
from src.pipeline import PROCESSED, SPLITS, read_processed
from src.viz import BAND, BLUE, CONTEXT, FONT, GREEN, GREEN_TEXT, INK, MID, RED, num, pct, report_page

OUT = Path("reports/figures/deck")
NUMBERS = Path("reports/deck_numbers.json")
OOF = Path("reports/oof_v1.csv")

# Paleta do modelo NOVA IMS do deck.
# Paleta e letra: as de src/viz.py (um só estilo para relatório, EDA e deck).
CAPACITY = 0.30  # D26 (10% e 20%: sensibilidade)
AGE_BANDS = ["Menos de 40 anos", "40–59 anos", "60–79 anos", "80 ou mais anos"]

# Destino da alta: nomes curtos em português (como no deck) e se fica na lista (D21).
DEST = {
    "Discharged to home": "Casa (sem apoio)",
    "Discharged/transferred to SNF": "Lar com enfermagem (SNF)",
    "Discharged/transferred to another rehab fac including rehab units of a hospital .": "Reabilitação",
    "Discharged/transferred to home with home health service": "Apoio domiciliário",
    "Discharged/transferred to another short term hospital": "Outro hospital",
    "Discharged/transferred to another type of inpatient care institution": "Outra instituição",
}
FEATURE_LABELS = {
    "number_inpatient": "Internamentos no ano anterior",
    "discharge_disposition_id_desc": "Destino da alta",
    "payer_code": "Pagador",
    "medical_specialty": "Especialidade",
    "n_visits_prior": "Visitas no ano anterior",
    "diag_1_group": "Diagnóstico principal",
    "number_emergency": "Idas à urgência no ano anterior",
    "number_diagnoses": "Diagnósticos registados",
    "age_band": "Idade",
}
MODEL_ROWS = [  # (modelo em experiments.csv, rótulo)
    ("random", "Ao acaso"),
    ("rank_inpatient", "Regra: internamentos anteriores"),
    ("logreg", "Regressão logística"),
    ("random_forest", "Random forest"),
    ("kumo_tabular_small ctx=55k", "Kumo Tabular (Hugging Face)"),
    ("hist_gradient_boosting", "HistGradientBoosting (v1)"),
]


def set_deck_style():
    """Arial (corpo do deck), sem grelha nem molduras, letra para ler num ecrã."""
    mpl.rcParams.update(
        {
            "font.family": "Arial",
            "font.size": FONT,
            "axes.grid": False,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.spines.bottom": False,
            "axes.edgecolor": INK,
            "xtick.color": INK,
            "ytick.color": INK,
            "text.color": INK,
            "savefig.dpi": 220,
            "savefig.bbox": "tight",
            "savefig.pad_inches": 0.05,
            "hatch.linewidth": 0.8,
        }
    )


@contextmanager
def deck_style():
    """Estilo do deck só dentro do bloco `with` (nos notebooks não muda os outros gráficos)."""
    with mpl.rc_context():
        set_deck_style()
        yield


def load_train() -> pd.DataFrame:
    """Só as altas de treino (D13), pela mesma ordem de load_model_data(), com a
    previsão out-of-fold do v1 e a marca de elegível (D21). O teste não é lido."""
    df = read_processed(PROCESSED).merge(
        pd.read_csv(SPLITS)[["encounter_id", "split", "fold"]], on="encounter_id", validate="1:1"
    )
    train = df[df["split"].eq("train")].reset_index(drop=True)
    oof = pd.read_csv(OOF)["oof_score"]
    assert len(oof) == len(train), "oof_v1.csv não tem uma linha por alta de treino"
    train["oof"] = oof.to_numpy()
    train["eligible"] = follow_up_eligible(train).to_numpy()
    return train


def _hbars(ax, labels, values, colors, texts, xmax=None, height=0.62, edge=None, hatch=None):
    """Barras horizontais com o valor escrito no fim (sem eixo de valores)."""
    y = np.arange(len(values))
    bars = ax.barh(y, values, color=colors, height=height, edgecolor=edge, hatch=hatch, linewidth=0.8)
    ax.set_yticks(y, labels)
    ax.invert_yaxis()
    ax.tick_params(axis="y", length=0)
    ax.xaxis.set_visible(False)
    xmax = xmax or max(values) * 1.2
    ax.set_xlim(0, xmax)
    for b, t in zip(bars, texts):
        ax.annotate(
            t,
            (b.get_width(), b.get_y() + b.get_height() / 2),
            xytext=(4, 0),
            textcoords="offset points",
            va="center",
            fontsize=FONT,
            fontweight="bold",
        )
    return bars


# --- Problema: para onde iria a lista sem a regra D21 -------------------------------------------


def fig_destinos(tr: pd.DataFrame, k: float = CAPACITY):
    """Destino das altas no top k% de todas as altas de treino, antes de D21."""
    top = tr["oof"] >= np.quantile(tr["oof"], 1 - k)
    d = tr.loc[top]
    name = d["discharge_disposition_id_desc"].map(DEST)
    name = name.where(name.notna(), np.where(d["eligible"], "Outros, ficam na lista", "Outros, saem da lista"))
    share = name.value_counts(normalize=True).sort_values(ascending=False)
    out_list = 1 - d["eligible"].mean()
    rest = float(share[["Outros, ficam na lista", "Outros, saem da lista"]].sum())
    stays = {"Casa (sem apoio)", "Outros, ficam na lista"}
    fig, ax = plt.subplots(figsize=(7.2, 4.0))
    _hbars(
        ax,
        list(share.index),
        list(share.values),
        [GREEN if s in stays else INK for s in share.index],
        [pct(v, 0) for v in share.values],
    )
    return fig, {
        "k": k,
        "n_top": int(top.sum()),
        "pct_fora_da_lista": out_list,
        "pct_casa": float(share["Casa (sem apoio)"]),
        "pct_outros": rest,
        "partes": {k_: float(v) for k_, v in share.items()},
        "n_train": len(tr),
        "n_eligible": int(tr["eligible"].sum()),
        "pct_eligible": float(tr["eligible"].mean()),
        "base_rate_eligible": float(tr.loc[tr["eligible"], "target"].mean()),
    }


# --- Prova: dados (fuga por contagem de encontros) ------------------------------------------------


def fig_fuga(tr: pd.DataFrame):
    """Taxa de readmissão <30 dias pelo nº de encontros do doente no dataset:
    a contagem inclui o próprio regresso, por isso não se sabe na alta (D12)."""
    n_enc = tr.groupby("patient_nbr")["encounter_id"].transform("size")
    grp = pd.cut(n_enc, [0, 1, 2, np.inf], labels=["1 encontro", "2 encontros", "3 ou mais"])
    rate = tr.groupby(grp, observed=True)["target"].mean()
    share = grp.value_counts(normalize=True).reindex(rate.index)
    fig, ax = plt.subplots(figsize=(6.2, 2.9))
    _hbars(
        ax,
        list(rate.index),
        list(rate.values),
        [CONTEXT, CONTEXT, INK],
        [pct(v, 1) for v in rate.values],
        xmax=rate.max() * 1.3,
    )
    return fig, {
        "taxa_1": float(rate.iloc[0]),
        "taxa_2": float(rate.iloc[1]),
        "taxa_3mais": float(rate.iloc[2]),
        "pct_altas_1": float(share.iloc[0]),
        "pct_altas_3mais": float(share.iloc[2]),
    }


# --- Prova: modelo contra a regra à mesma capacidade -----------------------------------------------


def capacity_numbers(tr: pd.DataFrame, k: float) -> dict:
    """Readmissões encontradas a k% das altas elegíveis: modelo, regra e acaso."""
    e = tr[tr["eligible"]]
    y, s = e["target"].to_numpy(), e["oof"].to_numpy()
    flag = s >= np.quantile(s, 1 - k)
    tp, pos = int(y[flag].sum()), int(y.sum())
    rule = rank_baseline_at_k(y, e["number_inpatient"].to_numpy(), k)
    rule_found = rule["recall_mean"] * pos
    return {
        "k": k,
        "n": len(e),
        "contactos": int(flag.sum()),
        "positivos": pos,
        "modelo": tp,
        "regra": float(rule_found),
        "acaso": k * pos,
        "recall_modelo": tp / pos,
        "recall_regra": float(rule["recall_mean"]),
        "precisao_modelo": tp / flag.sum(),
        "precisao_regra": float(rule["precision_mean"]),
        "delta": tp - rule_found,
        "por_1000_modelo": 1000 * tp / len(e),
        "por_1000_regra": 1000 * rule_found / len(e),
        "por_1000_acaso": 1000 * k * pos / len(e),
    }


def fig_modelo_vs_regra(c: dict):
    """AC por método e Δ face à regra, na mesma escala (CH 4.1)."""
    labels = ["Modelo v1", "Regra: internamentos anteriores", "Ao acaso"]
    vals = np.array([c["modelo"], c["regra"], c["acaso"]])
    delta = vals - c["regra"]
    lim = vals.max() * 1.22
    d_lo, d_hi = delta.min() * 1.35, max(delta.max(), 0) * 1.6 + 60
    fig, (ax, axd) = plt.subplots(
        1, 2, figsize=(9.2, 3.4), gridspec_kw={"width_ratios": [lim, d_hi - d_lo], "wspace": 0.05}
    )
    _hbars(ax, labels, vals, [GREEN, INK, CONTEXT], [num(v) for v in vals], xmax=lim)
    ax.set_title("AC", loc="left", fontsize=FONT - 1, color=MID)
    y = np.arange(3)
    axd.barh(y, delta, color=[GREEN if d > 0 else RED for d in delta], height=0.62)
    axd.invert_yaxis()
    axd.axvline(0, color=INK, lw=1)
    axd.set_xlim(d_lo, d_hi)
    axd.set_yticks([])
    axd.xaxis.set_visible(False)
    axd.spines["left"].set_visible(False)
    for yi, d in zip(y, delta):
        if abs(d) < 0.5:
            continue
        axd.annotate(
            num(d, sign=True),
            (d, yi),
            xytext=(4 if d > 0 else -4, 0),
            textcoords="offset points",
            va="center",
            ha="left" if d > 0 else "right",
            fontsize=FONT,
            fontweight="bold",
        )
    axd.set_title("Δ face à regra", loc="left", fontsize=FONT - 1, color=MID)
    return fig


# --- Prova: matriz de confusão ------------------------------------------------------------------


def confusion(y, s, t) -> dict:
    """Matriz com o corte t (previsto positivo = risco ≥ t = follow-up) e as
    métricas da aula 08 (Evaluation Metrics): accuracy, error rate, precisão,
    recall, especificidade, F1 e balanced accuracy."""
    y, flag = np.asarray(y), np.asarray(s) >= t
    tp, fp = int((flag & (y == 1)).sum()), int((flag & (y == 0)).sum())
    fn, tn = int((~flag & (y == 1)).sum()), int((~flag & (y == 0)).sum())
    n = tp + fp + fn + tn
    recall, spec = tp / (tp + fn), tn / (fp + tn)
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "recall": recall,
        "precisao": tp / (tp + fp),
        "especificidade": spec,
        "accuracy": (tp + tn) / n,
        "error_rate": (fp + fn) / n,
        "f1": 2 * tp / (2 * tp + fp + fn),
        "balanced_accuracy": (recall + spec) / 2,
        "sinalizadas": (tp + fp) / n,
        "accuracy_sempre_nao": (fp + tn) / n,
    }


# Convenção da aula 08 (slide 53): classe real nas colunas, classe prevista nas
# linhas; TP em cima à esquerda, FP em cima à direita, FN em baixo à esquerda,
# TN em baixo à direita. Positivo = readmissão em menos de 30 dias.
CELLS = {
    (0, 0): ("tp", "TP", GREEN, INK, "readmissões\ncom follow-up"),
    (0, 1): ("fp", "FP", CONTEXT, INK, "follow-ups\nsem readmissão"),
    (1, 0): ("fn", "FN", INK, "white", "readmissões\nsem follow-up"),
    (1, 1): ("tn", "TN", "white", INK, "sem readmissão\nnem follow-up"),
}


def _matrix(ax, m: dict, fs: float, show_labels: bool = True):
    """Desenha a matriz 2×2 em ax, com o cabeçalho da aula (Classe real / Prevista)."""
    for (r, c), (key, code, face, txt, lab) in CELLS.items():
        ax.add_patch(plt.Rectangle((c, 1 - r), 1, 1, facecolor=face, edgecolor=MID, lw=0.8))
        ax.text(c + 0.06, 2 - r - 0.1, code, ha="left", va="top", fontsize=fs - 1, fontweight="bold", color=txt)
        ax.text(
            c + 0.5,
            1 - r + (0.55 if show_labels else 0.5),
            num(m[key]),
            ha="center",
            va="center",
            fontsize=fs + 6,
            fontweight="bold",
            color=txt,
        )
        if show_labels:
            ax.text(c + 0.5, 1 - r + 0.24, lab, ha="center", va="center", fontsize=fs - 2, color=txt)
    ax.set_xlim(-0.62, 2)
    ax.set_ylim(0, 2.55)
    ax.axis("off")
    # Cabeçalhos: classe real (colunas) e classe prevista (linhas), como na aula.
    ax.text(1, 2.47, "Classe real", ha="center", va="center", fontsize=fs - 1, fontweight="bold")
    ax.text(0.5, 2.17, "Volta < 30 dias (+)", ha="center", va="center", fontsize=fs - 1)
    ax.text(1.5, 2.17, "Não volta (−)", ha="center", va="center", fontsize=fs - 1)
    ax.text(-0.56, 1.0, "Prevista", ha="center", va="center", fontsize=fs - 1, fontweight="bold", rotation=90)
    ax.text(-0.06, 1.5, "Follow-up\n(+)", ha="right", va="center", fontsize=fs - 1)
    ax.text(-0.06, 0.5, "Sem follow-up\n(−)", ha="right", va="center", fontsize=fs - 1)


def fig_confusao(m: dict):
    """Matriz do diapositivo principal (validação out-of-fold, capacidade de 30%)."""
    fig, ax = plt.subplots(figsize=(6.6, 4.3))
    _matrix(ax, m, FONT)
    return fig


def fig_confusao_anexo(m: dict, title: str):
    """Matriz pequena para o anexo, com o título e as métricas da aula por baixo."""
    fs = FONT - 3
    fig, ax = plt.subplots(figsize=(6.0, 2.6))
    _matrix(ax, m, fs, show_labels=False)
    ax.set_title(title, loc="left", fontsize=fs + 1, fontweight="bold", pad=2)
    fig.text(
        0.02,
        -0.02,
        f"Precisão {pct(m['precisao'])} · recall {pct(m['recall'])} · especificidade "
        f"{pct(m['especificidade'])} · F1 {num(m['f1'], 2)} · accuracy {pct(m['accuracy'])} · "
        f"balanced accuracy {pct(m['balanced_accuracy'])}",
        fontsize=fs - 1,
        color=INK,
        va="top",
    )
    return fig


# --- Prova: risco calibrado ---------------------------------------------------------------------


def fig_calibracao(cal: pd.DataFrame):
    """Por decil de risco: observado (AC, sólido), previsto (FC, tracejado) e ΔFC em pp."""
    labels = [f"Decil {i}" for i in cal.index]
    obs, prev = 100 * cal["observado"].to_numpy(), 100 * cal["risco_previsto"].to_numpy()
    diff = obs - prev  # ΔFC = AC − FC (IBCS)
    fig, (ax, axd) = plt.subplots(1, 2, figsize=(9.2, 4.4), gridspec_kw={"width_ratios": [4, 1.4], "wspace": 0.08})
    y = np.arange(len(cal))
    ax.barh(y - 0.19, prev, height=0.36, color="white", edgecolor=INK, hatch="////", linewidth=0.8, label="FC")
    bars = ax.barh(y + 0.19, obs, height=0.36, color=INK, label="AC")
    ax.set_yticks(y, labels)
    ax.invert_yaxis()
    ax.tick_params(axis="y", length=0)
    ax.xaxis.set_visible(False)
    ax.set_xlim(0, max(obs.max(), prev.max()) * 1.2)
    for b, v, w in zip(bars, obs, np.maximum(obs, prev)):
        ax.annotate(
            num(v, 1),
            (w, b.get_y() + b.get_height() / 2),
            xytext=(4, 0),
            textcoords="offset points",
            va="center",
            fontsize=FONT - 1,
            fontweight="bold",
        )
    ax.set_title("FC (tracejado) · AC (sólido), em %", loc="left", fontsize=FONT - 1, color=MID)
    lim = max(abs(diff).max() * 1.9, 1.0)
    axd.barh(y, diff, color=BLUE, height=0.55)
    axd.invert_yaxis()
    axd.axvline(0, color=INK, lw=1)
    axd.set_xlim(-lim, lim)
    axd.set_yticks([])
    axd.xaxis.set_visible(False)
    axd.spines["left"].set_visible(False)
    for yi, d in zip(y, diff):
        axd.annotate(
            num(d, 1, sign=True) if abs(d) >= 0.05 else "±0,0",
            (d, yi),
            xytext=(3 if d >= 0 else -3, 0),
            textcoords="offset points",
            va="center",
            ha="left" if d >= 0 else "right",
            fontsize=FONT - 2,
        )
    axd.set_title("ΔFC (pp)", loc="left", fontsize=FONT - 1, color=MID)
    return fig, {
        "max_diff_pp": float(abs(diff).max()),
        "decil_max": int(cal.index[np.argmax(abs(diff))]),
        "decil10_obs": float(obs[-1]),
        "decil1_obs": float(obs[0]),
    }


# --- Prova: equidade ----------------------------------------------------------------------------


def fairness_table(tr: pd.DataFrame, k: float = CAPACITY) -> pd.DataFrame:
    """Recall e altas sinalizadas por sexo, etnia e idade, com o top k% das
    elegíveis calculado uma só vez para todas (a equipa é só uma)."""
    e = tr[tr["eligible"]].reset_index(drop=True)
    sex = e["gender"].map({"Female": "Mulheres", "Male": "Homens"})
    race = e["race"].fillna("Etnia em falta").replace({"?": "Etnia em falta"})
    lo = e["age"].str.extract(r"\[(\d+)", expand=False).astype(int)
    age = pd.cut(lo, [-1, 39, 59, 79, 200], labels=AGE_BANDS).astype(str)
    rows = []
    for dim, g in [("Sexo", sex), ("Etnia", race), ("Idade", age)]:
        t = metrics_by_group(e["target"], e["oof"], g, k=k)
        t["dimensao"] = dim
        rows.append(t)
    out = pd.concat(rows)
    total = metrics_by_group(e["target"], e["oof"], pd.Series("Total", index=e.index), k=k)
    return out, float(total["recall"].iloc[0])


# Rótulos em português para os valores de `race` da fonte (só na figura; os dados ficam como vêm).
RACE_PT = {
    "Caucasian": "Caucasiana",
    "AfricanAmerican": "Afro-americana",
    "Hispanic": "Hispânica",
    "Asian": "Asiática",
    "Other": "Outra etnia",
}


def fig_equidade(tab: pd.DataFrame, total: float):
    """Recall por grupo (AC) e Δ face ao recall no total, em pp (vermelho =
    o grupo fica para trás). Só grupos com ≥ 100 altas elegíveis."""
    keep = [
        "Mulheres",
        "Homens",
        "Caucasian",
        "AfricanAmerican",
        "Hispanic",
        "Asian",
        "Other",
        "Etnia em falta",
        *AGE_BANDS,
    ]
    t = tab.loc[[g for g in keep if g in tab.index]]
    labels = [f"{RACE_PT.get(g, g)} ({num(n)})" for g, n in zip(t.index, t["n"])]
    rec = t["recall"].to_numpy()
    diff = 100 * (rec - total)
    fig, (ax, axd) = plt.subplots(1, 2, figsize=(9.2, 4.9), gridspec_kw={"width_ratios": [2.3, 1.5], "wspace": 0.06})
    _hbars(ax, labels, rec, [INK] * len(rec), [pct(v, 0) for v in rec], xmax=rec.max() * 1.25, height=0.58)
    ax.set_title(f"Recall, em % (total {pct(total, 0)})", loc="left", fontsize=FONT - 1, color=MID)
    y = np.arange(len(rec))
    axd.barh(y, diff, color=[GREEN if d > 0 else RED for d in diff], height=0.58)
    axd.invert_yaxis()
    axd.axvline(0, color=INK, lw=1)
    lim = abs(diff).max() * 1.45
    axd.set_xlim(-lim, lim)
    axd.set_yticks([])
    axd.xaxis.set_visible(False)
    axd.spines["left"].set_visible(False)
    for yi, d in zip(y, diff):
        axd.annotate(
            num(d, 0, sign=True) if round(d) != 0 else "±0",
            (d, yi),
            xytext=(3 if d >= 0 else -3, 0),
            textcoords="offset points",
            va="center",
            ha="left" if d >= 0 else "right",
            fontsize=FONT - 1,
        )
    axd.set_title("Δ face ao total (pp)", loc="left", fontsize=FONT - 1, color=MID)
    for sep in (1.5, 7.5):  # separa sexo, etnia e idade
        for a in (ax, axd):
            a.axhline(sep, color=CONTEXT, lw=1)
    return fig


# --- Anexos: modelos e importância --------------------------------------------------------------


def fig_modelos(exp: pd.DataFrame):
    """PR-AUC na validação (média dos 5 folds) por modelo; verde = v1."""
    v = exp[exp["dataset"].eq("validation")].drop_duplicates("model", keep="last").set_index("model")
    vals = [float(v.loc[m, "pr_auc"]) for m, _ in MODEL_ROWS]
    labels = [lab for _, lab in MODEL_ROWS]
    colors = [CONTEXT] + [INK] * (len(vals) - 2) + [GREEN]
    fig, ax = plt.subplots(figsize=(7.2, 3.8))
    _hbars(ax, labels, vals, colors, [num(x, 3) for x in vals], xmax=max(vals) * 1.2)
    return fig, dict(zip(labels, vals))


def fig_importancia(imp: pd.DataFrame, n: int = 6):
    """Perda de PR-AUC quando a variável é baralhada; verde = as duas que pesam mais."""
    t = imp.head(n)
    labels = [FEATURE_LABELS.get(i, i) for i in t.index]
    vals = t["importance"].to_numpy()
    fig, ax = plt.subplots(figsize=(7.2, 3.6))
    _hbars(ax, labels, vals, [GREEN, GREEN] + [INK] * (n - 2), [num(x, 3) for x in vals], xmax=vals.max() * 1.2)
    return fig


# --- Curva de ganhos (relatório e deck) ------------------------------------------------------------


def gains_table(y, scores, number_inpatient) -> pd.DataFrame:
    """% acumulada de readmissões encontradas por % de altas com follow-up (0 a 100),
    para o modelo, a regra (internamentos anteriores, 20 sorteios nos empates) e o acaso."""
    from src.models.threshold import gains_curve

    m = gains_curve(y, scores)
    # Regra com o mesmo método e sorteios de capacity_numbers(), para os números baterem com o deck.
    r = [100 * rank_baseline_at_k(y, number_inpatient, k)["recall_mean"] for k in m["k"]]
    out = pd.DataFrame(
        {"k": np.r_[0, 100 * m["k"].to_numpy()], "modelo": np.r_[0, m["pct_readm_apanhadas"]], "regra": np.r_[0, r]}
    )
    out["acaso"] = out["k"]
    return out.round({"k": 0}).set_index("k")


def _gain_until(g: pd.DataFrame, step: int = 10) -> int:
    """Último k (múltiplo de step) até onde cada escalão de step% de follow-ups a mais
    encontra mais readmissões do que ao acaso (declive da curva do modelo > 1)."""
    last = 0
    for k in range(0, 100, step):
        if g.loc[k + step, "modelo"] - g.loc[k, "modelo"] > step:
            last = k + step
        else:
            break
    return last


def fig_ganhos(
    g: pd.DataFrame, k_cap: int = 30, page: bool = False, n: int | None = None, pos: int | None = None, figsize=None
):
    """Curva de ganhos acumulados (IBCS): modelo a verde, regra a preto, acaso a
    tracejado; faixa cinzenta onde cada follow-up extra encontra mais do que ao acaso;
    linha vertical na capacidade (D26) com os três valores escritos.
    page=True acrescenta a mensagem, o título em três linhas e o rodapé (relatório)."""
    cut = _gain_until(g)
    fig, ax = plt.subplots(figsize=figsize or ((10, 6.4) if page else (9.2, 4.6)))
    ax.axvspan(0, cut, color=BAND, zorder=0)
    ax.text(
        cut / 2,
        97,
        "Cada follow-up extra encontra\nmais do que ao acaso",
        ha="center",
        va="top",
        fontsize=FONT - 2,
        fontweight="bold",
        color=MID,
    )
    ax.plot(g.index, g["acaso"], color="#9A9A9A", ls="--", lw=1.6, zorder=2)
    ax.plot(g.index, g["regra"], color=INK, lw=2, zorder=3)
    ax.plot(g.index, g["modelo"], color=GREEN, lw=3.2, zorder=4)
    # Rótulos diretos junto às linhas, onde estão afastadas (no fim as três juntam-se em 100%).
    for col, label, color, xk, dy, va in [
        ("modelo", "Modelo v1", GREEN_TEXT, 55, 10, "bottom"),
        ("regra", "Regra simples", INK, 70, -10, "top"),
        ("acaso", "Ao acaso", "#7A7A7A", 85, -10, "top"),
    ]:
        ax.annotate(
            label,
            (xk, g.loc[xk, col]),
            xytext=(0, dy),
            textcoords="offset points",
            ha="center",
            va=va,
            fontsize=FONT - 1,
            color=color,
            fontweight="bold" if col == "modelo" else None,
        )
    # Capacidade escolhida (D26): os três valores escritos junto à linha.
    ax.axvline(k_cap, color=MID, lw=1, ls=":", zorder=1)
    for col, color, dx, ha, fw in [
        ("modelo", GREEN_TEXT, -6, "right", "bold"),
        ("regra", INK, 6, "left", None),
        ("acaso", "#7A7A7A", 6, "left", None),
    ]:
        yv = g.loc[k_cap, col]
        ax.plot(k_cap, yv, "o", ms=6, color=GREEN if col == "modelo" else color, zorder=5)
        ax.annotate(
            f"{num(yv, 0)}%",
            (k_cap, yv),
            xytext=(dx, 7 if col == "modelo" else -9),
            textcoords="offset points",
            ha=ha,
            va="center",
            fontsize=FONT - 1,
            color=color,
            fontweight=fw,
        )
    ax.annotate(
        f"Capacidade: {k_cap}% das altas (D26)",
        (k_cap, 2),
        xytext=(4, 0),
        textcoords="offset points",
        fontsize=FONT - 3,
        color=MID,
        va="bottom",
    )
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.set_xticks(range(0, 101, 10), [f"{x}%" for x in range(0, 101, 10)])
    ax.set_yticks([0, 25, 50, 75, 100], [f"{y}%" for y in (0, 25, 50, 75, 100)])
    ax.tick_params(length=0, labelsize=FONT - 2, colors=MID)
    for s in ("left",):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_visible(True)
    ax.spines["bottom"].set_color(INK)
    ax.set_xlabel("Altas com follow-up, em % das altas elegíveis (por ordem de risco)", fontsize=FONT - 1)
    if page:
        m, r = g.loc[k_cap, "modelo"], g.loc[k_cap, "regra"]
        report_page(
            fig,
            f"Com follow-up a {k_cap}% das altas, o modelo encontra {num(m, 0)}% das readmissões (regra "
            f"simples: {num(r, 0)}%; acaso: {k_cap}%); "
            + (
                f"{cut}% é o limite: depois, cada follow-up extra encontra menos do que ao acaso"
                if cut == k_cap
                else f"depois dos {cut}%, cada follow-up extra encontra menos do que ao acaso"
            ),
            f"Rede hospitalar, altas de treino elegíveis para follow-up (n = {num(n)}; {num(pos)} readmissões; D21)",
            "Readmissões < 30 dias encontradas",
            "em % acumulada, por % de altas com follow-up",
            "Validação cruzada, 5 folds por doente (dados de 1999–2008)",
            "Fonte: Diabetes 130-US hospitals (UCI), 1999–2008. Faixa cinzenta: cada 10% de altas com follow-up a "
            "mais encontra mais de 10% das readmissões (mais do que ao acaso). Regra simples: ordenar pelos "
            "internamentos no ano anterior, empates ao acaso (média de 20 sorteios). Altas elegíveis: altas para a "
            "comunidade sem outro acompanhamento (D21). Previsões out-of-fold do treino; no teste, avaliado uma vez, o modelo encontra 52,4% a 30%.",
        )
        return fig
    else:
        fig.subplots_adjust(right=0.97, top=0.97)
    return fig


def gains_page(y, scores, number_inpatient, k_cap: int = 30):
    """Página de relatório da curva de ganhos (usada no notebook 04 e no Projeto_Final)."""
    set_deck_style()
    g = gains_table(y, scores, number_inpatient)
    y = np.asarray(y)
    return fig_ganhos(g, k_cap, page=True, n=len(y), pos=int(y.sum())), g


# --- Contexto: os dados antes do modelo (slides 3 e 4) ---------------------------------------------
# Descritivos sobre todas as altas após as exclusões (treino e teste), como a EDA de
# src/report_figures.py: não usam o modelo nem servem para escolher nada. São a única
# exceção à regra de não ler o teste, e só leem o destino, os internamentos e o target.

# Grupos do slide 3 (os destinos pequenos juntam-se pelo critério da D21).
CONTEXT_DEST = {k: v for k, v in DEST.items() if v != "Outra instituição"} | {"Desconhecido": "Desconhecido"}
CONTEXT_ORDER = [
    "Casa (sem apoio)",
    "Lar com enfermagem (SNF)",
    "Apoio domiciliário",
    "Desconhecido",
    "Outros com acompanhamento",
    "Outro hospital",
    "Reabilitação",
    "Outros sem acompanhamento",
]


def load_all() -> pd.DataFrame:
    """Todas as altas após as exclusões (treino e teste), com a marca de elegível (D21)."""
    df = read_processed(PROCESSED)
    df["eligible"] = follow_up_eligible(df).to_numpy()
    return df


def destination_group(df: pd.DataFrame) -> pd.Series:
    """Destino da alta nos 8 grupos do slide 3 e do anexo A4."""
    g = df["discharge_disposition_id_desc"].map(CONTEXT_DEST)
    rest = np.where(df["eligible"], "Outros sem acompanhamento", "Outros com acompanhamento")
    return g.where(g.notna(), rest)


def fig_destinos_contexto(df: pd.DataFrame):
    """Slide 3: peso de cada destino nas altas e % que volta em < 30 dias.
    Verde = sem acompanhamento (fica na lista, D21); preto = já sai com cuidados."""
    grp = destination_group(df)
    t = pd.DataFrame({"peso": grp.value_counts(normalize=True), "taxa": df.groupby(grp)["target"].mean()})
    t = t.reindex(CONTEXT_ORDER)
    elig = df.groupby(grp)["eligible"].first().reindex(CONTEXT_ORDER)
    colors = [GREEN if e else INK for e in elig]
    fig, (ax, axr) = plt.subplots(1, 2, figsize=(9.2, 4.2), gridspec_kw={"width_ratios": [1, 1], "wspace": 0.12})
    _hbars(ax, CONTEXT_ORDER, t["peso"].to_numpy(), colors, [pct(v) for v in t["peso"]], xmax=t["peso"].max() * 1.3)
    ax.set_title("% das altas", loc="left", fontsize=FONT, fontweight="bold")
    base = df["target"].mean()
    _hbars(axr, [""] * len(t), t["taxa"].to_numpy(), colors, [pct(v) for v in t["taxa"]], xmax=t["taxa"].max() * 1.3)
    axr.set_yticks([])
    axr.set_title(f"Voltam em < 30 dias (média {pct(base)})", loc="left", fontsize=FONT, fontweight="bold")
    by_e = df.groupby("eligible").agg(peso=("target", "size"), taxa=("target", "mean"))
    by_e["peso"] /= len(df)
    return fig, {
        "n": len(df),
        "n_doentes": int(df["patient_nbr"].nunique()),
        "taxa": float(base),
        "pct_doentes_mais_de_um": float((df["patient_nbr"].value_counts() > 1).mean()),
        "grupos": {g: {"peso": float(r.peso), "taxa": float(r.taxa)} for g, r in t.iterrows()},
        "sem_acompanhamento": {"peso": float(by_e.loc[True, "peso"]), "taxa": float(by_e.loc[True, "taxa"])},
        "com_acompanhamento": {"peso": float(by_e.loc[False, "peso"]), "taxa": float(by_e.loc[False, "taxa"])},
    }


def fig_internamentos(df: pd.DataFrame):
    """Slide 4: % que volta em < 30 dias por internamentos no ano anterior (0 a 6+),
    com a % das altas de cada grupo por baixo; verde = o grupo que mais volta."""
    g = np.minimum(df["number_inpatient"], 6)
    rate = df.groupby(g)["target"].mean()
    share = g.value_counts(normalize=True).sort_index()
    labels = [str(i) for i in rate.index[:-1]] + ["6+"]
    fig, ax = plt.subplots(figsize=(7.4, 3.9))
    x = np.arange(len(rate))
    bars = ax.bar(x, rate.to_numpy(), color=[INK] * (len(rate) - 1) + [GREEN], width=0.72)
    for b, v in zip(bars, rate):
        ax.annotate(
            pct(v),
            (b.get_x() + b.get_width() / 2, v),
            xytext=(0, 4),
            textcoords="offset points",
            ha="center",
            fontsize=FONT - 1,
            fontweight="bold",
        )
    ax.set_xticks(x, [f"{lab}\n{pct(s)}" for lab, s in zip(labels, share)])
    ax.tick_params(axis="x", length=0)
    ax.yaxis.set_visible(False)
    ax.spines["left"].set_visible(False)
    ax.spines["bottom"].set_visible(True)
    ax.set_ylim(0, rate.max() * 1.18)
    ax.set_title("Voltam em < 30 dias, por internamentos no ano anterior", loc="left", fontsize=FONT, fontweight="bold")
    return fig, {
        "taxa": {lab: float(v) for lab, v in zip(labels, rate)},
        "peso": {lab: float(v) for lab, v in zip(labels, share)},
    }


# --- Resultado no teste (slide 7) ------------------------------------------------------------------


def test_per_1000(res: dict, k: float = CAPACITY) -> dict:
    """Matriz do teste a exatamente k% das elegíveis, por 1 000 altas, a partir de
    reports/test_results_v1.json (o teste foi avaliado uma vez; aqui não é relido)."""
    n, pos = res["n_elegiveis"], round(res["taxa_elegiveis"] * res["n_elegiveis"])
    p = res["pontual"]
    tp = round(p["recall30_modelo"] * pos)
    flagged = round(tp / p["precisao30_modelo"])
    fp, fn = flagged - tp, pos - tp
    tn = n - tp - fp - fn
    per = {key: 1000 * v / n for key, v in dict(tp=tp, fp=fp, fn=fn, tn=tn).items()}
    return {"n": n, "positivos": pos, "tp": tp, "fp": fp, "fn": fn, "tn": tn, "por_1000": per, "k": k}


def fig_waffle_teste(m: dict):
    """Slide 7: 100 quadrados de 10 altas; os 30 de cima são a lista (verde = readmissão
    encontrada, cinzento = follow-up a quem não volta), os 70 de baixo ficam fora
    (preto = readmissão que escapa, branco = sem follow-up e sem readmissão)."""
    per = m["por_1000"]
    n_list = round(100 * m["k"])
    tp_sq = round(per["tp"] / 10)
    fn_sq = round(per["fn"] / 10)  # 4,5 -> 4 (arredondamento ao par), para os 70 fecharem
    cells = [GREEN] * tp_sq + [CONTEXT] * (n_list - tp_sq) + [INK] * fn_sq + ["white"] * (100 - n_list - fn_sq)
    fig, ax = plt.subplots(figsize=(4.2, 4.8))
    for i, c in enumerate(cells):
        r, col = divmod(i, 10)
        y = -r - (0.35 if r >= n_list // 10 else 0)
        ax.add_patch(plt.Rectangle((col, y), 0.82, 0.82, facecolor=c, edgecolor=MID if c == "white" else c, lw=0.6))
    ax.axhline(-n_list // 10 + 0.82 - 0.1, color=INK, lw=1.5)
    ax.set_xlim(-0.1, 10)
    ax.set_ylim(-10.5, 1)
    ax.axis("off")
    return fig, {key: round(v) for key, v in per.items()}


# --- O que o modelo usa (slide 8) ------------------------------------------------------------------

# Rótulos do slide 8, pela ordem da importância por permutação.
IMPORTANCE_LABELS = {
    "number_inpatient": "Internamentos no ano anterior",
    "discharge_disposition_id_desc": "Destino da alta",
    "payer_code": "Seguro médico",
    "medical_specialty": "Especialidade do médico",
    "n_visits_prior": "Visitas no ano anterior (soma)",
    "diag_1_group": "Diagnóstico principal",
    "admission_source_id_desc": "Origem da admissão",
    "diabetes_complicated": "Diabetes com complicações",
    "number_emergency": "Idas à urgência",
    "age_band": "Idade",
    "number_diagnoses": "Nº de diagnósticos",
    "admission_type_id_desc": "Tipo de admissão",
    "diag_2_group": "Diagnóstico secundário",
    "n_meds": "Nº de antidiabéticos",
    "insulin": "Insulina",
    "race": "Etnia",
    "time_in_hospital": "Dias de internamento",
    "num_medications": "Medicamentos diferentes",
    "A1Cresult": "HbA1c",
    "number_outpatient": "Consultas",
}
DERIVED_FROM_APP = {"n_visits_prior"}  # internamentos + urgência + consultas (src/app.py, make_record)


def fig_importancia_app(imp: pd.DataFrame, top: int = 18):
    """Slide 8: queda da PR-AUC quando a variável é baralhada (as `top` primeiras e os
    restantes campos da app). Verde = campo pedido na app; cinzento = calculado a partir
    da app; preto = valor fixo (o mais frequente no treino)."""
    from src.app import INPUTS

    s = imp["importance"]
    rank = {f: i + 1 for i, f in enumerate(s.index)}
    rest = sorted((f for f in INPUTS if rank[f] > top), key=rank.get)
    feats = list(s.index[:top]) + rest
    colors = [GREEN if f in INPUTS else CONTEXT if f in DERIVED_FROM_APP else INK for f in feats]
    labels = [IMPORTANCE_LABELS.get(f, f) + (f" ({rank[f]}.ª)" if f in rest else "") for f in feats]
    fig, ax = plt.subplots(figsize=(7.2, 5.6))
    _hbars(ax, labels, s[feats].to_numpy(), colors, [num(v, 3) for v in s[feats]], height=0.7)
    for lab, f in zip(ax.get_yticklabels(), feats):
        lab.set_fontweight("bold" if f in INPUTS or f in DERIVED_FROM_APP else "normal")
    total = s.sum()
    in_app = s[INPUTS].sum()
    top12 = list(s.index[:12])
    return fig, {
        "pct_campos_app": float(in_app / total),
        "pct_campos_app_com_derivadas": float((in_app + s[list(DERIVED_FROM_APP)].sum()) / total),
        "pct_dois_primeiros": float(s.iloc[:2].sum() / total),
        "top12_na_app": int(sum(f in INPUTS for f in top12)),
        "top12_calculadas": int(sum(f in DERIVED_FROM_APP for f in top12)),
        "posicao": {f: rank[f] for f in rest},
    }


# --- Posição na lista e risco (anexo A9) -----------------------------------------------------------


def fig_risco_posicao(tr: pd.DataFrame, threshold: float, k: float = CAPACITY, steps: int = 100):
    """A9: risco da alta em cada posição da lista (1%, 2%, …, 100% das altas elegíveis,
    do maior para o menor risco; previsões out-of-fold), com o corte da capacidade marcado.
    A série vai para deck_numbers.json e é a do gráfico nativo do anexo."""
    s = np.sort(tr.loc[tr["eligible"], "oof"].to_numpy())[::-1]
    x = np.arange(1, steps + 1) * 100 / steps
    at = lambda p: float(s[int(np.ceil(p / 100 * len(s))) - 1])  # risco da alta na posição p%
    curve = np.array([at(p) for p in x])
    fig, ax = plt.subplots(figsize=(7.2, 3.9))
    ax.plot(x, 100 * curve, color=GREEN, lw=2.6)
    xk, yk = 100 * k, 100 * threshold
    ax.plot([xk, xk], [0, yk], color=INK, lw=1, ls="--")
    ax.plot([0, xk], [yk, yk], color=INK, lw=1, ls="--")
    ax.plot(xk, yk, "o", color=INK, ms=6)
    ax.annotate(
        f"{num(xk, 0)}% da lista → risco\n{pct(threshold)}",
        (xk, yk),
        xytext=(0, 12),
        textcoords="offset points",
        ha="center",
        fontsize=FONT - 3,
        fontweight="bold",
    )
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 40)
    ax.set_xticks(range(0, 101, 10), [f"{v}%" for v in range(0, 101, 10)])
    ax.set_yticks(range(0, 41, 10), [f"{v}%" for v in range(0, 41, 10)])
    ax.tick_params(length=0, labelsize=FONT - 3, colors=MID)
    ax.spines["bottom"].set_visible(True)
    ax.set_xlabel("Posição na lista: % de altas elegíveis, do maior para o menor risco", fontsize=FONT - 3, color=MID)
    ax.set_ylabel("Risco de voltar em < 30 dias", fontsize=FONT - 3, color=MID)
    return fig, {
        "primeira": float(s[0]),
        **{f"{p}%": at(p) for p in (10, 20, 30, 50)},
        "corte_gravado": float(threshold),
        "serie": {f"{p:g}": float(v) for p, v in zip(x, curve)},
    }


# --- Números da demo -----------------------------------------------------------------------------


def demo_cases() -> dict:
    """As altas da demo, calculadas com o modelo gravado e as funções da app."""
    from src.app import capacity_threshold, predict_risk

    bundle = load_model(MODEL_DIR)
    a = dict(
        age_band=7,
        time_in_hospital=6,
        num_medications=20,
        number_diagnoses=9,
        number_inpatient=3,
        number_emergency=1,
        number_outpatient=0,
        discharge_disposition_id_desc="Discharged to home",
    )
    cases = {
        "A_casa": a,
        "A_reabilitacao": {
            **a,
            "discharge_disposition_id_desc": "Discharged/transferred to another rehab fac including rehab units of a hospital .",
        },
        "B_casa": dict(
            age_band=5,
            time_in_hospital=3,
            number_inpatient=0,
            number_emergency=0,
            number_outpatient=0,
            discharge_disposition_id_desc="Discharged to home",
        ),
    }
    out = {}
    for name, v in cases.items():
        r = predict_risk(bundle, **v)
        out[name] = {
            "risco": r["risk"],
            "top_pct": r["top_pct"],
            "elegivel": r["eligible"],
            "follow_up_app": r["follow_up"],
            "follow_up_30": bool(r["eligible"] and r["risk"] >= capacity_threshold(bundle, 30)),
        }
    return out


def train_confusions(tr: pd.DataFrame) -> dict:
    """Matrizes de treino (modelo final a prever as próprias altas) e de validação
    (OOF), a 20% e 30%, com os cortes gravados no config.json."""
    bundle = load_model(MODEL_DIR)
    e = tr[tr["eligible"]].reset_index(drop=True)
    s_train = bundle["model"].predict_proba(model_frame(e)[bundle["features"]])[:, 1]
    out = {}
    for k in (20, 30):
        t = bundle[f"threshold_k{k}"]
        out[f"validacao_k{k}"] = confusion(e["target"], e["oof"], t)
        out[f"treino_k{k}"] = confusion(e["target"], s_train, t)
    return out


def main():
    """Gera os gráficos do deck (reports/figures/deck/), a curva de ganhos e os números usados no texto
    (reports/deck_numbers.json)."""
    set_deck_style()
    OUT.mkdir(parents=True, exist_ok=True)
    tr = load_train()
    numbers = {"populacao": {"n_train": len(tr), "taxa_train": float(tr["target"].mean())}}

    def save(fig, name):
        """Grava a figura em reports/figures/deck/ com fundo branco e fecha-a."""
        fig.savefig(OUT / f"{name}.png", transparent=False, facecolor="white")
        plt.close(fig)

    # Slides 3 e 4: contexto, sobre todas as altas (descritivo, sem modelo).
    allx = load_all()
    fig, numbers["contexto_destinos"] = fig_destinos_contexto(allx)
    save(fig, "S03_destinos_contexto")
    fig, numbers["contexto_internamentos"] = fig_internamentos(allx)
    save(fig, "S04_internamentos")
    del allx
    # Slide 7: resultado no teste, a partir do relatório da avaliação única.
    numbers["teste_por_1000"] = test_per_1000(
        json.loads(Path("reports/test_results_v1.json").read_text(encoding="utf-8"))
    )
    fig, _ = fig_waffle_teste(numbers["teste_por_1000"])
    save(fig, "S07_teste_1000_altas")
    # Slide 8: importância com os campos da app.
    fig, numbers["importancia_app"] = fig_importancia_app(
        pd.read_csv("reports/permutation_importance_v1.csv", index_col=0)
    )
    save(fig, "S08_importancia_campos_app")
    # Anexo A9: posição na lista e risco, com o corte gravado no modelo.
    fig, numbers["risco_posicao"] = fig_risco_posicao(tr, load_model(MODEL_DIR)[f"threshold_k{round(CAPACITY * 100)}"])
    save(fig, "A9_risco_posicao")
    fig, numbers["destinos"] = fig_destinos(tr)
    save(fig, "01_destinos_sem_D21")
    fig, numbers["fuga"] = fig_fuga(tr)
    save(fig, "02_fuga_contagem_encontros")
    for k in (0.10, 0.20, 0.30):
        numbers[f"capacidade_{int(k * 100)}"] = capacity_numbers(tr, k)
    save(fig_modelo_vs_regra(numbers["capacidade_30"]), "03_modelo_vs_regra")
    numbers["confusao"] = train_confusions(tr)
    save(fig_confusao(numbers["confusao"]["validacao_k30"]), "04_matriz_confusao")
    titles = {
        "validacao_k30": "30% · validação (out-of-fold)",
        "treino_k30": "30% · treino",
        "validacao_k20": "20% · validação (out-of-fold)",
        "treino_k20": "20% · treino",
    }
    for key, ttl in titles.items():
        save(fig_confusao_anexo(numbers["confusao"][key], ttl), f"A_matriz_{key}")
    e = tr[tr["eligible"]]
    cal = calibration_table(e["target"], e["oof"])
    fig, numbers["calibracao"] = fig_calibracao(cal)
    save(fig, "05_calibracao_decis")
    tab, total = fairness_table(tr)
    numbers["equidade"] = {
        "recall_total": total,
        **{g: {c: float(tab.loc[g, c]) for c in ("n", "positive_rate", "flagged_rate", "recall")} for g in tab.index},
    }
    save(fig_equidade(tab, total), "06_equidade_recall")
    fig, numbers["modelos_pr_auc"] = fig_modelos(pd.read_csv("reports/experiments.csv"))
    save(fig, "A_modelos_pr_auc")
    save(fig_importancia(pd.read_csv("reports/permutation_importance_v1.csv", index_col=0)), "A_importancia")
    fig, g = gains_page(e["target"], e["oof"], e["number_inpatient"])
    fig.savefig("reports/figures/gains_curve_v1.png", facecolor="white")
    plt.close(fig)
    save(fig_ganhos(g, figsize=(7.0, 3.9)), "07_curva_ganhos")  # tamanho do anexo A7: letra legível
    numbers["ganhos"] = {"ganho_ate": _gain_until(g), **{f"k{k}": g.loc[k].to_dict() for k in (10, 20, 30)}}
    numbers["demo"] = demo_cases()
    rate = tr.groupby(np.minimum(tr["number_inpatient"], 6))["target"].mean()
    numbers["internamentos"] = {"taxa_0": float(rate.loc[0]), "taxa_6_ou_mais": float(rate.loc[6])}
    from sklearn.metrics import average_precision_score

    numbers["pr_auc_elegiveis"] = {
        "modelo": float(average_precision_score(e["target"], e["oof"])),
        "regra": float(average_precision_score(e["target"], e["number_inpatient"])),
    }
    NUMBERS.write_text(json.dumps(numbers, indent=1, ensure_ascii=False, default=float), encoding="utf-8")
    print(f"Gráficos em {OUT}/ e números em {NUMBERS}")


if __name__ == "__main__":
    mpl.use("Agg")  # só grava ficheiros; nos notebooks fica o backend do Jupyter
    main()
