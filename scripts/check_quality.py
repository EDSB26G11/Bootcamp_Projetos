"""Quality gate do modelo v1 (W9/W10): o CI só publica a app se o modelo cumprir as metas da D20.

As metas foram aceites antes de abrir o teste (D20, docs/problem_framing.md). Aqui medem-se nas previsões
out-of-fold do treino (os mesmos 5 folds por doente da D13), por isso o gate nunca usa o teste. Se uma meta
falhar, o script termina com código 1: o passo fica vermelho e o deploy não corre.

Metas verificadas (capacidade de 30% das altas elegíveis, D26):
1. Prioridade: PR-AUC (todas as altas) acima da regra de ordenar por internamentos anteriores.
2. Prioridade: recall@30% (altas elegíveis) acima da mesma regra.
3. Risco: previsto e observado a menos de 2 pp em cada decil (todas as altas e elegíveis).
4. Operacional: o corte gravado (threshold_k30 em models/v1/config.json) sinaliza 30% ± 1 pp das elegíveis.

Correr a partir da raiz, depois de python -m src.data_preparation: python scripts/check_quality.py
"""

import json
import os
import sys

import numpy as np
from sklearn.metrics import average_precision_score

sys.path.insert(0, ".")
from src.data.population import follow_up_eligible  # noqa: E402
from src.models.baselines import candidate_models  # noqa: E402
from src.models.evaluate import calibration_table, cv_predict, recall_at_k  # noqa: E402
from src.models.threshold import rank_baseline_at_k  # noqa: E402
from src.models.train import MODEL_DIR  # noqa: E402
from src.pipeline import load_model_data  # noqa: E402

CAPACITY = 0.30  # D26
MAX_DECILE_GAP_PP = 2.0  # D20
OPERATIONAL_TOLERANCE_PP = 1.0  # D20


def gate_rows(y, oof, eligible, number_inpatient, threshold_k30) -> list[dict]:
    """Uma linha por meta da D20: nome, valor do modelo, referência e se cumpre."""
    y, oof, eligible, inp = (np.asarray(a) for a in (y, oof, eligible, number_inpatient))
    pr_model, pr_rule = average_precision_score(y, oof), average_precision_score(y, inp)
    rec_model = recall_at_k(y[eligible], oof[eligible], CAPACITY)
    rec_rule = rank_baseline_at_k(y[eligible], inp[eligible], CAPACITY)["recall_mean"]
    gap_all = 100 * calibration_table(y, oof)["diferenca"].abs().max()
    gap_elig = 100 * calibration_table(y[eligible], oof[eligible])["diferenca"].abs().max()
    flagged = 100 * (oof[eligible] >= threshold_k30).mean()
    rows = [
        {"meta": "PR-AUC acima da regra", "modelo": f"{pr_model:.3f}", "referencia": f"{pr_rule:.3f}",
         "cumpre": pr_model > pr_rule},
        {"meta": "Recall@30% (elegíveis) acima da regra", "modelo": f"{100 * rec_model:.1f}%",
         "referencia": f"{100 * rec_rule:.1f}%", "cumpre": rec_model > rec_rule},
        {"meta": "Decil com maior diferença < 2 pp", "modelo": f"{gap_all:.2f} pp (todas), {gap_elig:.2f} pp (eleg.)",
         "referencia": f"{MAX_DECILE_GAP_PP:.0f} pp", "cumpre": max(gap_all, gap_elig) < MAX_DECILE_GAP_PP},
        {"meta": "Corte gravado sinaliza 30% ± 1 pp", "modelo": f"{flagged:.1f}%", "referencia": "29–31%",
         "cumpre": abs(flagged - 100 * CAPACITY) <= OPERATIONAL_TOLERANCE_PP},
    ]
    return [{**r, "cumpre": bool(r["cumpre"])} for r in rows]


def report(rows: list[dict]) -> str:
    """Tabela em Markdown para o log e para o Summary do GitHub Actions."""
    lines = ["| Meta (D20) | Modelo v1 (OOF) | Referência | Cumpre? |", "|---|---|---|---|"]
    lines += [f"| {r['meta']} | {r['modelo']} | {r['referencia']} | {'sim' if r['cumpre'] else 'NÃO'} |" for r in rows]
    return "\n".join(lines)


def main() -> int:
    """Recalcula as OOF do v1, aplica as metas da D20 e devolve 0 se todas se cumprirem, 1 se não."""
    data = load_model_data()
    _, _, oof = cv_predict(candidate_models()["hist_gradient_boosting"], data)
    config = json.load(open(os.path.join(MODEL_DIR, "config.json"), encoding="utf-8"))
    rows = gate_rows(
        data.y_train, oof, follow_up_eligible(data.X_train), data.X_train["number_inpatient"], config["threshold_k30"]
    )
    text = "## Quality gate (D20, previsões out-of-fold do treino)\n\n" + report(rows)
    print(text)
    if os.environ.get("GITHUB_STEP_SUMMARY"):
        with open(os.environ["GITHUB_STEP_SUMMARY"], "a", encoding="utf-8") as f:
            f.write(text + "\n")
    return 0 if all(r["cumpre"] for r in rows) else 1


if __name__ == "__main__":
    sys.exit(main())
