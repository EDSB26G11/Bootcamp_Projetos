"""Testes às respostas do modelo gravado em models/v1 (W10: "do the model's answers make sense to a person?")
e à lógica do quality gate (scripts/check_quality.py)."""

import importlib.util
from pathlib import Path

import numpy as np
import pytest

from src.app import predict_risk
from src.models.train import MODEL_DIR, load_model

HAS_MODEL = (Path(MODEL_DIR) / "model.skops").exists()
SNF = "Discharged/transferred to SNF"


def _gate():
    """Importa scripts/check_quality.py (não é um pacote)."""
    spec = importlib.util.spec_from_file_location("check_quality", "scripts/check_quality.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def bundle():
    return load_model()


@pytest.mark.skipif(not HAS_MODEL, reason="models/v1 não existe")
def test_more_prior_admissions_means_higher_risk(bundle):
    """A variável que mais pesa (A6): com tudo o resto igual, mais internamentos no ano anterior dão mais risco."""
    risks = [predict_risk(bundle, number_inpatient=n)["risk"] for n in (0, 1, 2, 3, 5, 8)]
    assert all(a < b for a, b in zip(risks, risks[1:]))


@pytest.mark.skipif(not HAS_MODEL, reason="models/v1 não existe")
def test_follow_up_decision_makes_sense(bundle):
    """Sem internamentos anteriores não há follow-up; com 3, e alta para casa, há; a mesma alta para um lar
    com enfermagem (SNF) sai da lista (D21), mesmo com risco alto."""
    assert not predict_risk(bundle, number_inpatient=0)["follow_up"]
    assert predict_risk(bundle, number_inpatient=3)["follow_up"]
    to_snf = predict_risk(bundle, number_inpatient=3, discharge_disposition_id_desc=SNF)
    assert to_snf["high_risk"] and not to_snf["follow_up"]


def test_gate_passes_a_good_model_and_stops_a_bad_one():
    """O gate deixa passar um modelo que bate a regra e é calibrado, e para um que não bate a regra."""
    gate = _gate()
    rng = np.random.RandomState(0)
    n = 50_000  # com menos casos, os decis têm ruído de amostragem acima de 2 pp
    inp = rng.poisson(0.6, n)
    risk = np.clip(0.05 + 0.04 * inp + 0.15 * rng.rand(n), 0, 1)
    y = (rng.rand(n) < risk).astype(int)
    eligible = rng.rand(n) < 0.65
    good = gate.gate_rows(y, risk, eligible, inp, np.quantile(risk[eligible], 0.70))
    assert all(r["cumpre"] for r in good)
    bad = gate.gate_rows(y, rng.rand(n) * 0.2, eligible, inp, 0.14)
    assert not bad[0]["cumpre"] and not bad[1]["cumpre"]
