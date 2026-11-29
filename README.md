# Projeto: Readmissão hospitalar a 30 dias em doentes com diabetes


Projeto do grupo **EDSB26_G11** para o **Enterprise Data Science Bootcamp (EDSB 2026-27)** - NOVA IMS.

Equipa: Ana Carapinha n.º 20250306; Filipa Filipe n.º 20250313; Sandra Figueiredo n.º 20251705; Tiago Marques n.º 20251844.


## Visão geral do projeto

**Pergunta.** No momento da alta hospitalar, qual o risco de um doente com
diabetes voltar a ser internado em **menos de 30 dias**, e como usar esse risco
para estabelecer prioridades no acompanhamento adicional? Tem duas partes:
qual o risco (avaliado pela calibração) e que prioridade (avaliada pela
ordenação no topo da lista) (D22).

**Para quem.** Para uma equipa de follow-up que só chega a uma parte
das altas (30% das altas elegíveis, D26). O modelo estima o risco de cada alta e
ordena as altas elegíveis, para o follow-up chegar primeiro a quem mais
precisa. Ficam fora da lista as altas que já têm acompanhamento à saída
(outra instituição, internamento, apoio domiciliário, paliativos; D21).

**Dados.** Diabetes 130-US hospitals (1999–2008), em `data/raw/diabetic_data.csv`:
um encontro (internamento) por linha, com dados demográficos, diagnósticos,
análises, medicação e histórico de utilização. Depois das exclusões
([docs/decisions.md](docs/decisions.md), D1–D7) ficam 100 052 encontros de
70 412 doentes.

**Target.** `target` = 1 se `readmitted == "<30"`, 0 se `>30` ou `NO` (D6).
Positivos: 11,34%.

**Como avalia:**

- O split é feito por doente: o mesmo doente nunca aparece no treino e na validação (D13).
- A métrica principal é a PR-AUC.
- A métrica de negócio é o recall@30%: a fração das readmissões apanhada
  se a equipa der follow-up aos 30% de altas elegíveis com maior risco (D26).
- A calibração (risco previsto contra observado, por decis) confirma que o
  risco estimado bate certo com as readmissões observadas.

## Abstract

Uma equipa de follow-up só chega a uma parte das altas hospitalares. Com o dataset
Diabetes 130-US hospitals (1999–2008; 100 052 encontros na população do projeto, 70 412 doentes, 11,34% readmitidos em
menos de 30 dias), estimamos no momento da alta o risco de readmissão a 30 dias e usamo-lo para ordenar as
altas que podem receber acompanhamento adicional. O split é feito por doente, para o mesmo doente nunca estar
no treino e na validação. O modelo escolhido, um HistGradientBoosting com 34 features conhecidas na alta,
atinge PR-AUC 0,234 ± 0,008 na validação cruzada (ordem ao acaso 0,113; regressão logística 0,210) e um
risco bem calibrado (previsto e observado a menos de 1 pp em todos os decis). Com follow-up aos 30% de altas
elegíveis com maior risco (D26), encontra 52,2% das readmissões, contra 49,6% com a regra simples de ordenar
por internamentos anteriores; até 30%, cada follow-up a mais encontra mais readmissões do que ao acaso. No teste,
avaliado uma única vez, o modelo ordena claramente melhor do que a regra (PR-AUC 0,227 contra 0,169). Mas, com a
capacidade escolhida (30% das altas elegíveis), a vantagem é pequena e incerta: encontra 52,4% das readmissões,
contra 51,1% da regra (+1,3 pp, IC 95% de −0,8 a +3,3). O risco continua fiável em todas as altas; nas
elegíveis, o decil de maior risco sobrestima 2,25 pp. Um modelo pré-treinado do
Hugging Face (Kumo Tabular) empatou com o nosso, com custos maiores. O modelo prioriza, não prova que o
follow-up evita readmissões.

_Os números são da validação cruzada (previsões out-of-fold), exceto os do teste, avaliado uma única vez a
28/11._

## Índice

O relatório do projeto é o [`Projeto_Final.ipynb`](Projeto_Final.ipynb):
corre do início ao fim e chama o código de `src/` e os resultados em `reports/`.
Os notebooks em `notebooks/` fazem o trabalho de cada fase, um por fase:

| Notebook | Fase | Tarefas |
|---|---|---|
| [00_profiling](notebooks/00_profiling.ipynb) | Exploração | profiling automático |
| [01_eda](notebooks/01_eda.ipynb) | Exploração | análise exploratória dos dados |
| [02_preprocessing_check](notebooks/02_preprocessing_check.ipynb) | Preparação | mostra e valida o que o `src/` faz |
| [03_baselines_models](notebooks/03_baselines_models.ipynb) | Modelação | baselines e modelos candidatos |
| [04_tuning_selection](notebooks/04_tuning_selection.ipynb) | Modelação | seleção do modelo, ablação, threshold pela capacidade, curva de ganhos |
| [05_interpretation_fairness](notebooks/05_interpretation_fairness.ipynb) | Avaliação | importância por permutação, métricas por idade/raça/sexo |
| [06_deployment](notebooks/06_deployment.ipynb) | Deployment | refit, gravar o modelo (skops), testar a app |
| [07_kumo_challenger](notebooks/07_kumo_challenger.ipynb) | Modelação | Kumo Tabular (Hugging Face) como desafiante do v1 nas mesmas OOF: poucos rótulos, custos, importância por permutação (D23); não entra na app |

Documentação em `docs/`:

- [problem_framing.md](docs/problem_framing.md) — a decisão que o modelo apoia, os limites e os critérios de sucesso a 3 níveis
- [decisions.md](docs/decisions.md) — registo das decisões (D1–D28) e pressupostos, com a evidência de cada uma
- [data_preparation.md](docs/data_preparation.md) — o que faz `src/data_preparation.py` e como correr (leitura e validação dos dados, descodificação dos IDs)
- [eda_summary.md](docs/eda_summary.md) — resumo dos achados de `notebooks/01_eda.ipynb`
- [dicionario_variaveis.md](docs/dicionario_variaveis.md) — todas as variáveis: significado, exclusão, ajuste e variáveis derivadas
- [anexo_kumo_tabular.md](docs/anexo_kumo_tabular.md) — o Kumo Tabular (Hugging Face Hub) como desafiante do v1, resultados, custos e decisão (D23)
- [anexo_medicamentos.md](docs/anexo_medicamentos.md) — classes, uso e contexto dos 23 medicamentos do dataset
- [features_aprovadas.md](docs/features_aprovadas.md) — colunas conhecidas no momento da alta e as 34 features do modelo (feature engineering, seleção e pré-processamento)
- [model_card.md](docs/model_card.md) — model card do modelo v1 (uso previsto, usos excluídos, dados, avaliação, equidade, limites); copiado para `models/v1/README.md` ao gravar o modelo
- [modelacao_base.md](docs/modelacao_base.md) — modelação: regras, números de referência e decisões
- [monitoring.md](docs/monitoring.md) — plano de monitorização do modelo em uso: o que medir, referências e ações
- [ai_usage.md](docs/ai_usage.md) — como foi usada a IA no projeto e como se garantiu um uso responsável
- [figures/](docs/figures/) — figuras da EDA, geradas por `python -m src.report_figures` (as de modelação e as páginas do relatório ficam em `reports/figures/`)

## Pré-requisitos

- Python 3.13
- Git

## Configuração (Setup)

1. Clonar o repositório:
   ```
   git clone https://github.com/EDSB26G11/Bootcamp_Projetos.git
   cd Bootcamp_Projetos
   ```
2. Criar e ativar um ambiente virtual:
   ```
   python3 -m venv .venv
   source .venv/bin/activate     # macOS/Linux
   .venv\Scripts\activate        # Windows
   ```
3. Instalar as dependências:
   ```
   pip install -r requirements.txt
   ```

Há cinco ficheiros de dependências. Para correr o projeto basta o primeiro:

| Ficheiro | Para quê |
|---|---|
| `requirements.txt` | ambiente principal (`.venv`): dados, modelos, notebooks 01–06, Projeto_Final, testes e app. Versões fixas |
| `requirements-installed.txt` | registo do `.venv` tal como ficou instalado (`pip freeze`, W3), com todas as dependências indiretas. Não é para instalar; serve para reproduzir o ambiente ao pormenor |
| `requirements-profiling.txt` | ambiente à parte só para o `00_profiling` (o `ydata-profiling` ainda exige pandas < 3) |
| `requirements-kumo.txt` | ambiente à parte só para o `07_kumo_challenger` (torch e Kumo Tabular) |
| `requirements-space.txt` | só o que a app precisa no Hugging Face Spaces; o `scripts/deploy_space.py` envia-o como `requirements.txt` do Space |

## Como executar

Todos os comandos correm a partir da raiz do repositório:

- Preparação dos dados: `python -m src.data_preparation` (detalhes em [docs/data_preparation.md](docs/data_preparation.md))
- Testes: `python -m pytest tests/ -v`
- Figuras de relatório (EDA e páginas do Projeto_Final): `python -m src.report_figures`; gráficos do deck e
  números usados no texto (`reports/deck_numbers.json`): `python -m src.deck_figures`
- Medições feitas antes do teste, só no treino: `python scripts/tuning_v1.py` (D27),
  `python scripts/feature_screen_v1.py` (D28) e `python scripts/last_checks_v1.py` (D29); resultados em `reports/`
- Avaliação única no teste: `python scripts/evaluate_test_v1.py` (recusa voltar a correr; resultados em `reports/test_results_v1.json`)
- Quality gate (W9/W10): `python scripts/check_quality.py` recalcula as previsões out-of-fold do v1 e verifica as metas da D20 (PR-AUC e recall@30% acima da regra, decis a menos de 2 pp, corte a 30% ± 1 pp). Não usa o teste. Termina com código 1 se uma meta falhar
- Formatação do código (W3): `black src scripts tests app.py` (configuração em `pyproject.toml`)
- Ordem dos notebooks: `00` e `01` (exploração; o `00` usa o `.venv-profiling`) → `02` (verificação da preparação) → `03` (baselines e candidatos) → `04` (previsões out-of-fold, ablação, threshold) → `05` e `06` (leem as OOF do `04`) → `07` (opcional: Kumo Tabular, no `.venv-kumo` com GPU; os resultados já estão em `reports/kumo_*.csv`) → `Projeto_Final`
- App (depois de gravar o modelo no `06_deployment`): `python -m src.app`. Mostra o risco estimado, a posição da alta e a recomendação (follow-up ou não) com a capacidade de 30% (D26). As altas para outra instituição, internamento, apoio domiciliário ou paliativos aparecem como "fora da lista" (D21)
- CI e deploy (GitHub Actions, [.github/workflows/ci.yml](.github/workflows/ci.yml)): em cada push e pull request gera os dados processados, corre os testes e o quality gate; num push para a `main`, se os dois passarem, publica a app no Hugging Face Spaces ([SandraLurdes/Bootcampprojectodiabetes](https://huggingface.co/spaces/SandraLurdes/Bootcampprojectodiabetes)). Precisa do secret `TAFS` (token Write do Hugging Face) no repositório. À mão: `hf auth login` com um token de escrita no Space e `python scripts/deploy_space.py`. Envia `app.py`, `src/`, `models/v1/`, `requirements-space.txt` (como `requirements.txt`) e `docs/space_README.md` (como `README.md`); os dados não vão para o Space
- Notebooks: `jupyter notebook` (ou abrir diretamente no VS Code)
- Profiling automático (`notebooks/00_profiling.ipynb`): o `ydata-profiling` ainda exige pandas < 3, por isso usa um ambiente próprio:
  ```
  python -m venv .venv-profiling
  .venv-profiling\Scripts\python -m pip install -r requirements-profiling.txt
  .venv-profiling\Scripts\python -m ipykernel install --user --name bootcamp-profiling --display-name "Bootcamp (profiling)"
  ```
  Abrir o notebook com o kernel *Bootcamp (profiling)*. O relatório fica em `reports/profiling_raw.html` (não versionado).
- Modelo desafiante Kumo Tabular (`notebooks/07_kumo_challenger.ipynb`): precisa de `torch` e do `structured-data-models` (instalado a partir do GitHub, por isso exige Git), num ambiente próprio. Com GPU NVIDIA, instalar primeiro o `torch` com CUDA (sem GPU, saltar essa linha: corre em CPU, mais devagar):
  ```
  python -m venv .venv-kumo
  .venv-kumo\Scripts\python -m pip install torch --index-url https://download.pytorch.org/whl/cu128
  .venv-kumo\Scripts\python -m pip install -r requirements-kumo.txt
  .venv-kumo\Scripts\python -m ipykernel install --user --name bootcamp-kumo --display-name "Bootcamp (kumo)"
  ```
  Abrir o notebook com o kernel *Bootcamp (kumo)*. No Colab basta `pip install -r requirements-kumo.txt`. Os pesos do modelo (~110 MB) descarregam-se do Hugging Face na primeira utilização.

## Estrutura do repositório

```
Bootcamp_Projetos/
├── data/raw/          # dados originais (read-only)
├── data/processed/    # dados processados (gerados localmente, não versionados)
├── data/splits/       # split treino/teste e folds por doente (versionado, D13)
├── notebooks/         # um notebook por fase
├── Projeto_Final.ipynb  # relatório final, corre do início ao fim
├── src/               # código-fonte (data/, features/, pipeline.py, models/, viz.py para os gráficos IBCS, app.py)
├── models/            # modelo final em models/v1/: model.skops, config.json e model card (versionado: o CI publica-o no Space)
├── reports/           # experiments.csv (comparação atual), experiments_v1.csv (histórico), ablação, capacidade, matrizes de confusão e figures/
├── tests/             # testes (pytest)
├── docs/              # documentação, decisões e figuras da EDA
├── requirements.txt            # dependências Python (ambiente principal): o único a instalar para correr o projeto
├── requirements-installed.txt  # registo do ambiente principal (pip freeze, W3); não é para instalar
├── requirements-profiling.txt  # ambiente à parte para o 00_profiling (pandas < 3)
├── requirements-kumo.txt       # ambiente à parte para o 07_kumo_challenger (torch, Kumo Tabular)
├── requirements-space.txt      # dependências da app no Hugging Face Spaces
├── pyproject.toml              # configuração do Black e do pytest
├── .gitignore
└── README.md
```


