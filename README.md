# Projeto: Readmissão hospitalar a 30 dias em doentes com diabetes

Projeto do grupo **EDSB26_G11** para o **Enterprise Data Science Bootcamp (EDSB 2026-27)** - NOVA IMS.

Equipa: Ana Carapinha n.º 20250306; Filipa Filipe n.º 20250313; Sandra Figueiredo n.º 20251705; Tiago Marques n.º 20251844.

- **Relatório:** [`Projeto_Final.ipynb`](Projeto_Final.ipynb)
- **App:** [Hugging Face Spaces](https://huggingface.co/spaces/SandraLurdes/Bootcampprojectodiabetes)
- **Apresentação:** o PDF vai no ZIP da entrega, com o `EDSB26_G11.csv` (grupo, números e nomes)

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

## Onde está o quê

O relatório do projeto é o [`Projeto_Final.ipynb`](Projeto_Final.ipynb):
corre do início ao fim e chama o código de `src/` e os resultados em `reports/`.
Os notebooks em `notebooks/` fazem o trabalho de cada fase, um por fase. Os gráficos da apresentação aparecem
nos notebooks logo a seguir à tabela de onde vêm os dados:

| Notebook | Fase | Tarefas |
|---|---|---|
| [00_profiling](notebooks/00_profiling.ipynb) | Exploração | profiling automático |
| [01_eda](notebooks/01_eda.ipynb) | Exploração | análise exploratória dos dados |
| [02_preprocessing_check](notebooks/02_preprocessing_check.ipynb) | Preparação | mostra e valida o que o `src/` faz |
| [03_baselines_models](notebooks/03_baselines_models.ipynb) | Modelação | baselines e modelos candidatos |
| [04_tuning_selection](notebooks/04_tuning_selection.ipynb) | Modelação | seleção do modelo, ablação, threshold pela capacidade, curva de ganhos |
| [05_interpretation_fairness](notebooks/05_interpretation_fairness.ipynb) | Avaliação | importância por permutação, métricas por idade/etnia/sexo |
| [06_deployment](notebooks/06_deployment.ipynb) | Deployment | refit, gravar o modelo (skops), testar a app |
| [07_kumo_challenger](notebooks/07_kumo_challenger.ipynb) | Modelação | Kumo Tabular (Hugging Face) como desafiante do v1 nas mesmas OOF: poucos rótulos, custos, importância por permutação (D23); não entra na app |

Documentação em `docs/`:

- [problem_framing.md](docs/problem_framing.md) — a decisão que o modelo apoia, os limites e os critérios de sucesso a 3 níveis
- [decisions.md](docs/decisions.md) — registo das decisões (D1–D29) e dos pressupostos (P1–P28), com a evidência de cada uma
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

## Componentes principais

| Componente | O que faz |
|---|---|
| `src/data_preparation.py` | lê e valida os dados brutos, aplica as exclusões (D1–D7) e grava `data/processed/` |
| `src/data/split.py`, `data/splits/splits.csv` | teste fixo de 20% dos doentes e 5 folds por doente no treino (D13) |
| `src/features/build.py`, `src/pipeline.py` | as 34 features conhecidas na alta e o pré-processamento dentro do pipeline (D15, D16) |
| `src/models/` | baselines, treino e validação cruzada, corte pela capacidade, métricas, calibração e equidade |
| `models/v1/` | o modelo final (`model.skops`), o `config.json` com os cortes e o model card |
| `src/app.py`, `app.py` | a app Gradio (local e no Hugging Face Spaces) |
| `scripts/evaluate_test_v1.py` | a avaliação única no teste (28/11) |
| `scripts/check_quality.py` | o quality gate do CI: as metas da D20 nas previsões out-of-fold |
| `src/report_figures.py`, `src/deck_figures.py` | os gráficos do relatório e da apresentação, e os números usados no texto |
| `.github/workflows/ci.yml` | testes, quality gate e publicação da app em cada push |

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

Na raiz do repositório, com o `.venv` ativo:

1. **Preparar os dados:** `python -m src.data_preparation` (cria `data/processed/`; ver [docs/data_preparation.md](docs/data_preparation.md)).
2. **Correr os notebooks por ordem:** `01` → `02` → `03` → `04` → `05` → `06` → `Projeto_Final`. O `04` grava as
   previsões out-of-fold em `reports/oof_v1.csv` (não versionado), que o `05`, o `06`, o `Projeto_Final` e o
   `src.deck_figures` usam.
3. **Abrir a app:** `python -m src.app` (usa o modelo gravado em `models/v1/`).

Outros comandos:

| Comando | Para quê |
|---|---|
| `python -m pytest tests/` | testes |
| `python scripts/check_quality.py` | quality gate: as metas da D20 nas previsões out-of-fold, sem usar o teste |
| `python -m src.report_figures` | figuras do relatório e da EDA |
| `python -m src.deck_figures` | gráficos da apresentação e números do texto (`reports/deck_numbers.json`) |
| `python scripts/tuning_v1.py`, `feature_screen_v1.py`, `last_checks_v1.py` | medições feitas antes do teste (D27–D29) |
| `python scripts/evaluate_test_v1.py` | avaliação única no teste (feita a 28/11; recusa correr outra vez) |
| `black src scripts tests app.py` | formatação (instalar antes com `pip install black`) |

**CI e app online.** Em cada push, o GitHub Actions ([ci.yml](.github/workflows/ci.yml)) corre os testes e o
quality gate. Na `main`, se passarem, publica a app no
[Hugging Face Spaces](https://huggingface.co/spaces/SandraLurdes/Bootcampprojectodiabetes) (precisa do secret
`TAFS`). À mão: `python scripts/deploy_space.py`.

**Notebooks com ambiente próprio** (opcionais; os resultados já estão em `reports/`): o `00_profiling` usa o
`requirements-profiling.txt` (o `ydata-profiling` exige pandas < 3) e o `07_kumo_challenger` usa o
`requirements-kumo.txt` (torch; com GPU NVIDIA, instalar antes o torch com CUDA). Por exemplo, para o `00`:

```
python -m venv .venv-profiling
.venv-profiling\Scripts\python -m pip install -r requirements-profiling.txt
.venv-profiling\Scripts\python -m ipykernel install --user --name bootcamp-profiling --display-name "Bootcamp (profiling)"
```

Para o `07`, o mesmo com `.venv-kumo`, `requirements-kumo.txt` e o kernel `bootcamp-kumo`.

## Estrutura do repositório

```
Bootcamp_Projetos/
├── .github/workflows/  # CI: testes, quality gate e deploy da app
├── data/raw/          # dados originais (read-only)
├── data/processed/    # dados processados (gerados localmente, não versionados)
├── data/splits/       # split treino/teste e folds por doente (versionado, D13)
├── notebooks/         # um notebook por fase
├── Projeto_Final.ipynb  # relatório final, corre do início ao fim
├── src/               # código-fonte (data/, features/, pipeline.py, models/, viz.py para os gráficos IBCS, app.py)
├── scripts/           # medições antes do teste, avaliação única no teste, quality gate e deploy
├── app.py             # ponto de entrada da app no Hugging Face Spaces
├── models/            # modelo final em models/v1/: model.skops, config.json e model card (versionado: o CI publica-o no Space)
├── reports/           # experiments.csv (comparação atual), experiments_v1.csv (histórico), ablação, capacidade, matrizes de confusão, test_results_v1.json, deck_numbers.json e figures/ (figures/deck/: gráficos da apresentação)
├── tests/             # testes (pytest)
├── docs/              # documentação, decisões e figuras da EDA
├── requirements.txt            # dependências Python (ambiente principal): o único a instalar para correr o projeto
├── requirements-installed.txt  # registo do ambiente principal (pip freeze, W3); não é para instalar
├── requirements-profiling.txt  # ambiente à parte para o 00_profiling (pandas < 3)
├── requirements-kumo.txt       # ambiente à parte para o 07_kumo_challenger (torch, Kumo Tabular)
├── requirements-space.txt      # dependências da app no Hugging Face Spaces
├── pyproject.toml              # configuração do Black e do pytest
├── EDSB26_G11.csv              # grupo, números e nomes (entrega)
├── .gitignore
└── README.md
```
