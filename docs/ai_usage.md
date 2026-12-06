# Uso de IA no projeto

Como pedem a W1 e a W3: que ferramentas de IA usámos, para quê e como garantimos um uso responsável.

## Ferramentas e para quê

Usámos o Claude Code (no VS Code) e o Claude (chat), da Anthropic, como apoio ao trabalho da equipa:

- **Código:** escrever, testar e corrigir funções em `src/` e `tests/`, a partir do que a equipa definia.
- **Revisão:** encontrar números ou textos que deixaram de bater certo depois de uma decisão nova.
- **Texto e gráficos:** rascunhos de documentação e o código dos gráficos IBCS, revistos pela equipa.
- **Pesquisa:** a caracterização dos medicamentos do dataset ([anexo_medicamentos.md](anexo_medicamentos.md)).

## O que é da equipa

A pergunta, as decisões, a leitura dos resultados e a revisão final. Cada decisão está em
[decisions.md](decisions.md), com a evidência e a data. Várias propostas da IA foram recusadas (por exemplo, a
componente LLM, D25).

## Como garantimos um uso responsável

- **Os números vêm do código.** O relatório e o deck usam valores calculados por funções versionadas e
  reprodutíveis (por exemplo, `src/deck_figures.py` gera `reports/deck_numbers.json`).
- **Testes automáticos.** O GitHub Actions corre os testes em cada push; a app só é publicada se passarem.
- **O teste fica fechado.** O conjunto de teste (D13) correu uma única vez, a 28/11, com o modelo já fechado.
- **Verificação nas fontes.** O que se afirma sobre os dados, o enunciado ou as aulas foi confirmado nas fontes;
  o que não foi possível confirmar está assinalado como pressuposto ([decisions.md](decisions.md), P1–P28).
- **Dados.** O dataset é público e anonimizado (UCI). Não se partilharam dados pessoais nem credenciais.

O modelo do projeto não usa IA generativa: é um HistGradientBoosting treinado nos dados (D17).
