# Experiências e resultados históricos

Os resultados abaixo são evidência de desenvolvimento. Não representam o
modelo atual em produção. Para identificar a versão servida, usar `/health`
e o MLflow Registry; para o treino atual, seguir o
[guia de dados/modelos](../docs/baseline-workflow.md).

## Registos preservados

| Experiência | Relatório e evidência |
| --- | --- |
| Comparação inicial, confirmação reproduzida em 22/11/2026 | [results.md](results.md), `reports/tables/model_experiments_*` e `validation_provenance.json`. |
| Comparação alargada de 22/11/2026 | [expanded-results.md](expanded-results.md), `reports/tables/expanded_models_*`, incluindo proveniência. |
| Baseline selecionado em 22/11/2026 | [baseline-results.md](../docs/baseline-results.md), `reports/tables/baseline_*`, contagens mensais e cortes temporais. |
| Primeira comparação de DNNs em 10/12/2026 | [regularized-dnn.md](../docs/regularized-dnn.md), com identificação da run MLflow. |

As tabelas, hashes e versões foram mantidos. Os dois notebooks registam a
auditoria e exploração iniciais; o segundo lê artefactos locais que podem ter
sido substituídos por treinos posteriores. Os textos históricos podem referir
passos então pendentes ou configurações que entretanto evoluíram.

Para reproduzir uma experiência antiga, usar o commit e a configuração guardados
na proveniência, no ambiente aí identificado. Executar hoje o mesmo comando com
o `baseline.json` atual não garante a mesma lista de candidatos nem métricas.
O desvio entre folds não constitui um intervalo de confiança ou um teste de
significância. Tempos locais não medem latência nem consumo da API na VM.

## Comparações locais novas

`compare_models.py` continua disponível para desenvolvimento com modelos base
que suportem `Pipeline.fit()` diretamente. Não usa o caminho de treino com
validação interna das DNNs regularizadas, nem o contexto histórico/estendido.
Para essas famílias, usar `train.py` com configuração explícita.

```bash
uv run --frozen python experiments/compare_models.py \
  --config configs/baseline.json --sample-per-month 30000
```

O script recupera a amostra de `data/processed`, respeita os folds e não lê o
teste final, exporta um modelo de produção ou publica no MLflow. Não promove
aliases. `--sample-per-month` tem omissão 5000; `--data` muda a pasta preparada.

Cada execução cria uma pasta nova em `reports/generated/model_experiments/`.
`--output` permite outro caminho e recusa sobrescrever uma pasta existente.
Os outputs são `summary.csv`, `fold_metrics.csv`, JSON por fold/candidato,
`provenance.json` e `selection.json`. Este último é uma classificação de
validação, não uma aprovação de produção.

Testes: `tests/test_model_experiments.py`. O protocolo de seleção/promoção da
pipeline está em [automatic-model-selection.md](../docs/automatic-model-selection.md).
