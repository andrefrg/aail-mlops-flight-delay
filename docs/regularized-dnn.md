# Experiências com DNNs regularizadas

As DNNs usam `RegularizedTorchMLPClassifier`: PyTorch CPU no treino e arrays
NumPy na inferência. Estão em `configs/short.json`, a configuração por omissão
do CLI, e a compacta isolada em `configs/compact_baseline.json`. O workflow 2
usa `tuned_boosting.json`, que não contém DNNs. O inventário de configurações
está em [baseline-workflow.md](baseline-workflow.md).

## Arquiteturas e controlo de overfitting

| Candidato original | Camadas escondidas | Learning rate | Dropout | Weight decay |
| --- | --- | --- | --- | --- |
| `regularized_dnn_medium` | 256, 128, 64 | 0.001 | 0.25 | 0.0001 |
| `regularized_dnn_deep` | 256, 128, 64, 32 | 0.0005 | 0.30 | 0.0005 |
| `regularized_dnn_compact` | 128, 64, 32 | 0.0003 | 0.20 | 0.0001 |

Todas têm limite de 60 épocas, batch 512, AdamW e seed 42. A cada fold:

1. Reservam-se os últimos 15% dos dias observados do treino, com gap interno de
   sete dias. Não são 15% aleatórios de linhas; um dia não é repartido.
2. Features, encoder, mediana e escala são ajustados só no treino interno.
3. Cada época mede loss e macro-F1 internos com dropout desligado.
4. Guarda-se o checkpoint de maior macro-F1. Uma melhoria >0.001 face ao último
   progresso significativo reinicia a paciência; oito épocas sem esse progresso
   terminam o ajuste. Recupera-se o melhor checkpoint observado.

Validação exterior e teste não escolhem a época. O ajuste final também reserva
validação interna, sem refit posterior em todo o treino. `train_rows` indica
linhas disponíveis; `early_stopping_train_rows`, `early_stopping_validation_rows`
e `early_stopping_gap_rows` indicam o seu uso real. O treino interno tem de
conter as três classes; datas/gaps insuficientes produzem erro.

## Resultado histórico: primeira comparação de 10/12/2026

Na run `d8ba5d8ea69b47a79ca7f75aefddb539`:

| Modelo | Macro-F1 médio nos três folds |
| --- | ---: |
| Linear SVC | 0.373244 |
| DNN compacta | 0.366295 |
| DNN média | 0.363358 |
| DNN profunda | 0.360102 |

A compacta melhorou o F1 das duas classes de atraso, mas piorou na classe pontual.
As curvas internas mostraram loss de treino a descer enquanto a de validação
piorava; os ajustes terminaram antes das 60 épocas. Estes resultados pertencem
a essa execução e não identificam o modelo atual em produção.

## Variantes seguintes da compacta

`short.json` preserva as três DNNs originais e acrescenta oito experiências:

| Família | Camadas | Ponderação | Weight decay |
| --- | --- | --- | --- |
| `regularized_dnn_compact_sqrt` | 128, 64, 32 | `sqrt_balanced` | 0.0001 |
| `regularized_dnn_compact_unweighted` | 128, 64, 32 | `null` | 0.0001 |
| `regularized_dnn_small_balanced_wd*` | 64, 32 | `balanced` | 0.0001 / 0.001 |
| `regularized_dnn_small_sqrt_wd*` | 64, 32 | `sqrt_balanced` | 0.0001 / 0.001 |
| `regularized_dnn_small_unweighted_wd*` | 64, 32 | `null` | 0.0001 / 0.001 |

Mantêm learning rate 0.0003, dropout 0.20, batch e early stopping da compacta.
Com `balanced`, cada peso é `N / (3 * N_classe)`; `sqrt_balanced` toma a raiz
quadrada desse valor e `null` usa pesos 1. Só as labels do treino interno entram
na contagem; os pesos efetivos ficam em `class_weights_`. As losses ponderadas
de modos diferentes não são um critério comum de escolha: comparar macro-F1
exterior, F1/precision/recall por classe, curvas, estabilidade e custo.

As oito variantes acrescentam 24 ajustes nos três folds. As configurações ativas
usam uma seed; uma confirmação com outras seeds deve comparar média/dispersão,
sem escolher apenas a melhor seed. `random_state` por variante muda a rede sem
alterar a seed da amostra preparada. A DNN não faz threshold tuning.

## Executar e consultar

```bash
uv run --frozen python train.py --phase train \
  --config configs/compact_baseline.json --no-tracking
```

Para comparar todos os candidatos dessa grelha, usar `--config configs/short.json`.
Rever a necessidade de `--retrain` se houver artefactos de outra configuração;
o comando acima não avalia o holdout nem publica no MLflow.

- `cross_validation.csv`: resultados exteriores e informação de ajuste.
- `validation_details.json`: curvas `training_history` por época/fold.
- MLflow: parâmetros, `fit_*`, curvas `inner_<fold>_*` e `validation.json`.
- Modelo exportado: pesos/biases NumPy, classes e metadados; `predict()` usa ReLU
  sem dropout. `tracking.py` autoriza o novo tipo no artefacto skops.

Testes: `tests/test_regularized_dnn.py` e `tests/test_model_experiments.py`
cobrem isolamento temporal, checkpoint, repetibilidade, serialização e contrato.
Resultados locais/históricos não demonstram por si só sucesso no deploy nem
superioridade preditiva em períodos futuros.
