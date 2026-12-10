# Redes profundas regularizadas

Três novos candidatos `RegularizedTorchMLPClassifier` usam dropout, AdamW com
weight decay e early stopping temporal. São hipóteses de melhoria; a implementação
não demonstra que ultrapassem os modelos existentes ou a produção.

| Candidato | Camadas escondidas | Learning rate | Dropout | Weight decay |
| --- | --- | --- | --- | --- |
| regularized_dnn_medium | 256, 128, 64 | 0.001 | 0.25 | 0.0001 |
| regularized_dnn_deep | 256, 128, 64, 32 | 0.0005 | 0.30 | 0.0005 |
| regularized_dnn_compact | 128, 64, 32 | 0.0003 | 0.20 | 0.0001 |

Todas têm até **60 épocas**, batches de **512**, pesos de classe calculados só
no treino interno e seed 42. A configuração atualmente usada pelo treino, `short.json`, mantém os
sete candidatos anteriores e acrescenta os três novos. São dez candidatos mais
a referência maioritária criada pelo treino. Os oito inputs e os Parquet base
são os que a pipeline atual da equipa já utiliza. Não há alteração do critério de promoção.

## Early stopping sem usar a validação exterior

Para cada fold, `training.fit()` recebe apenas o treino anterior ao trimestre de
validação, já com o gap exterior de sete dias. Dentro desse treino:

1. Ordena os dias distintos e reserva os últimos **15% dos dias observados** para
   decidir quando parar. Não é uma amostra aleatória de linhas nem necessariamente
   15% dos voos. Todos os voos do mesmo dia pertencem à mesma parte.
2. Aplica um novo gap de **sete dias** antes da validação interna.
3. Ajusta features, encoder, mediana e escala **só no treino interno**.
4. Transforma a validação interna com essa preparação; nunca faz fit nela.
5. Treina a rede e calcula macro-F1 e loss internos no fim de cada época, com
   dropout desligado (`eval()` e `no_grad()`).
6. Guarda sempre os pesos de maior macro-F1 observado. Uma melhoria superior a
   **0.001** face ao último progresso significativo reinicia a paciência. Ao fim
   de **oito épocas** sem esse progresso, termina e restaura o melhor checkpoint.

O trimestre exterior continua reservado para comparar candidatos. O teste
julho-dezembro de 2023 não participa no early stopping. O ajuste final também
usa esta divisão interna do seu treino: **não há um novo refit em todos os dados
após escolher a época**. Isto mantém juntos os pesos e a preparação do checkpoint
validado, mas deixa menos dados para otimização do que nos candidatos antigos.

`train_rows` nos relatórios continua a indicar as linhas disponíveis do fold;
`early_stopping_train_rows`, `early_stopping_validation_rows` e
`early_stopping_gap_rows` explicitam o uso real da nova rede. A comparação é
pelo mesmo período exterior, mas os novos candidatos têm esse custo interno de
dados. Os treinos internos precisam de conter as três classes; datas insuficientes,
gaps que esvaziem o treino e parâmetros inválidos produzem erros claros.

O dropout e o weight decay procuram reduzir overfitting. Não garantem generalização,
melhoria do recall ou menor erro no futuro. `min_delta=0.001` significa uma variação
absoluta de 0.001 de macro-F1, equivalente a 0.1 pontos percentuais.

## Executar e consultar resultados

As três variantes estão exclusivamente na configuração ativa `configs/short.json`.
Para usar a configuração atual da equipa, com os Parquets base previamente
recuperados pelo DVC e o ambiente do projeto instalado:

```bash
uv run --frozen python train.py --phase train \
  --config configs/short.json --no-tracking
```

Este comando compara os candidatos nos folds e guarda o vencedor local sem
avaliar o holdout nem publicar no MLflow. Não foi executado treino completo nos
dados reais nesta implementação. Se já existir um artefacto com outro contexto,
rever e acrescentar `--retrain` para repetir os ajustes. O custo aumenta com as
três variantes; medir o tempo antes da execução automatizada.

Não foram alterados workflows, Dockerfiles, deployment, API ou features.
O comando e o mecanismo de promoção que a equipa já tinha continuam a ser os
mesmos. A alteração acrescenta o modelo, as variantes e o suporte de treino e
registo necessário para as integrar.

## Resultados e curvas

- `cross_validation.csv`: macro-F1 exterior, recall/precision, tempo, épocas
  executadas (`iterations`), melhor época e contagens internas.
- `validation_details.json`: curvas por época (`training_history`), loss do treino,
  loss interna e macro-F1 interno.
- `selection.json`: candidato e proveniência; o modelo inclui `history_` do ajuste final.
- MLflow, quando ativado pelo treino existente: parâmetros, métricas `fit_*`,
  curvas `inner_<fold>_*` e o artefacto `validation.json` nos runs dos candidatos.

Comparar macro-F1 exterior, estabilidade entre folds, recall/precision de atrasos
graves e custo. Não há demonstração de melhoria face à produção sem essa execução.
As três variantes usam uma seed; ganhos pequenos devem ser confirmados com outras
seeds. Mantém-se a limitação conhecida de a promoção usar o mesmo teste histórico.

## Serialização e contrato

O treino usa PyTorch CPU. Só arrays NumPy de pesos, biases e metadados simples
são guardados. `predict()` usa camadas densas e ReLU, sem dropout, tal como o
checkpoint em avaliação. O registo skops inclui o novo tipo permitido.

O contrato de inferência e as features não são alterados por este modelo.
A branch parte da main atual, incluindo a monitorização integrada pelos colegas;
a comparação usa os oito inputs de short.json e data/processed. Não há alterações
a shortv2.json, dados DVC, workflows, API ou deployment.

## Verificação do modelo

```bash
uv run --frozen python -m pytest tests/test_regularized_dnn.py \
  tests/test_model_experiments.py -v
```

Os testes cobrem corte temporal, gap, preparação isolada, early stopping,
restauração do melhor checkpoint, repetibilidade, serialização, configuração,
curvas e treino completo em dados sintéticos. Não medem ganhos nos dados reais.
