# Redes profundas regularizadas

Os candidatos `RegularizedTorchMLPClassifier` usam dropout, AdamW com
weight decay e early stopping temporal. São hipóteses de melhoria; a implementação
não demonstra que ultrapassem os modelos existentes ou a produção.

| Candidato | Camadas escondidas | Learning rate | Dropout | Weight decay |
| --- | --- | --- | --- | --- |
| regularized_dnn_medium | 256, 128, 64 | 0.001 | 0.25 | 0.0001 |
| regularized_dnn_deep | 256, 128, 64, 32 | 0.0005 | 0.30 | 0.0005 |
| regularized_dnn_compact | 128, 64, 32 | 0.0003 | 0.20 | 0.0001 |

Todas têm até **60 épocas**, batches de **512**, pesos de classe calculados só
no treino interno e seed 42. A configuração atualmente usada pelo treino, `short.json`, mantém os
sete candidatos não neuronais e as três DNNs originais, e acrescenta oito experiências
da compacta. São dezoito candidatos mais
a referência maioritária criada pelo treino. Os oito inputs e os Parquet base
são os que a pipeline atual da equipa já utiliza. Não há alteração do critério de promoção.

## Experiências da compacta

Na execução MLflow `d8ba5d8ea69b47a79ca7f75aefddb539`, concluída em 10/12/2026,
o SVC obteve macro-F1 médio de 0.373244 e a compacta de 0.366295 nos três folds.
A compacta melhorou o F1 das duas classes de atraso, mas piorou na classe pontual.
As curvas internas mostraram loss de treino a descer enquanto a de validação
piorava; todos os ajustes das três DNNs terminaram antes das 60 épocas.

As novas variantes testam hipóteses para reduzir esse desvio e os falsos alarmes;
não são resultados de melhoria já demonstrados:

| Família | Camadas | Pesos de classe | Weight decay |
| --- | --- | --- | --- |
| `regularized_dnn_compact` (referência existente) | 128, 64, 32 | `balanced` | 0.0001 |
| `regularized_dnn_compact_sqrt` | 128, 64, 32 | `sqrt_balanced` | 0.0001 |
| `regularized_dnn_compact_unweighted` | 128, 64, 32 | sem ponderação (`null`) | 0.0001 |
| `regularized_dnn_small_balanced_wd*` | 64, 32 | `balanced` | 0.0001 e 0.001 |
| `regularized_dnn_small_sqrt_wd*` | 64, 32 | `sqrt_balanced` | 0.0001 e 0.001 |
| `regularized_dnn_small_unweighted_wd*` | 64, 32 | sem ponderação (`null`) | 0.0001 e 0.001 |

Mantêm-se learning rate 0.0003, dropout 0.20, batch 512 e o protocolo temporal.
Este conjunto permite comparar primeiro a ponderação na compacta; depois a
dimensão com a mesma ponderação; e finalmente o weight decay na rede menor.
O cruzamento das três ponderações com os dois valores de decay na rede menor
evita ter de adivinhar antecipadamente qual ponderação vai ganhar.

Com `balanced`, cada peso é `N / (3 * N_classe)`, calculado apenas nas linhas
do treino interno. `sqrt_balanced` usa a raiz quadrada desse valor, reduzindo
a razão entre as penalizações das classes raras e da classe pontual.
Sem ponderação, os três pesos são 1. Nem o gap nem a validação interna/externa
entram nesta contagem. Os pesos efetivos ficam em `class_weights_` no modelo.
O modo configurado já aparece no parâmetro `class_weight` dos runs MLflow
quando tem valor; `null` corresponde à ausência de ponderação.

Comparar macro-F1 e F1 por classe, precisão/recall de atrasos, matriz de confusão,
curvas internas e estabilidade por fold. As losses ponderadas de modos diferentes
representam objetivos diferentes; não escolher a melhor ponderação comparando
apenas o valor absoluto dessas losses.

Depois de identificar uma configuração promissora, repetir com três seeds
(por exemplo 42, 17 e 123) e comparar a média e a dispersão, sem escolher apenas
a seed de melhor resultado. Cada variante neuronal aceita `random_state`, que
sobrepõe a seed da rede sem mudar a seed global nem a amostra mensal preparada.
Essa confirmação fica para depois desta primeira comparação; não se triplicam
automaticamente todos os candidatos nesta configuração. O teste histórico não
deve orientar estes ajustes. A repetição de experiências sobre os mesmos folds
também pode sobreajustar a escolha de hiperparâmetros.

Não se ajustam limiares nem a regra multiclasses nesta etapa. O early stopping
e a recuperação do melhor checkpoint mantêm-se. Há oito novos ajustes por fold
(24 ajustes adicionais no total), pelo que o próximo treino terá maior custo.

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

As variantes estão na configuração ativa `configs/short.json`.
Para usar a configuração atual da equipa, com os Parquets base previamente
recuperados pelo DVC e o ambiente do projeto instalado:

```bash
uv run --frozen python train.py --phase train \
  --config configs/short.json --no-tracking
```

Este comando compara os candidatos nos folds e guarda o vencedor local sem
avaliar o holdout nem publicar no MLflow. Não foi executado treino completo nos
dados reais destas novas experiências nesta implementação. Se já existir um artefacto com outro contexto,
rever e acrescentar `--retrain` para repetir os ajustes. O custo aumenta com as
oito variantes novas; o tempo depende da época de paragem de cada ajuste.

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
As variantes ativas usam uma seed; ganhos pequenos devem ser confirmados com outras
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
