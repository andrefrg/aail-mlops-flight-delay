# Seleção, métricas e MLflow

## Seleção dentro de uma execução

`training.py` constrói os candidatos da configuração e ajusta-os nos três folds
expansivos. A referência `majority` usa a classe mais frequente e fica fora da
seleção. `mean_validation_macro_f1` dá o mesmo peso a cada fold; empates seguem a
ordem da configuração. A opção histórica `mean_validation_accuracy` também é
suportada. Métricas incompletas ou não finitas impedem a seleção.

O workflow 2 usa `configs/tuned_boosting.json`. O CLI sem `--config` usa
`configs/short.json`. Os parâmetros concretos pertencem a esses ficheiros;
[baseline-workflow.md](baseline-workflow.md) descreve dados, folds e comandos.

A comparação usa os mesmos períodos exteriores. As DNNs regularizadas e os
boosting configurados com early stopping/threshold tuning reservam os últimos
15% dos dias observados do treino, com sete dias de gap, para validação interna.
A preparação é ajustada só na parte interna de treino. O boosting escolhe a
iteração com o seu mecanismo de early stopping e, quando pedido, ajusta
multiplicadores das probabilidades de classe para macro-F1 nessa reserva.
A DNN escolhe o checkpoint por macro-F1 interno. Essa reserva reduz as linhas
usadas para otimizar estes modelos; o trimestre exterior continua separado.

Depois da seleção, ajusta-se o vencedor no histórico permitido e avalia-se o
modelo guardado no teste histórico. Não há refit posterior com esse teste.
As métricas por classe e subgrupo devem acompanhar o macro-F1: maior recall de
atrasos pode coexistir com mais falsos alarmes. O teste de julho–dezembro de
2023 já foi observado em experiências anteriores.

## O que consultar no MLflow

Na experiência `voos-classification`:

1. Abrir a run principal `selection-train` e verificar `selected_variant`,
   `selection_metric` e os hashes de configuração/dados.
2. Expandir as runs filhas dos candidatos. `selected=true` identifica o vencedor;
   `role=reference` identifica a referência maioritária.
3. Comparar `cv_macro_f1_mean` e `cv_macro_f1_std`, além de precision/recall.
   `validation_*` usa um step por fold; `validation.json` inclui nomes dos folds,
   métricas por classe e matrizes de confusão.
4. Nas DNNs, consultar `fit_*`, curvas `inner_<fold>_*` e `training_history`.
5. Nos artefactos da run principal, consultar configuração, manifesto, seleção,
   CSV por fold, avaliação final e resultados por subgrupo, quando disponíveis.
6. No Registry `voos-model`, abrir a versão do vencedor e seguir a ligação à run.
   Os candidatos não vencedores têm runs, mas não novas versões no Registry.

`cv_*` representa validação; `test_*` representa o teste. As chaves históricas
`accuracy`, `macro_f1` e restantes métricas sem prefixo na run principal também
representam o teste. Runs de reutilização/avaliação/publicação ficam identificadas
por `execution_type`; não representam necessariamente um novo treino.
Configuração de acesso: [README_mlflow.md](README_mlflow.md).

## Promoção no fluxo CI/CD

O treino regista o vencedor. Quando recebe `COMMIT_SHA`, cria um alias desse SHA
para a versão registada. Os workflows testam a API, promovem para `staging` e
só depois avaliam a passagem a `production`.

A implementação atual em `model_promotion/promote_model.py`:

- exige `test_macro_f1` finito do candidato;
- aceita o primeiro deploy se ainda não existir produção;
- não promove se a produção já usar essa versão;
- no mesmo grupo de protocolo, exige macro-F1 de teste estritamente superior;
  ausência da métrica da produção bloqueia a comparação;
- numa mudança de grupo de protocolo, aprova o candidato sem comparar os scores
  offline dos dois modelos.

Os grupos são `history` (features históricas), `extended_raw` e `pre_departure`
(base e `schedule_enriched`). Essa exceção de mudança de protocolo é uma decisão
implementada; não demonstra que o novo modelo supera produção. A API de produção
carrega a versão numérica aprovada. O Continuous Training compara num conjunto
live e tem um fluxo distinto: [pipeline.md](pipeline.md).

## Registo histórico: validação de 22 de novembro de 2026

Foram executados 54 testes locais e 15 subtests. A seleção de então escolheu
`balanced_forest`, macro-F1 médio de validação 0,351914. No teste histórico,
macro-F1 foi 0,364194 e accuracy 0,522962. A execução
`5fe9047ec5d3497690593740b9f6ccc5` terminou no servidor com cinco runs de
candidatos e uma referência; o vencedor foi registado como `voos-model`, versão 6.
O modelo dessa versão reproduziu as previsões locais no exemplo de dois voos.
Esse registo validou publicação/carregamento, não uma promoção nem o estado atual
da produção. Tabelas e outras comparações: [experiments](../experiments/README.md).
