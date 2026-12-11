# Artefactos e contrato de inferência

## Artefactos do treino

| Caminho base | Conteúdo |
| --- | --- |
| `models/model.joblib` | Pipeline completo: preparação e classificador. |
| `models/selection.json` | Variante escolhida, critério, contexto, hash e informação do ajuste. |
| `models/model_metadata.json` | Inputs, classes, estimador e proveniência; gerado na avaliação. |
| `reports/generated/baseline/cross_validation.csv` | Métricas e informação de treino por candidato/fold. |
| `reports/generated/baseline/validation_details.json` | Métricas detalhadas e curvas disponíveis. |
| `reports/generated/baseline/holdout.json` | Avaliação do vencedor e da referência no teste histórico. |
| `reports/generated/baseline/holdout_subgroups.csv` | Resultados por mês, companhia e origem. |

Configurações históricas/estendidas têm diretórios próprios, definidos por
`training_paths()` em `src/flight_delay/models/training.py`. Os artefactos
locais ficam fora do Git. As tabelas em `reports/tables/` são resultados
versionados de execuções identificadas, não um espelho do Registry.

O MLflow publica o pipeline como `model`, em formato `skops`, com os tipos
necessários autorizados em `models/tracking.py` e dependências da execução.
O pacote `flight_delay` acompanha o artefacto. A lista varia com o estimador e
o transformador; não se deve autorizar genericamente todo o conteúdo de um
ficheiro recebido. As redes PyTorch exportam pesos NumPy para inferência.

## API

`scripts/app.py` expõe `/health`, `/classify` e `/labels`. `/classify` recebe
`{"instances": [...]}` e devolve `{"classifications": [...]}` com a ordem e o
número de voos preservados. Labels válidas: `on_time`, `moderate_delay`,
`severe_delay`. Exemplo executável: [classify_request.json](../examples/classify_request.json).

| Input base | Nome aceite na avaliação BTS |
| --- | --- |
| `FlightDate` | `FL_DATE` |
| `Reporting_Airline` | `OP_UNIQUE_CARRIER` |
| `Origin` / `Dest` | `ORIGIN` / `DEST` |
| `CRSDepTime` / `CRSArrTime` | `CRS_DEP_TIME` / `CRS_ARR_TIME` |
| `CRSElapsedTime` | `CRS_ELAPSED_TIME` |
| `Distance` | `DISTANCE` |

Os oito campos são obrigatórios no contrato base. O pipeline trata ausências
permitidas e categorias novas sem reajustar encoders. Um modelo `extended_raw`
usa também o esquema serializado. Campos de outcome presentes na tabela não
entram automaticamente nas features.

Pedidos identificados por `mode` (`sandbox` ou `live`) e `request_id` são
persistidos para receber feedback. `/labels` exige essa chave, uma lista de
labels válidas e um objeto `outcome` por label, na mesma ordem. A associação
alimenta a monitorização preditiva e, nos modelos que o usam, o contexto histórico.
Sem modelo carregado, `/health` e `/classify` devolvem 503; erros de input
devolvem 400. Outros erros são registados nos logs e têm resposta controlada.

## Carregar e executar

- Local: `MODEL_PATH` aponta para o joblib; por omissão, `models/model.joblib`.
- Registry: definir `MLFLOW_MODEL_NAME` e `MLFLOW_MODEL_VERSION` ou `MODEL_ALIAS`.
  A versão numérica tem prioridade quando ambos estão presentes.
- `MODEL_VERSION` identifica a revisão exposta por `/health` e não seleciona,
  por si só, a versão do Registry. O workflow de produção fixa a versão numérica.

```bash
uv run --frozen python scripts/predict.py --input examples/classify_request.json
docker compose up --build flask_app
```

O Compose local publica a API em `localhost:8081`; o deploy publica a porta 9000
na VM e usa 9001 para testes temporários de staging. O serviço local monta
`./models` em leitura e o volume `leaderboard-data`; o deploy usa o volume
persistente `flight-delay-leaderboard`. Não são o mesmo volume.

Para treino em container, com CSV recuperados e variáveis MLflow configuradas
(ou acrescentando `--no-tracking` ao comando de treino):

```bash
docker compose --profile training run --build --rm train
```

O perfil lê `./dataset` (`DATASET_DIR` permite outra pasta) e preserva saídas em
`data/`, `models/` e `reports/`. Ver [treino](baseline-workflow.md),
[pipeline](pipeline.md) e [monitorização](monitoring.md) para os restantes fluxos.
