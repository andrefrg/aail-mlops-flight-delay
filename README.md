# Flight delay severity prediction

Projeto de MLOps de Laboratório Avançado de Inteligência Artificial (2026/2027).
Prevê `on_time` (<15 min), `moderate_delay` (15 a <60 min) ou `severe_delay`
(>=60 min) com dados BTS de 2022–2023. O sistema inclui preparação versionada,
comparação temporal, MLflow, API batch, CI/CD e monitorização.

## Arquitetura

```text
CSV BTS -> DVC / Parquet -> treino e avaliação -> MLflow Registry
                                                |
GitHub Actions: CI -> Delivery -> Staging -> Deployment
                                                |
                                     API /classify e /labels
                                                |
                                 SQLite -> monitor -> Prometheus -> Grafana
                                                |
                          alertas + labels live -> Continuous Training
```

O runner `vm01` executa treino; `vm03` executa staging, produção e monitorização.
O MLflow e o remote SSH do DVC são serviços separados do processo de treino.
Ver [pipeline e operação](docs/pipeline.md) para os cinco workflows, condições
de promoção, configuração das VMs e limites do Continuous Training.

## Executar localmente

Python >=3.10 e acesso ao remote DVC pela rede/VPN do DEI. Na raiz:

```bash
python -m pip install uv==0.9.5
uv sync --frozen
uv tool install 'dvc[ssh]>=3,<4'
dvc pull data/processed
uv run --frozen python train.py --config configs/tuned_boosting.json --no-tracking
uv run --frozen python scripts/predict.py --input examples/classify_request.json
```

O treino guarda `models/model.joblib` e os relatórios locais. Se já existir um
modelo com contexto diferente, rever a alteração e usar `--retrain` para repetir
o treino e substituir esses artefactos. Sem `--no-tracking`, é necessário
configurar o [acesso ao MLflow](docs/README_mlflow.md).

| Execução | Configuração |
| --- | --- |
| `train.py` sem `--config` | `configs/short.json` |
| Treino automático do workflow 2 | `configs/tuned_boosting.json` |
| Preparação base do DVC | parâmetros de preparação de `configs/short.json` |

As configurações e o seu âmbito estão no [guia de dados e treino](docs/baseline-workflow.md).
A configuração da execução determina os candidatos; o modelo em produção é
identificado pela versão MLflow carregada pela API, não por esta tabela.

## API local com Docker

Depois de treinar o modelo local:

```bash
docker compose up --build flask_app
curl -f http://localhost:8081/health
curl -H 'Content-Type: application/json' \
  --data-binary @examples/classify_request.json http://localhost:8081/classify
```

O Compose local carrega `./models/model.joblib`; o deploy nas VMs carrega uma
versão do Registry. Contrato, variáveis e artefactos: [inferência](docs/model-handoff.md).
O perfil opcional `docker compose --profile training run --build --rm train`
prepara/treina a partir de `./dataset/`; `DATASET_DIR` permite outra pasta.

## Documentação

- [Dados, configurações, folds e comandos de treino](docs/baseline-workflow.md).
- [Features base, derivadas e contexto histórico](docs/feature-engineering.md).
- [Seleção de candidatos e consulta de métricas](docs/automatic-model-selection.md).
- [MLflow: cliente, servidor e persistência](docs/README_mlflow.md).
- [CI/CD e Continuous Training](docs/pipeline.md).
- [Monitorização: arquitetura e qualidade preditiva](docs/monitoring.md).
- [Monitorização: instalação e diagnóstico](monitoring/README.md).
- [Auditoria inicial dos dados](docs/data-audit.md).
- [Experiências com DNNs regularizadas](docs/regularized-dnn.md).
- [Índice dos resultados históricos](experiments/README.md).

Os notebooks documentam a auditoria e o baseline iniciais. Os resultados em
`reports/tables/` e os relatórios históricos não identificam o modelo atualmente
em produção. Para isso, consultar o Registry e `/health` da API.

## Verificação local

```bash
PYTHONPATH=src:tests:. uv run --frozen python -m pytest tests --ignore=tests/test_e2e.py
```

Os E2E exigem uma API em execução e usam `API_BASE_URL` (ver `tests/test_e2e.py`).
A seleção de testes executada na CI está no workflow 1. Dados, modelos, bases
SQLite e credenciais locais ficam fora do Git.
