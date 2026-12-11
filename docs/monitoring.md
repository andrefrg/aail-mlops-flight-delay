# Monitorização

A monitorização tem duas camadas: funcionamento da API e qualidade das previsões.
Instalação, volumes, comandos e diagnóstico estão no
[runbook da stack](../monitoring/README.md).

## Recolha e persistência

Com `MONITORING_ENABLED=true`, os workers Gunicorn escrevem agregados em SQLite
WAL no volume `flight-delay-leaderboard`. O processo `scripts/monitor.py` lê esses
agregados, consulta `/health` da API e expõe `/metrics` ao Prometheus. A API e o
monitor correm como uid/gid 999. Prometheus recolhe/avalia a cada 30 segundos;
Grafana usa o datasource provisionado `flight-prometheus`.

Os agregados operacionais incluem rota, status HTTP, contagem, duração e buckets
de latência; não guardam corpos de pedidos. A latência mede o processamento da
API, não o percurso pela rede. Os lotes identificados são guardados separadamente
pela integração de leaderboard para associação posterior às labels.

## Métricas e alertas

- **Operacionais:** disponibilidade da API, escrita SQLite, atualidade do monitor,
  pedidos por status, respostas 5xx e latência p95. Regras em `monitoring/rules.yml`.
- **Preditivas:** contagens de previsões e matrizes de confusão globais e por
  companhia/origem; derivação de macro-F1 e recall grave em janelas de 6 horas.
  `/labels` associa feedback ao lote `(mode, request_id)`; a mesma associação não
  é contada novamente. Antes das labels, só há previsões e distribuição de inputs.
- **Drift:** PSI, categorias desconhecidas e valores ausentes contra um perfil
  de referência. Os bins são agregados por hora; a janela de consulta é de 24 h
  por omissão (`DRIFT_WINDOW_HOURS`). Bins antigos são removidos após 14 dias.

As regras de qualidade estão em `monitoring/rules_quality.yml` e os cenários de
regras em `monitoring/tests/rules_quality_test.yml`. Os alertas usam `mode=live`
e exigem suporte mínimo. Atualmente:

| Condição | Limiar na regra |
| --- | --- |
| Gap de macro-F1 do subgrupo face ao global | < -0.10 |
| Gap de recall grave do subgrupo | < -0.15 |
| Recall grave global baixo | < 0.09 |
| PSI moderado / alto | > 0.10 / > 0.25 |
| Fração de categorias desconhecidas | > 0.05 |

`Month` e `DayOfWeek` aparecem nas métricas/painéis, mas são excluídos dos dois
alertas PSI para reduzir alertas sazonais esperados nas rondas. O comentário
`CALIBRATE` que ainda menciona 0.50 no YAML está desatualizado: a expressão usa
0.09. Rever limiares com a validação de cada modelo, não apenas pelo comentário.

Sem Alertmanager, os estados estão disponíveis no Prometheus/Grafana, sem
notificações externas. O CT consulta um subconjunto de alertas `firing`; o
fluxo e os critérios estão em [pipeline.md](pipeline.md).

## Perfil de referência

`scripts/build_reference_profile.py` filtra a amostra preparada pelo cutoff
final (`holdout_start - gap_days`) e guarda quantis, categorias e proporções
em `reference.json`. O workflow 2 usa a configuração do treino e anexa
`selection/reference.json` à run MLflow. O workflow 4 instala esse artefacto no
volume partilhado ao lançar a API.

Se o artefacto faltar, o downloader remove uma referência antiga e o deploy pode
continuar com o alerta `FlightReferenceProfileMissing`. Se não conseguir remover
a referência antiga, falha. Não comparar inputs com um perfil de outra versão.
O fluxo CT atual não faz a mesma instalação automática de um perfil novo.

Para gerar um perfil manual, usar **a amostra e a configuração da versão alvo**:

```bash
uv run --frozen python scripts/build_reference_profile.py \
  --sample data/processed/monthly_sample.parquet \
  --config configs/tuned_boosting.json \
  --output data/monitoring/reference.json
```

Acrescentar `--model-alias ALIAS` para o anexar à run desse modelo, com as
variáveis MLflow configuradas. Confirmar a correspondência dos dados/configuração
antes de modificar artefactos de uma versão existente.

## Verificação do código

```bash
PYTHONPATH=src:tests:. uv run --frozen python -m pytest \
  tests/test_monitoring.py tests/test_quality_monitoring.py tests/test_api.py
```

Os testes locais verificam agregados, concorrência, duplicados, labels, bins e
falhas de armazenamento. Estado e persistência dos serviços na VM exigem a
verificação operacional descrita no runbook.
