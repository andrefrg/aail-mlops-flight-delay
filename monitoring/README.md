# Stack de monitorização

Stack compatível com Docker 20.10 e `docker-compose` 1.29.2. A API é lançada
pelo workflow de produção; o Compose gere o monitor, Prometheus e Grafana.
Todos os serviços usam a rede `monitoring_default`; o monitor partilha o volume
`flight-delay-leaderboard` com a API. Os dados de Prometheus e Grafana
permanecem nos volumes existentes.

## Pré-requisitos e arranque

- Docker e `docker-compose` 1.29.2 na VM `vm03-deploy`.
- Volumes existentes `flight-delay-leaderboard`,
  `monitoring_prometheus_data` e `monitoring_grafana_data`.
- Secret `GRAFANA_ADMIN_PASSWORD` no GitHub para deploy automatizado.
- Para arranque manual, criar uma password local forte e não a versionar.

Na raiz do repositório:

```bash
cp monitoring/environment.example .env.monitoring
```

Edita `.env.monitoring`; mantém `MONITOR_API_HEALTH_URL` como
`http://flight-delay-api:8000/health` e `MONITOR_API_VOLUME` igual ao volume
montado pela API. A password neste ficheiro é local e fica ignorada pelo Git.
Não a coloques em `environment.example`.
No GitHub, define a variável de repositório `MONITORING_ENABLED` como `true`;
o workflow passa esse valor à API como `MONITORING_ENABLED=true` e obtém a
password Grafana do secret `GRAFANA_ADMIN_PASSWORD`.

No deploy de produção, o workflow configura o Grafana e o Prometheus para
escutar em todas as interfaces da VM (`0.0.0.0`); não é necessário criar
variáveis de bind no GitHub nem versionar o IP da VM. Acede aos serviços pelo
IP da VM nas portas 3000 (Grafana) e 9090 (Prometheus). O ficheiro de exemplo
mantém `127.0.0.1` para arranques manuais locais. O Prometheus não tem
autenticação: restringe o acesso exposto com firewall/regras de rede. O Grafana
continua a exigir a password configurada. O túnel SSH continua a funcionar:

```bash
ssh -L 3000:localhost:3000 -L 9090:localhost:9090 admin@vm03-deploy
```

```bash
docker network inspect monitoring_default >/dev/null 2>&1 || docker network create monitoring_default
docker volume create monitoring_prometheus_data
docker volume create monitoring_grafana_data
docker-compose --env-file .env.monitoring -f monitoring/docker-compose.yml config --quiet
docker-compose --env-file .env.monitoring -f monitoring/docker-compose.yml up -d --build
docker-compose --env-file .env.monitoring -f monitoring/docker-compose.yml ps
```

Os comandos de criação são idempotentes. O compose declara a rede e os volumes
de Prometheus/Grafana como externos, para que não sejam removidos por `down`.
A imagem `monitor` corre como uid/gid 999, igual à API, e usa o healthcheck
`/health` na porta 9101.

## Migração sem perder o histórico

Faz a migração numa janela de manutenção. Para obter um backup consistente,
para primeiro os serviços antigos e arquiva os volumes fora do repositório:

```bash
cd "$HOME/monitoring"
docker-compose stop
mkdir -p "$HOME/monitoring-backups"
docker run --rm -v monitoring_prometheus_data:/source:ro -v "$HOME/monitoring-backups:/backup" busybox \
  tar czf "/backup/prometheus-$(date +%Y%m%d%H%M%S).tar.gz" -C /source .
docker run --rm -v monitoring_grafana_data:/source:ro -v "$HOME/monitoring-backups:/backup" busybox \
  tar czf "/backup/grafana-$(date +%Y%m%d%H%M%S).tar.gz" -C /source .
```

Depois, remove os containers manuais/antigos sem apagar volumes:

```bash
docker rm -f flight-delay-monitor
docker rm -f flight-delay-api
cd "$HOME/monitoring"
docker-compose down
```

**Não uses `docker-compose down -v` nem `docker volume rm`.** O `down` antigo
pode remover `monitoring_default`; o workflow recria a rede, e o Compose novo
volta a usar os volumes externos com os mesmos nomes. Faz o deploy pela GitHub
Action de produção; ela cria o env-file temporário, repara as permissões do
volume da API, lança API e monitorização, e remove o env-file no fim.

Confirma no host que os três volumes continuam presentes:

```bash
docker volume inspect flight-delay-leaderboard monitoring_prometheus_data monitoring_grafana_data
docker ps --filter name=flight-delay-api
docker ps --filter name=flight-delay-monitor
docker ps --filter name=prometheus
docker ps --filter name=grafana
```

O volume existente do Grafana conserva a password que já estava configurada;
`GF_SECURITY_ADMIN_PASSWORD` só é aplicada na inicialização de um volume novo.

## Verificação

Após o arranque, espera pelo menos um intervalo de recolha (30 s):

```bash
curl -f http://127.0.0.1:9000/health
curl -f http://127.0.0.1:9101/health
curl -f http://127.0.0.1:9101/metrics
curl -f http://127.0.0.1:9090/-/healthy
curl -f http://127.0.0.1:9090/targets
curl -f http://127.0.0.1:9090/api/v1/targets
curl -f http://127.0.0.1:9090/api/v1/rules
curl -G --data-urlencode 'query=flight_api_up' http://127.0.0.1:9090/api/v1/query
docker run --rm --entrypoint /bin/promtool -v "$PWD/monitoring:/etc/prometheus:ro" \
  prom/prometheus:v3.16.0 check config /etc/prometheus/prometheus.yml
docker run --rm --entrypoint /bin/promtool -v "$PWD/monitoring:/etc/prometheus:ro" \
  prom/prometheus:v3.16.0 check rules /etc/prometheus/rules.yml
```

Esperado: a API responde com `status=ok` e `monitoring_write_ok=true`; monitor
e Prometheus respondem HTTP 200; `/api/v1/targets` mostra os jobs `prometheus`
e `flight-monitor` como `up`; a consulta devolve `flight_api_up` com valor `1`.
`/api/v1/rules` deve listar seis regras. No Prometheus, abre `/alerts` e
confirma que estão carregadas. Sem tráfego, os painéis de taxa e p95 podem não
ter dados; envia pedidos válidos a `/classify` para os exercitar.

Abre o Grafana em `http://127.0.0.1:3000` e entra com o utilizador/password
configurados. Os painéis usam o datasource provisionado com UID
`flight-prometheus`. Para aceder do computador local:

```bash
ssh -L 3000:localhost:3000 -L 9090:localhost:9090 user@vm03-deploy
```

Depois abre `http://localhost:3000` e `http://localhost:9090`. Para verificar
que o histórico foi preservado, consulta no Prometheus um intervalo que inclua
o período anterior à migração (dentro dos sete dias de retenção):

```bash
start=$(date -u -d '24 hours ago' +%s)
end=$(date -u +%s)
curl -G --data-urlencode 'query=flight_http_requests_total' \
  --data-urlencode "start=$start" --data-urlencode "end=$end" \
  --data-urlencode 'step=1m' http://127.0.0.1:9090/api/v1/query_range
```

Confirma também que os dashboards e utilizadores existentes continuam no
Grafana.

## Resolução de problemas

Se o Grafana registar `Datasource provisioning error: data source not found`,
pode existir no volume persistente um datasource antigo chamado `Prometheus`,
criado sem UID fixo. O provisioning atual usa o mesmo nome com UID
`flight-prometheus`; `deleteDatasources` remove o datasource antigo antes de
criar o novo. Isto altera a configuração do datasource no Grafana, não apaga o
histórico de métricas guardado no volume do Prometheus.

## Qualidade do modelo

Ativar `MONITORING_ENABLED=true` agrega previsões por modo, dimensão e subgrupo,
e bins de drift por hora. Os agregados ficam em
`/app/data/monitoring/metrics.sqlite3`, com limite configurável
`MONITORING_MAX_DB_MB` (16 MB por defeito). Os bins antigos são removidos após
14 dias.

Gerar o perfil:

```bash
PYTHONPATH=src:. python scripts/build_reference_profile.py \
  --sample data/processed/monthly_sample.parquet \
  --config configs/baseline.json \
  --output data/monitoring/reference.json
```

O perfil é pequeno e contém apenas quantis, categorias conhecidas/top e
proporções de referência. Não colocar o perfil na imagem do monitor. No
workflow de produção o modelo é identificado pelo alias igual ao SHA do commit;
o passo de deploy tenta descarregar `selection/reference.json` do artefacto
MLflow dessa run para `/app/data/monitoring/reference.json`. Falha em descarregar
não derruba API nem monitor: remove uma referência antiga para evitar comparar
com o modelo errado, e `FlightReferenceProfileMissing` fica visível. Se o
ficheiro antigo não puder ser removido, o deploy falha em vez de servir com
referência sabidamente desatualizada.
Para gerar e anexar um perfil ao modelo que já tem o alias `production`, sem
retreinar, configura `MLFLOW_TRACKING_URI` e `MLFLOW_MODEL_NAME` para o MLflow
existente e executa o mesmo comando com `--model-alias production`. O script
usa o `run_id` do modelo apontado pelo alias e regista `selection/reference.json`
nesse run. A amostra de treino e a configuração devem corresponder à versão do
modelo; o perfil aplica o corte de treino final em `holdout_start - gap_days`.

As métricas incluem `flight_feature_psi`, `flight_feature_unseen_ratio`,
`flight_feature_missing_ratio`, matrizes de confusão e lotes de labels.
`mode="live"` é usado pelos alertas. Limiares: macro-F1 gap `< -0.10`, recall
severe gap `< -0.15`, PSI `> 0.25` crítico e `> 0.10` aviso. O recall global
severe tem placeholder `0.50` marcado `CALIBRATE`; ajustar à validação.

Validar regras locais:

```bash
docker run --rm --entrypoint /bin/promtool \
  -v "$PWD/monitoring:/etc/prometheus:ro" \
  prom/prometheus:v3.16.0 check config /etc/prometheus/prometheus.yml
docker run --rm --entrypoint /bin/promtool \
  -v "$PWD/monitoring:/etc/prometheus:ro" \
  prom/prometheus:v3.16.0 check rules /etc/prometheus/rules.yml
docker run --rm --entrypoint /bin/promtool \
  -v "$PWD/monitoring:/etc/prometheus:ro" \
  prom/prometheus:v3.16.0 check rules /etc/prometheus/rules_quality.yml
```
