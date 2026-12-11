# Operar a stack de monitorização

O Compose gere monitor, Prometheus e Grafana. A API é lançada pelo workflow de
produção. A arquitetura e os limiares estão em [docs/monitoring.md](../docs/monitoring.md);
a cadeia de deploy/CT em [docs/pipeline.md](../docs/pipeline.md).

## Pré-requisitos

Na VM do runner `vm03`: Docker acessível pelo utilizador, `docker-compose`
compatível com a instalação da equipa (20.10/1.29.2), rede `monitoring_default`
e volume da API `flight-delay-leaderboard`. Prometheus e Grafana usam volumes
externos `monitoring_prometheus_data` e `monitoring_grafana_data`.

`bash scripts/check_monitoring_host.sh`, executado na VM, consulta Docker e
exige pelo menos 5 GiB livres no seu filesystem e 1.5 GiB de memória disponível.
É uma verificação de margem inicial; não mede o pico de treino.

No GitHub, configurar `GRAFANA_ADMIN_PASSWORD` e `MONITORING_ENABLED=true`.
O deploy cria um env-file temporário, prepara rede/volumes e permissões, constrói
o monitor e atualiza os serviços. O ficheiro temporário é removido no fim.
O monitor partilha uid/gid 999 com a API.

## Arranque manual

Na raiz do repositório, **na VM que serve a API**:

```bash
cp monitoring/environment.example .env.monitoring
```

Preencher a password local e confirmar volume e health URL. `.env.monitoring`
fica fora do Git. O volume da API tem de existir e conter os dados pretendidos;
não o substituir por um volume vazio.

```bash
bash scripts/check_monitoring_host.sh
docker volume inspect flight-delay-leaderboard
docker network inspect monitoring_default >/dev/null 2>&1 || docker network create monitoring_default
docker volume create monitoring_prometheus_data
docker volume create monitoring_grafana_data
docker-compose --env-file .env.monitoring -f monitoring/docker-compose.yml config --quiet
docker-compose --env-file .env.monitoring -f monitoring/docker-compose.yml up -d --build
docker-compose --env-file .env.monitoring -f monitoring/docker-compose.yml ps
```

Por omissão, o arranque manual publica Grafana/Prometheus em `127.0.0.1`; o
workflow de produção usa `0.0.0.0`. Portas: API 9000, monitor 9101 (localhost),
Prometheus 9090 e Grafana 3000. O Prometheus não tem autenticação; restringir o
acesso exposto pela rede/firewall. Para um túnel a partir do computador local:

```bash
ssh -L 3000:localhost:3000 -L 9090:localhost:9090 UTILIZADOR@VM_DEPLOY
```

Depois abrir `http://localhost:3000` e `http://localhost:9090`.

## Verificar funcionamento

Esperar pelo menos um intervalo de recolha (30 s):

```bash
curl -f http://127.0.0.1:9000/health
curl -f http://127.0.0.1:9101/health
curl -f http://127.0.0.1:9101/metrics
curl -f http://127.0.0.1:9090/-/healthy
curl -f http://127.0.0.1:9090/api/v1/targets
curl -f http://127.0.0.1:9090/api/v1/rules
curl -G --data-urlencode 'query=flight_api_up' http://127.0.0.1:9090/api/v1/query
```

Esperado: API com `status=ok` e `monitoring_write_ok=true`, monitor saudável,
jobs `prometheus` e `flight-monitor` como `up` e `flight_api_up=1`. Consultar
`/alerts` no Prometheus e o dashboard Grafana com datasource UID
`flight-prometheus`. Sem tráfego/labels, alguns painéis não têm dados; enviar
pedidos a `/classify` e feedback identificado a `/labels` para exercitar qualidade.

Para validar configuração e regras, a partir da raiz:

```bash
docker run --rm --entrypoint /bin/promtool -v "$PWD/monitoring:/etc/prometheus:ro" \
  prom/prometheus:v3.16.0 check config /etc/prometheus/prometheus.yml
docker run --rm --entrypoint /bin/promtool -v "$PWD/monitoring:/etc/prometheus:ro" \
  prom/prometheus:v3.16.0 check rules /etc/prometheus/rules.yml /etc/prometheus/rules_quality.yml
docker run --rm --entrypoint /bin/promtool -v "$PWD/monitoring:/etc/prometheus:ro" \
  prom/prometheus:v3.16.0 test rules /etc/prometheus/tests/rules_quality_test.yml
```

A CI atual chama `check config` e `check rules` para `rules.yml`; a lista de
validações automáticas está no workflow 1. Ter testes no repositório não implica
que todos sejam chamados pela CI.

## Persistência e migração de instalações antigas

Prometheus tem retenção de sete dias/1 GB; os limites de memória/CPU e rotação
de logs estão no Compose. O volume API contém batches e SQLite de monitorização;
`MONITORING_MAX_DB_MB` limita esta última a 16 MB por omissão. O perfil deve estar
em `/app/data/monitoring/reference.json`, associado à versão servida.

Numa migração, parar primeiro os serviços antigos numa janela de manutenção e
arquivar os volumes fora do repositório. Para cada volume, com o serviço parado:

```bash
mkdir -p "$HOME/monitoring-backups"
docker run --rm -v monitoring_prometheus_data:/source:ro \
  -v "$HOME/monitoring-backups:/backup" busybox \
  tar czf "/backup/prometheus-$(date +%Y%m%d%H%M%S).tar.gz" -C /source .
```

Repetir para `monitoring_grafana_data`; preservar também os dados do volume da
API. Remover apenas os containers antigos que colidam com os nomes/portas e
voltar a usar os mesmos volumes externos na nova instalação. Um `down` antigo
pode remover a rede: recriá-la antes do arranque. Não usar `down -v` nem apagar
volumes para atualizar a stack.

Verificar histórico num intervalo anterior à migração e confirmar que os
utilizadores/dashboards Grafana persistiram. A password de um volume Grafana
existente não muda só por definir `GF_SECURITY_ADMIN_PASSWORD` novamente.

## Diagnóstico

- **API/monitor sem escrita:** consultar logs, espaço livre e permissões do
  diretório de métricas para uid/gid 999.
- **Datasource Grafana inexistente:** o provisioning usa UID fixo e remove o
  datasource antigo com o mesmo nome; confirmar os logs de provisioning. Isso
  não apaga as séries do volume Prometheus.
- **Perfil ausente:** seguir a geração/associação em
  [docs/monitoring.md](../docs/monitoring.md). Não copiar um perfil de outro modelo.
- **Sem alertas:** confirmar regras carregadas, `mode=live`, suporte mínimo,
  labels recebidas e tempo `for` da regra. Nem todo o alerta desencadeia CT.
- **Sem acesso remoto:** testar primeiro pela própria VM e confirmar binds,
  portas e rede/VPN, em vez de alterar a stack para contornar um problema local.
