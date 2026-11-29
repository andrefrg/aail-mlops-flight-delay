# Monitorização básica da API

Esta fase acompanha apenas disponibilidade, número de pedidos, códigos HTTP e
latência. Não inclui deteção de drift, qualidade das previsões, referências de
treino, alertas automáticos ou novos registos dos dados dos voos.

## Funcionamento

Com `MONITORING_ENABLED=true`, a API acumula contadores e um histograma de
latência em SQLite (`MONITORING_DB_PATH`). Os workers Gunicorn partilham este
ficheiro através de transações SQLite WAL. Guardam-se apenas rota, estado HTTP,
contagem e duração; rotas desconhecidas são agrupadas em `other`.

O serviço `monitor` lê esses agregados e verifica `/health` da API a cada 30
segundos. Expõe `/metrics`, recolhido pelo Prometheus. O Grafana apresenta sete
painéis: disponibilidade, gravação das métricas, pedidos, erros, latência p95,
totais e tempo desde a última verificação. A latência mede o processamento na
API antes da gravação das métricas; não mede a viagem pela rede.

A monitorização vem desligada por defeito. Uma falha ao gravar métricas é
registada nos logs e não bloqueia as previsões. A indicação de gravação em
`/health` reflete o estado anterior ao pedido atual e é local a cada worker;
não constitui uma verificação global de todos os workers. Se a API estiver em
baixo, `flight_api_up` passa a zero na próxima verificação. Se o monitor não
conseguir ler a base de dados, `/metrics` devolve 503 e o Prometheus deteta a
falha através da sua métrica `up`.

O `/labels` e o armazenamento do leaderboard que já existiam são preservados.
O código de treino, as features e os modelos não são alterados.

## Máquinas e capacidade

| IP | Evidência disponível | Estado |
| --- | --- | --- |
| 10.17.0.234 | MLflow na porta 8080 e remote SSH DVC; 4 CPU, 6 GiB RAM, 100 GiB atribuídos | Confirmar espaço e memória disponíveis antes da instalação |
| 10.17.0.160 | 2 CPU; 3,4 GiB RAM disponíveis; 6,2 GiB livres em `/`; Docker ausente | Não instalar para esta fase |
| 10.17.0.169 | 4 CPU; 5,2 GiB RAM disponíveis; `/` cheio; nenhum contentor ativo no levantamento | Resolver capacidade antes de qualquer instalação |

O runner de produção usa a etiqueta `vm03`; o IP atual da API precisa de ser
confirmado com o colega responsável. Os screenshots, por si só, não confirmam
qual das máquinas serve a API. Não foi feita instalação remota.

A stack deve correr junto da API e partilhar o seu volume. Não é necessária uma
terceira VM se a máquina da API tiver recursos disponíveis. Os limites de memória
somam 1280 MiB. O Prometheus retém até sete dias, com limite de 1 GB para os
blocos; há espaço adicional para WAL, imagens e logs. O SQLite limita as páginas
da base a 16 MiB, além dos ficheiros WAL/SHM.

## Instalação na máquina da API

Primeiro, confirmar o IP, Docker, o volume usado pela API e espaço disponível:

```bash
bash scripts/check_monitoring_host.sh
```

Este comando consulta recursos; não apaga nem redimensiona nada. Exige pelo
menos 5 GiB livres no filesystem do Docker e 1,5 GiB de memória disponível.

Copiar a configuração e editar a password e os endereços locais:

```bash
cp monitoring/environment.example .env.monitoring
```

`.env.monitoring` está ignorado pelo Git. O volume indicado em
`MONITOR_API_VOLUME` tem de ser o mesmo volume montado em `/app/data` pela API.
A API precisa destas variáveis e do volume partilhado:

```text
MONITORING_ENABLED=true
MONITORING_DB_PATH=/app/data/monitoring/metrics.sqlite3
```

A pasta da base de dados deve permitir escrita pelo utilizador dos contentores.
Depois de preparar a API:

```bash
docker compose --env-file .env.monitoring -f compose.monitoring.yml config --quiet
docker compose --env-file .env.monitoring -f compose.monitoring.yml up -d --build
docker compose --env-file .env.monitoring -f compose.monitoring.yml ps
curl -f http://127.0.0.1:9101/health
curl -f http://127.0.0.1:9101/metrics
```

A configuração de deployment existente só ativa esta stack com a variável de
repositório `MONITORING_ENABLED=true` e o secret `GRAFANA_ADMIN_PASSWORD`.
Manter desativada até resolver as condições da VM e confirmar a API.

As portas ficam ligadas apenas a localhost. No computador pessoal, usar túnel
SSH para a máquina da API:

```bash
ssh -L 3000:127.0.0.1:3000 -L 9090:127.0.0.1:9090 admin@IP_DA_API
```

Abrir `http://localhost:3000`, entrar com as credenciais configuradas e escolher
o dashboard **Flight delay — monitorização básica da API**. Em
`http://localhost:9090/targets`, confirmar o target `monitor` como UP. Fazer
pedidos à API e verificar o crescimento de `flight_http_requests_total`.
As taxas e o p95 precisam de várias recolhas para aparecerem; uma API sem
pedidos pode apresentar painéis de latência sem dados.

## Testes locais

```bash
PYTHONPATH=src:. python -m pytest tests/test_monitoring.py tests/test_api.py -q
```

Cobrem agregados persistentes, concorrência, histograma, rotas desconhecidas,
monitorização desligada, respostas da API, falha de escrita, indisponibilidade
da API e falha de leitura do monitor. A CI valida também a configuração do
Prometheus. Estes testes não substituem a validação da instalação na VM.
