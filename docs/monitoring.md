# Monitorização

A stack acompanha disponibilidade da API, escrita SQLite, pedidos HTTP e
latência. A configuração executável, as regras de alerta, a migração de volumes
e os comandos de deploy estão em [monitoring/README.md](../monitoring/README.md).

Com `MONITORING_ENABLED=true`, os workers Gunicorn escrevem contadores e um
histograma em SQLite WAL. O monitor lê os agregados, verifica `/health` da API
e expõe `/metrics` ao Prometheus. Os dados operacionais guardam rota, status,
contagem e duração; não guardam o corpo dos pedidos. A latência medida é a do
processamento na API, não a viagem pela rede.

O dashboard apresenta disponibilidade, escrita das métricas, pedidos por status,
respostas 5xx, latência p95 e atualidade da recolha. O Prometheus também avalia
regras para API indisponível, falha de escrita, monitor indisponível ou
desatualizado, excesso de 5xx e p95 elevado. Sem Alertmanager, os estados ficam
visíveis no Prometheus, sem notificações externas.

No deploy de produção, o workflow configura Grafana e Prometheus para escutar
em todas as interfaces da VM (`0.0.0.0`), sem exigir variáveis de bind no
GitHub nem versionar o IP. Acede pelo IP da VM nas portas 3000 e 9090. O
arranque manual mantém `127.0.0.1` por defeito. O Prometheus não tem
autenticação, por isso protege o acesso exposto com firewall/regras de rede. O
acesso por túnel SSH continua a funcionar:

Para este teste, o fluxo completo de treino e staging corre quando o push altera
configuração de treino (`configs/*.json` ou `configs/feature_policy.csv`), dados
DVC, código fora de `src/flight_delay/monitoring/`, componentes de treino/API,
testes não relacionados com monitoring ou workflows. Os restantes pushes saltam
a construção/publicação das imagens de treino/API, o treino, a promoção e os
testes de staging; o workflow de deployment continua a atualizar a stack de
monitoring.

```bash
ssh -L 3000:localhost:3000 -L 9090:localhost:9090 user@vm03-deploy
```

Com qualidade ativada, a API agrega contagens de previsões e bins de drift na
SQLite partilhada sem ler o leaderboard histórico completo. A chegada posterior
de `/labels` procura apenas a linha `(mode, request_id)`, junta labels às
previsões guardadas e acumula uma matriz de confusão. O mesmo lote é contado uma
vez; pedidos repetidos são marcados como `duplicate`.

O perfil de referência é gerado a partir da mesma amostra preparada usada pelo
treino. Contém quantis para features numéricas, categorias conhecidas/top e
categorias top de companhia e origem. É guardado como artefacto MLflow da run
do modelo e instalado no volume partilhado pelo workflow de produção. Se estiver
ausente ou inválido, o serviço continua a responder normalmente e dispara
`FlightReferenceProfileMissing`.
Se o artefacto não existir durante o deploy, o downloader limpa um perfil antigo
e o deploy continua; se não conseguir limpar esse perfil antigo, falha para
evitar drift contra a versão errada.
Para anexar um perfil ao modelo já promovido sem retreino, configura
`MLFLOW_TRACKING_URI` e `MLFLOW_MODEL_NAME`, depois executa
`uv run --frozen python scripts/build_reference_profile.py --sample data/processed/monthly_sample.parquet --config configs/baseline.json --output data/monitoring/reference.json --model-alias production`.
O builder filtra a amostra pelo cutoff final do treino (`holdout_start - gap_days`)
e regista `selection/reference.json` no run apontado pelo alias.

As regras gravadas em Prometheus calculam macro-F1 e recall da classe grave em
janelas móveis de 6 horas. Os gaps comparam companhia ou origem com o global.
Os limiares 0.10/0.15 são avisos iniciais; o limiar global de recall tem
`CALIBRATE` no ficheiro de regras. PSI usa 0.10 como aviso e 0.25 como crítico.
Os alertas `FlightFeatureDriftHigh` e `FlightFeatureDriftModerate` excluem
`Month` e `DayOfWeek`: as rondas de avaliação podem incluir meses futuros e
provocar PSI sazonal elevado por desenho. As métricas e os painéis continuam a
mostrar estas features; só ficam fora dos dois alertas de PSI.

## Máquinas

| Máquina | Evidência disponível | Estado |
| --- | --- | --- |
| VM1 (`<IP_PRIVADO_1>`) | MLflow e remote SSH DVC; 4 CPU, 6 GiB RAM | Confirmar recursos antes de instalar serviços |
| VM2 (`<IP_PRIVADO_2>`) | 2 CPU; Docker ausente no levantamento | Não usar para a stack de deploy |
| VM3 (`<IP_PRIVADO_3>`) | 4 CPU; filesystem cheio no levantamento | Resolver capacidade antes de instalar |

O runner de produção usa a etiqueta `vm03`. A stack deve correr junto da API na
VM de deploy e partilhar o volume `flight-delay-leaderboard`. Os endereços acima
são marcadores: confirma os endereços atuais fora do repositório, se forem
necessários para a operação.

## Testes locais

```bash
PYTHONPATH=src:. python -m pytest tests/test_monitoring.py tests/test_api.py -q
```

Os testes cobrem agregados persistentes, concorrência, histograma, rotas
desconhecidas, monitorização desligada, falha de escrita e indisponibilidade da
API/monitor. A validação de infraestrutura na VM está descrita no README da
stack.
