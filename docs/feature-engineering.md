# Features e disponibilidade temporal

## Entradas e transformações base

Os oito inputs são `FlightDate`, `Reporting_Airline`, `Origin`, `Dest`,
`CRSDepTime`, `CRSArrTime`, `CRSElapsedTime` e `Distance`. `FlightFeatures`
normaliza os campos e extrai mês, dia da semana, dia do mês e horas previstas.
A lista permitida é explícita; outcomes como `ArrDelay` não entram por estarem
presentes no DataFrame. Imputação, encoders e escala são ajustados só no treino.

Os aliases BTS e o contrato HTTP estão em [model-handoff.md](model-handoff.md).
A política documental dos 109 campos está em `configs/feature_policy.csv`;
admissibilidade temporal não equivale a importância preditiva demonstrada.

`schedule_enriched`, usado por três candidatos de `configs/tuned_boosting.json`,
acrescenta minutos previstos de partida/chegada e `Distance / CRSElapsedTime`.
São derivações dos mesmos oito inputs; não exigem outcomes nem um feed externo.
O transformador é `ScheduleFlightFeatures` e acompanha o modelo exportado.

## Campos adicionais dos CSV (`extended_raw`)

`configs/shortv2.json` declara campos, tipos e nomes no pedido em `feature_schema`.
`prepare_extended_raw.py` acrescenta-os aos Parquet base usando `row_id`, que
identifica ano e posição no CSV. O manifesto estendido guarda o esquema;
treino e inferência usam esse mesmo esquema. O DVC versiona os derivados em
`data/processed_extended_raw`. Esta experiência não é o input do workflow 2 atual.
Comandos de preparação: [baseline-workflow.md](baseline-workflow.md).

## Contexto histórico

`configs/historical_context.json` compara modelos base e modelos com risco do
dia anterior. Mantém os oito campos do pedido; o contexto é calculado a partir
de outcomes já conhecidos. Os resultados/modelos têm diretórios próprios.

```bash
uv run --frozen python train.py --phase train \
  --config configs/historical_context.json --no-tracking
```

- Calcula taxas de atraso moderado/grave por companhia, rota direcional, origem,
  destino e combinação companhia/rota, suavizadas com médias de referência.
- Usa a data de serviço imediatamente anterior. Sem histórico desse dia, as
  taxas ficam em falta e a contagem fica a zero, preservando o voo.
- A avaliação offline lê os Parquet completos dia a dia e **assume** que os
  outcomes do dia anterior estavam disponíveis. Os BTS não fornecem timestamps
  de publicação para comprovar essa hipótese.
- Na API, `/labels` associa outcomes ao lote `(mode, request_id)`. Um pedido
  identificado só usa informação do mesmo modo recebida antes da previsão.
  Sem histórico disponível, mantém o fallback de valores ausentes.

`features/history.py` contém também o contexto mensal (`HistoricalFlightFeatures`)
e pressão de horários. Não confundir esses modos com as médias de 30/60 minutos
abaixo; a configuração do candidato determina qual transformador é usado.
A separação e fallback são testados em `tests/test_historical_context.py`.

## Médias recentes de partidas: experiência sem integração ativa

`features/recent.py` calcula por aeroporto médias de `DepDelay`, fração de
atrasos >=15 minutos, contagens e cobertura em janelas de 30/60 minutos.
O módulo só é usado pelos seus testes, não pelos candidatos/configurações ativos
nem por `/classify`. Requer uma fonte de eventos operacionais, ausente dos
pedidos BTS. Não se pode reconstruir disponibilidade em tempo real assumindo
que o CSV final já estava disponível no instante da previsão.

```python
from flight_delay.features.recent import recent_departure_features

features = recent_departure_features(
    events,   # flight_id, Origin, departed_at, available_at, DepDelay
    queries,  # flight_id, Origin, prediction_at
    coverage_start="2023-01-01T00:00:00Z",
    observed_through="2023-01-03T00:00:00Z",
)
```

Regras do módulo:

- Janela `[T-window, T)`, mesmo aeroporto, `available_at <= T`; exclui o próprio voo.
- Timestamps com fuso/offset explícito, comparados em UTC. Datas/HHMM locais,
  mudanças de dia e fusos precisam de resolução antes de construir eventos.
- A média preserva atrasos negativos e ignora valores não finitos; contagens
  de eventos e atrasos válidos são distintas.
- Sem eventos numa janela coberta: médias/frações em falta e contagens zero.
  Fora da cobertura do snapshot: contagens em falta. Histórico parcial fica
  assinalado, mesmo quando existem estatísticas de eventos conhecidos.
- A cobertura é uma declaração da fonte para os aeroportos consultados, não
  uma inferência a partir da primeira/última partida.
- Duplicados exatos são removidos; eventos diferentes do mesmo voo são rejeitados.
  Um outcome final disponível antes da própria partida também é rejeitado.
- Queries do mesmo batch não se tornam eventos umas das outras.

Uma integração futura exige replay/feed com disponibilidade verificável e a
mesma política no treino e no serviço. Testes do módulo e das features base:
`tests/test_feature_engineering.py`. A CI usa uma lista explícita de testes;
consultar o workflow 1 para o subconjunto executado automaticamente.
