# Features adicionais e disponibilidade na previsão

## Features usadas no treino

Os candidatos usam oito campos disponíveis antes da partida: FlightDate,
Reporting_Airline, Origin, Dest, CRSDepTime, CRSArrTime, CRSElapsedTime e Distance.
O transformador FlightFeatures extrai mês, dia da semana e dia do mês da data,
converte os horários em horas inteiras e normaliza os campos do voo. Os
encoders e a imputação aplicáveis são ajustados nas linhas de treino de cada fold.

O código mantém a leitura de modelos históricos treinados com as 18 colunas
adicionais. Os novos candidatos usam a preparação original. Os mesmos CSV
versionados no DVC e os Parquet preparados continuam a servir para o treino.

## Médias recentes: módulo experimental separado

features/recent.py implementa recent_departure_features para janelas de 30 e 60
minutos por aeroporto. Produz média de DepDelay, fração de atrasos >=15 minutos,
contagem de atrasos válidos, contagem de eventos e indicador de cobertura por janela.
O módulo não faz parte dos candidatos configurados, da preparação dos CSV nem
do /classify atual.

O enunciado especifica atributos brutos disponíveis antes da partida e labels
disponibilizadas após cada ronda. Não fornece um feed de partidas recentes nem
timestamps de publicação de DepDelay. Calcular médias com os resultados completos
dos CSV e assumir disponibilidade imediata não reproduz esse contrato. O módulo
não inventa timestamps de disponibilidade nem um atraso de publicação fixo.

Para o integrar seria necessário acordar o instante da previsão, ter uma fonte
operacional ou um replay com disponibilidade comprovada, definir a atualização
do histórico e repetir a avaliação com a mesma política do serviço.

Interface do módulo:

```python
from flight_delay.features.recent import recent_departure_features

# events: flight_id, Origin, departed_at, available_at, DepDelay
# queries: flight_id, Origin, prediction_at
features = recent_departure_features(
    events,
    queries,
    coverage_start="2023-01-01T00:00:00Z",
    observed_through="2023-01-03T00:00:00Z",
)
```

flight_id deve identificar o mesmo voo de forma global e consistente nas duas
tabelas. A data/hora da previsão é fornecida pelo chamador, não assumida como a
hora real de partida. Todos os timestamps têm de incluir fuso/offset explícito;
as comparações são feitas em UTC. Não se pode passar FlightDate+HHMM sem resolver
datas reais, meia-noite e fusos horários.

### Regras e casos limite

- Janela [T-window, T): inclui o início e exclui eventos no instante T.
- Só entram eventos do mesmo aeroporto com available_at <= T.
- O próprio flight_id é sempre excluído, mesmo que tenha partido antecipadamente.
- Mantêm-se os atrasos negativos (partidas antecipadas); a fração atrasada usa >=15.
- Sem eventos, média/fração em falta e contagens zero, se o snapshot cobre T.
- Se há eventos com atrasos inválidos, event_count e valid_count distinguem-nos;
  valores não finitos não entram na média.
- Sem cobertura temporal para T, contagens em falta, nunca um falso zero de tráfego.
- Com início de histórico parcial, covered=0; as estatísticas dos eventos conhecidos
  podem existir, mas não são apresentadas como uma janela completa.
- coverage_start e observed_through são declarações explícitas da fonte sobre
  completude; não são inferidas da primeira/última partida. Uma fonte pode estar
  atualizada sem ter recebido qualquer partida nesse intervalo. A declaração
  de cobertura deve abranger todos os aeroportos consultados; um feed parcial
  por aeroporto não pode ser apresentado como um snapshot global completo.
- Duplicados exatos são removidos. Eventos diferentes com o mesmo flight_id são
  rejeitados; revisões exigem resolução de versões upstream antes de usar o módulo.
- Eventos finais de partida com available_at anterior à partida são rejeitados.
- Queries não dependem de outras queries do mesmo batch. Nenhum pedido de
  previsão é convertido implicitamente em evento observado.

Nos folds, uma extensão operacional teria de consultar apenas eventos disponíveis
para cada previsão. Só poderia usar eventos anteriores da validação se o cenário
simulasse previsões contínuas com atualização desse feed, sem refit do modelo.
Um snapshot de outcomes futuros não pode ser usado para inventar essa atualização.

## Testes

```bash
python -m pytest tests/test_feature_engineering.py tests/test_model_experiments.py -v
```

Os testes cobrem valores ausentes, aeroportos desconhecidos, independência do
batch e serialização skops de modelos com as features originais. Também verificam
as transformações de rotina necessárias aos modelos históricos. O módulo recente tem
casos de eventos futuros/recebidos tarde, exclusão do próprio voo, limites de janela,
histórico vazio/parcial/desatualizado, offsets, duplicados e atrasos inválidos.
O workflow de CI inclui estes testes; não foram alterados os jobs de deployment.

Referências:
- https://scikit-learn.org/stable/common_pitfalls.html
- Enunciado mlops_project_flight.v1.1.pdf, secções 2 e 3.
