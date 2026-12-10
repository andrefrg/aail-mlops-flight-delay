# Dados e baseline — apenas parte 1

## Entradas e preparação

Os CSV originais são ./dataset/flights_2022.csv e flights_2023.csv.
Os dados derivados ficam em data/processed/monthly/month=YYYY-MM/.
Os três folds expansivos e o teste final são definidos por datas em
configs/baseline.json; os nomes das pastas não determinam os splits.
A amostra mensal fica em data/processed/monthly_sample.parquet.

### Versionar o dataset de treino

Os dois CSV de origem já estão no DVC. A etapa `prepare` em `dvc.yaml`
versiona também o dataset preparado, com as oito features originais, o alvo
e os metadados necessários ao treino e à avaliação.

Para publicar a primeira versão a partir de uma máquina com acesso ao remote DVC:

```bash
dvc pull dataset/flights_2022.csv.dvc dataset/flights_2023.csv.dvc
dvc repro prepare
dvc push data/processed
```

Incluir `dvc.yaml` e o `dvc.lock` gerado no commit. Quando a preparação
passar a gravar uma nova feature nos Parquet, repetir `dvc repro prepare` e
`dvc push data/processed` e incluir o novo `dvc.lock` no commit da feature.
O DVC identifica cada versão pelo hash do conteúdo.

Para acrescentar um campo dos CSV ao treino atual, declara o nome, o tipo
(`categorical` ou `numeric`) e o campo correspondente no pedido do professor
em `configs/shortv2.json`, na lista `feature_schema`. A preparação escreve essa
lista no `manifest.json`. O treino usa o manifesto da versão descarregada e
guarda o esquema no modelo que a API carrega.

```bash
dvc pull data/processed dataset/flights_2022.csv.dvc dataset/flights_2023.csv.dvc
dvc repro --single-item prepare_extended_raw
dvc push data/processed_extended_raw
```

Inclui o `dvc.lock` atualizado no mesmo PR. Features calculadas a partir de
campos já presentes podem ficar na transformação partilhada pelo treino e
pela API e são versionadas no código do modelo.

O Continuous Delivery descarrega `data/processed_extended_raw` na versão
indicada pelo `dvc.lock` do commit.

Para reorganizar dados preparados antigos, sem recalcular ou alterar os ficheiros:

```bash
python scripts/migrate_prepared_layout.py --dry-run
python scripts/migrate_prepared_layout.py
```

O leitor também aceita as pastas antigas, mas recusa misturar os dois formatos.
A migração preserva os Parquet, a amostra e o manifesto original. Metadados split
em ficheiros antigos são históricos e não definem os folds. Novas preparações
usam schema_version=2 e não gravam split. Alterar o código invalida a reutilização
automática de modelos antigos; um novo treino local pode exigir --retrain.

Mantêm-se apenas Cancelled == 0, Diverted == 0 e ArrDelay numérico finito.
As classes são on_time (<15), moderate_delay ([15,60)) e severe_delay (>=60).
ArrDelay não entra nas features. Flags de cancelamento/desvio servem apenas
para filtrar a população. Datas inválidas são colocadas em quarentena.
Duração prevista/distância não positivas passam a ausência; a mediana é ajustada
só no treino do pipeline. As fontes originais não são modificadas.

A lista permitida tem FlightDate, Reporting_Airline, Origin, Dest, CRSDepTime,
CRSArrTime, CRSElapsedTime e Distance. Derivam-se calendário e horas previstas;
usa-se one-hot tolerante a categorias novas e escala numérica. Nenhuma coluna
de resultado entra automaticamente por estar presente na tabela.
A política documental dos restantes campos não demonstra inutilidade preditiva.

## Folds a testar

Três folds expansivos, com sete dias de intervalo antes da validação:

| Fold | Treino até, exclusivo | Validação |
| --- | --- | --- |
| 2022_Q4 | 2022-09-24 | 2022-10-01 até 2023-01-01, exclusivo |
| 2023_Q1 | 2022-12-25 | 2023-01-01 até 2023-04-01, exclusivo |
| 2023_Q2 | 2023-03-25 | 2023-04-01 até 2023-07-01, exclusivo |

O treino começa em 2022-01-01. No modelo final usa-se treino anterior a
2023-06-24 e teste entre 2023-07-01 e 2024-01-01, exclusivo.
Os folds são cortes por data, não divisão aleatória de linhas.
O CSV reports/tables/temporal_splits.csv inclui as contagens efetivas.
São decisões implementadas nesta proposta; os comandos e protocolo de integração
continuam a precisar de acordo do grupo.

## Candidatos e seleção automática

O baseline da aula mantém-se como referência: LogisticRegression(max_iter=200,
C=C), com C em [0.1, 1.0, 10.0]. A configuração inclui também regressão com
class_weight=balanced, duas configurações de RandomForestClassifier,
ExtraTreesClassifier, LinearSVC, CatBoost, LightGBM, HistGradientBoosting e
uma MLP em PyTorch. São 12 candidatos, além da referência maioritária.
Todos usam a preparação das oito features originais. As florestas têm limites
de tamanho e n_jobs=2.

Todos recebem os mesmos inputs e exemplos de treino em cada fold. A escolha usa
mean_validation_macro_f1, a média aritmética entre os três períodos. Empates
seguem a ordem dos candidatos na configuração; a referência maioritária não
participa na seleção. A opção histórica mean_validation_accuracy continua
suportada. Não se consulta o teste final para decidir o vencedor.

O vencedor é ajustado antes do teste, guardado como pipeline completo e registado
no MLflow. Este mecanismo escolhe entre os candidatos da execução, não entre
modelos históricos avaliados com dados ou protocolos diferentes. Detalhes em
automatic-model-selection.md.

O treino usa até 30 000 voos por mês, amostrados por prioridade determinística
independente do alvo. Validação e teste usam todos os voos preparados dos seus
períodos. Não se treinou em todos os 13 milhões de registos. Não há timestamps
históricos de publicação das labels BTS, pelo que esta avaliação é retrospetiva.
O período de teste já foi observado em experiências anteriores; não é um teste
novo nunca inspecionado.

## Comandos propostos

Num ambiente com as bibliotecas do projeto, a partir da raiz:

```bash
python train.py
python scripts/predict.py --input examples/classify_request.json
python -m unittest discover -s tests -v
```

--data-dir permite outra pasta de dados. --phase prepare, --phase train e
--phase evaluate permitem executar etapas separadas. --force-prepare reconstrói
os derivados. --retrain repete o treino e substitui os artefactos e resultados
locais; não cria backups. O registo MLflow está ativo por omissão; --no-tracking
desativa o registo. Sem --retrain reutiliza-se o
modelo existente quando coincide com o contexto registado.

O pipeline completo é models/model.joblib. O teste é feito nesse mesmo modelo;
não há reajuste posterior usando o teste. A parte 1 entrega também schema,
parâmetros e métricas locais. O colega 2 trata do ambiente e tracking, o 3 dos
workflows e o 4 do carregamento/validação HTTP, Docker e deployment.
