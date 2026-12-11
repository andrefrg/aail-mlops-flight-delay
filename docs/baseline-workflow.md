# Dados e treino

## Dados e preparação

A preparação em `src/flight_delay/data/prepare.py` lê os CSV originais de
`dataset/` em blocos e escreve `data/processed/`. Os dados originais não são
modificados. O filtro mantém `Cancelled == 0`, `Diverted == 0` e `ArrDelay`
numérico finito. Datas inválidas são colocadas em quarentena; duração/distância
não positivas passam a ausência, com imputação aprendida no treino.

O alvo segue o enunciado: `on_time` (<15), `moderate_delay` ([15,60)) e
`severe_delay` (>=60). `ArrDelay` e flags de cancelamento/desvio servem para
construção do alvo e elegibilidade, não como entradas dos modelos.

```text
dataset/flights_2022.csv e flights_2023.csv    fontes, seguidas por DVC
data/processed/monthly/month=YYYY-MM/*.parquet voos elegíveis por mês
data/processed/monthly_sample.parquet         amostra determinística
data/processed/manifest.json                  fontes, regras, contagens e hashes
```

O treino usa até 30 000 voos por mês, selecionados por prioridade determinística
independente do alvo. Validação e teste usam os voos preparados completos dos
seus períodos. Os oito inputs base e as extensões estão em
[feature-engineering.md](feature-engineering.md).

## Configurações

| Ficheiro em `configs/` | Utilização |
| --- | --- |
| `tuned_boosting.json` | Workflow 2: quatro candidatos CatBoost/LightGBM, early stopping e ajuste de decisões para macro-F1; features base ou `schedule_enriched`. |
| `short.json` | Omissão do CLI: 18 candidatos, incluindo as experiências DNN; fornece os parâmetros de preparação ao DVC. |
| `compact_baseline.json` | Experiência isolada com a DNN compacta `sqrt_balanced`. |
| `historical_context.json` | Comparação com risco do dia anterior; outputs separados em `models/historical_context` e `reports/generated/historical_context`. |
| `shortv2.json` | Experiência `extended_raw`, com esquema de campos adicionais e Parquet próprios. |
| `baseline.json` | Conjunto de comparação anterior, ainda usado pelo script de experiências e testes. |
| `tuning.json` | Grelha de experiências anterior. |

Os nomes históricos foram mantidos por compatibilidade. Consultar o JSON da
execução para os parâmetros completos. O CLI aceita `--config`; não assume a
configuração do workflow. As opções de candidatos não alteram a assinatura dos
Parquet base, mas alteram o contexto usado para reutilizar modelos.

## Validação temporal

Três folds expansivos, com início do treino em 2022-01-01 e sete dias de intervalo:

| Fold | Fim do treino, exclusivo | Validação, fim exclusivo |
| --- | --- | --- |
| 2022_Q4 | 2022-09-24 | 2022-10-01 a 2023-01-01 |
| 2023_Q1 | 2022-12-25 | 2023-01-01 a 2023-04-01 |
| 2023_Q2 | 2023-03-25 | 2023-04-01 a 2023-07-01 |

O vencedor é escolhido pela média aritmética do macro-F1 nos folds. Ajusta-se
novamente antes de 2023-06-24 e avalia-se entre 2023-07-01 e 2024-01-01.
A preparação é ajustada apenas no treino; candidatos com early stopping reservam
uma validação interna dentro desse treino. Seleção, promoção e teste são etapas
separadas: [automatic-model-selection.md](automatic-model-selection.md).

As pastas mensais são unidades de armazenamento, não folds físicos. O leitor
aceita o layout antigo por split, mas recusa misturá-lo com o mensal.
`scripts/migrate_prepared_layout.py --dry-run` inspeciona uma migração sem
recalcular Parquet. As contagens em `reports/tables/temporal_splits.csv` são
evidência da execução histórica que as gerou.

O teste histórico já foi observado durante o desenvolvimento. Os BTS não trazem
timestamps de publicação das labels; extensões com outcomes históricos dependem
das hipóteses de disponibilidade documentadas no guia de features.

## Recuperar ou publicar dados com DVC

Para treinar com a versão preparada publicada:

```bash
dvc pull data/processed
```

Para preparar a partir dos CSV e publicar derivados, numa máquina com acesso ao remote:

```bash
dvc pull dataset/flights_2022.csv.dvc dataset/flights_2023.csv.dvc
dvc repro prepare
dvc push data/processed
```

Incluir o `dvc.lock` atualizado no commit quando mudar a versão preparada.
`git push` envia código/metadados; `dvc push` envia conteúdo ao remote configurado
em `.dvc/config`. Credenciais locais pertencem a `.dvc/config.local` ou ao SSH,
nunca ao Git. O workflow 2 recupera `data/processed`.

Para a experiência de campos adicionais, declarar `feature_schema` em
`configs/shortv2.json`, depois:

```bash
dvc pull data/processed dataset/flights_2022.csv.dvc dataset/flights_2023.csv.dvc
dvc repro --single-item prepare_extended_raw
dvc push data/processed_extended_raw
```

O manifesto estendido acompanha o modelo. Esta etapa não muda a configuração
ativa do delivery. Mais detalhes em [feature-engineering.md](feature-engineering.md).

## Comandos de treino

Na raiz, com o ambiente instalado e dados recuperados:

```bash
# Fluxo completo local, com a configuração usada pelo delivery.
uv run --frozen python train.py --config configs/tuned_boosting.json --no-tracking

# Só comparação e ajuste, sem teste final nem MLflow.
uv run --frozen python train.py --phase train --config configs/tuned_boosting.json --no-tracking
```

Sem `--no-tracking`, o CLI publica no MLflow. `--phase prepare` prepara sem
contactar o servidor; `--phase evaluate` avalia um modelo existente;
`--phase register` verifica e publica modelo/avaliação guardados, sem os recalcular.
`--data-dir` muda a pasta dos CSV e `--prepared-dir` a dos derivados.

Um modelo só é reutilizado se coincidirem código, configuração, manifesto e
hash do artefacto. `--retrain` repete os ajustes e substitui resultados locais;
`--force-prepare` reconstrói derivados. Rever o contexto antes de usar essas opções.
O fluxo CT tem outro protocolo, descrito em [pipeline.md](pipeline.md).

O treino local de configurações base também atualiza `docs/baseline-results.md`
e tabelas versionadas. Rever o diff antes de fazer commit para não substituir
resultados históricos inadvertidamente. Os artefactos principais estão em
[model-handoff.md](model-handoff.md).
