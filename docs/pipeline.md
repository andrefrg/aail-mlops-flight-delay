# Pipeline e operação

Descrição do código integrado em `main` em 11/12/2026 (base `ad7e7ac`).
Os workflows são a referência executável. Este guia descreve o seu funcionamento;
a existência dos ficheiros não comprova o sucesso de uma execução nas VMs.
Consultar Actions, MLflow e `/health` para verificar o estado efetivo.

## Serviços e configuração

| Local | Responsabilidade |
| --- | --- |
| GitHub-hosted runner | Testes de CI, construção/publicação de imagens e verificações de artefactos. |
| Runner `vm01` | Treino com DVC, MLflow e testes temporários da API. |
| Runner `vm03` | Staging, API de produção, monitorização e verificação do CT. |
| Servidor MLflow | Experiências e Registry; URI definida no ambiente/GitHub. |
| Remote DVC | Armazenamento SSH definido em `.dvc/config`. |

Variáveis de repositório: `REGISTRY=ghcr.io`, `MLFLOW_TRACKING_URI`,
`MLFLOW_EXPERIMENT_NAME`, `MLFLOW_MODEL_NAME` e `MONITORING_ENABLED=true`.
Secrets: `MLFLOW_USERNAME`, `MLFLOW_PASSWORD` e `GRAFANA_ADMIN_PASSWORD`.
Os workflows mapeiam os dois primeiros para `MLFLOW_TRACKING_USERNAME` e
`MLFLOW_TRACKING_PASSWORD`. O SSH do runner ao DVC tem de funcionar sem interação.

As VMs precisam de Docker acessível pelo utilizador do runner; `vm01` precisa
também de `python3`/`venv` para o cliente DVC temporário. A stack de monitorização
usa `docker-compose`; as etiquetas dos runners, rede, volumes e portas devem
corresponder aos workflows. Endereços atuais são configuração operacional, não
uma garantia dada por antigos levantamentos de recursos.

## CI -> Delivery -> Staging -> Deployment

| Workflow | Condição e resultado |
| --- | --- |
| `1_continuous_integration.yml` | Push/PR para `main` ou execução manual: instala `uv.lock`, executa os testes indicados e valida Prometheus. Constrói imagens; só publica quando autorizado pelas condições do workflow. |
| `2_continuous_delivery.yml` | Após CI: o job de treino exige CI bem-sucedido de um **push na main**, do próprio repositório, e âmbito completo. Corre em `vm01`. |
| `3_continuous_staging.yml` | Só testa/promove se o delivery tiver concluído o job de promoção para staging. Corre os E2E e a comparação com produção em `vm03`. |
| `4_continuous_deployment.yml` | Só substitui a API se o staging tiver promovido. A atualização da monitorização é um job separado, com condições próprias. |

O CI pode publicar imagens de PRs do mesmo repositório, mas o job atual de treino
do delivery exige `event == push` e `head_branch == main`. Uma PR aprovada nos
testes não significa que houve treino/deployment. Não há entrada manual no
workflow 2; o workflow 1 tem `workflow_dispatch`, mas isso não satisfaz aquele
guard de treino.

No caminho completo:

1. O CI constrói imagens `training` e `serving` no GHCR e publica o SHA em
   `source-commit`, juntamente com `deployment-scope`.
2. O delivery descarrega o código/imagens desse SHA e `dvc pull data/processed`.
   Executa `train.py --config configs/tuned_boosting.json`, regista o vencedor
   e anexa o perfil de referência da monitorização à run MLflow.
3. Testa uma API temporária com o modelo e promove o alias para `staging`.
4. O staging verifica imagem/modelo, corre E2E na porta local 9001 e usa
   `model_promotion/promote_model.py --compare`. A regra atual, incluindo a
   exceção para mudanças de protocolo, está em
   [automatic-model-selection.md](automatic-model-selection.md).
5. Se aprovado, publica a imagem `serving:production`, atribui o alias
   `production` e entrega o SHA e a versão numérica ao deployment.
6. O deployment confirma ambos, instala o perfil, substitui `flight-delay-api`
   na porta 9000 e verifica E2E e a revisão reportada em `/health`.

Os nomes de artefactos e passos de promoção são usados para ligar workflows;
alterá-los pode quebrar a cadeia. A inferência fica fixada por
`MLFLOW_MODEL_VERSION`, não apenas por um alias que possa mudar.

## Âmbito das alterações

`scripts/classify_deployment_scope.sh` classifica pushes como `full` ou
`monitoring-only`. Código/configuração de treino e API, dados DVC, testes gerais
e workflows exigem âmbito completo. Mudanças limitadas a monitorização ou a
ficheiros fora dessa lista, incluindo documentação, podem seguir o caminho
`monitoring-only`. Numa PR o script conserva o âmbito completo.

No caminho `monitoring-only`, a cadeia pode atualizar a stack sem novo treino,
sem promoção e sem substituir a API. Isso não significa ausência de Actions.
Na aplicação, o hash de reutilização lê os bytes dos ficheiros Python: editar
comentários também muda esse contexto. Verificar os jobs efetivamente executados
em vez de inferir o comportamento pelo título de um commit.

## Continuous Training

`5_continuous_training.yml` é um fluxo separado, agendado ao minuto 17 de
cada hora (UTC), com entrada manual. Tem três etapas:

1. Em `vm03`, `check_ct_trigger.py` consulta alertas `firing` do Prometheus e
   exporta voos `live` com labels recebidas da base de batches. Os gatilhos são
   `FlightFeatureDriftHigh`, `FlightGlobalSevereRecallLow`,
   `FlightSubgroupDegraded`, `FlightSubgroupSevereRecallDegraded` e
   `FlightUnseenCategories`. Por omissão exige pelo menos 500 voos em batches
   etiquetados novos ou com rótulos revistos desde o último CT concluído.
   `force_retrain=true` dispensa o alerta e mantém o mínimo.
2. Em `vm01`, recupera `data/processed`, carrega e clona o pipeline apontado
   pelo alias `production`. Usa a amostra histórica anterior a 2023-06-24 e a
   parte de treino dos voos live. A validação usa batches completos dos últimos
   20% dos dias live. Batches que atravessam o corte ficam de fora. Exige dois
   dias de treino e as três classes na validação. O retreinado só é aprovado
   se superar produção na média do macro-F1 por batch.
3. Regista `continuous-training` no MLflow. Se aprovado, avalia também o teste
   histórico, regista uma versão com alias `ct-candidate`, testa uma API
   temporária e atualiza `production` e a API com a versão numérica.
   O MLflow guarda os batches usados em cada treino concluído, incluindo
   candidatos rejeitados. Na primeira execução, são elegíveis todos os batches
   disponíveis que cumpram a separação temporal.

Este fluxo não volta a comparar todos os candidatos nem repete os três folds.
Reutiliza a arquitetura/hiperparâmetros da produção e a imagem de serving
existente. O script ignora modelos cujo transformador é `HistoricalFlightFeatures`.
A separação live não aplica o mesmo gap de sete dias dos folds; para modelos com
validação interna, faz reservas adicionais antes do fit. Consultar
`scripts/continuous_train.py` antes de o aplicar a uma nova família de modelos.

A implementação CT não gera nem reinstala um perfil de referência novo no seu
passo de deploy, ao contrário do workflow 4. A correspondência entre perfil e
modelo após CT requer verificação operacional. O export e a divisão live usam
o conjunto etiquetado disponível, sem uma janela temporal de retenção definida
nesse script. O histórico de dados live não é versionado no DVC por este fluxo.
Estas diferenças devem ser consideradas ao interpretar as métricas.

## Verificação e diagnóstico

- **Actions:** confirmar os cinco workflows, jobs saltados, artefactos e logs.
- **MLflow:** verificar `selected_variant`, `execution_type`, métricas, alias e
  versão numérica; uma run de reutilização não prova retreino.
- **API:** `/health` deve reportar `status=ok` e a revisão esperada; o deploy CT
  usa a identificação `ct-v<versão>`.
- **DVC:** `dvc status` verifica workspace/cache; `dvc status -c` compara com o remote.
- **Monitorização:** seguir [o runbook](../monitoring/README.md).

A reutilização implementada em `model_promotion/reuse_pr_model.py` tem testes,
mas não é chamada pelos workflows atuais. A presença desse helper não evita o
retreino no caminho completo descrito acima.

## Pontos de entrada para manutenção

| Área | Código principal |
| --- | --- |
| Preparação e elegibilidade | `data/audit.py`, `data/prepare.py`, `data/prepare_extended_raw.py` |
| Features e disponibilidade | `features/build.py`, `features/history.py`, `features/recent.py` |
| Treino e configuração | `train.py`, `models/training.py`, `models/pipeline.py` |
| Métricas e publicação | `models/evaluation.py`, `models/tracking.py` |
| API e feedback | `scripts/app.py`, `leaderboard.py`, `models/inference.py` |
| Monitorização | `scripts/monitor.py`, `monitoring/store.py`, `monitoring/quality.py`, `monitoring/exporter.py` |
| Promoção e CT | `model_promotion/promote_model.py`, `scripts/check_ct_trigger.py`, `scripts/continuous_train.py` |

Os caminhos `data/`, `features/`, `models/`, `monitoring/` e `leaderboard.py`
da tabela são relativos a `src/flight_delay/`; os restantes partem da raiz.
Ao mudar uma configuração, verificar dados necessários, caminho de outputs e
hipóteses de inferência. Preservar os contratos HTTP, as referências das classes
serializadas, os metadados DVC e as ligações entre artefactos dos workflows.
