# MLflow: cliente e servidor

O MLflow guarda parâmetros, métricas e artefactos das experiências e versões do
modelo. A seleção de candidatos pertence ao treino; staging/deployment pertencem
aos workflows. Consulta de resultados: [automatic-model-selection.md](automatic-model-selection.md).

## Cliente de treino e inferência

| Variável | Omissão no treino / finalidade |
| --- | --- |
| `MLFLOW_TRACKING_URI` | `http://10.17.0.234:8080`; substituir pelo endereço em utilização. |
| `MLFLOW_EXPERIMENT_NAME` | `voos-classification`. |
| `MLFLOW_MODEL_NAME` | `voos-model`. |
| `MLFLOW_TRACKING_USERNAME` / `MLFLOW_TRACKING_PASSWORD` | Credenciais da conta do servidor. |

`train.py` lê o `.env` da raiz, com prioridade para variáveis já presentes no
ambiente. Docker exige passagem explícita de variáveis/env-file. O Registry usa
o servidor de tracking, salvo configuração explícita de outro Registry.

Para uso local, criar `.env` com os nomes acima e valores da instalação, sem o
versionar. Também se podem definir no shell:

```bash
export MLFLOW_TRACKING_URI='http://10.17.0.234:8080'
export MLFLOW_EXPERIMENT_NAME='voos-classification'
export MLFLOW_MODEL_NAME='voos-model'
read -r -p 'MLflow user: ' MLFLOW_TRACKING_USERNAME
read -r -s -p 'MLflow password: ' MLFLOW_TRACKING_PASSWORD
export MLFLOW_TRACKING_USERNAME MLFLOW_TRACKING_PASSWORD
```

O exemplo de leitura é para Bash. No PowerShell, atribuir valores a
`$env:MLFLOW_TRACKING_USERNAME` e `$env:MLFLOW_TRACKING_PASSWORD`.
No GitHub, os secrets chamam-se `MLFLOW_USERNAME` e `MLFLOW_PASSWORD`; os
workflows fazem o mapeamento. O acesso às VMs depende da rede/VPN do DEI.

Com dados preparados e ambiente instalado:

```bash
uv run --frozen python train.py --config configs/tuned_boosting.json
```

Esse comando treina, avalia e regista; pode reutilizar um modelo local compatível.
As fases e a opção `--retrain` estão no [guia de treino](baseline-workflow.md).
Falhas de ligação/autenticação interrompem o registo. O CLI não atribui por si só
os aliases de staging/production. Sem acesso ao servidor, usar `--no-tracking`.

O artefacto MLflow usa `skops`, código `flight_delay` e dependências da execução;
os tipos permitidos variam com o modelo. O joblib local e o artefacto do Registry
são formas de publicação do pipeline, não dois ajustes diferentes.

## Servidor existente

Os scripts `scripts/start_mlflow.sh` e `scripts/stop_mlflow.sh` gerem uma
instância Debian em segundo plano. Trabalham **na pasta onde os scripts estão**.
Na VM, são normalmente copiados para uma pasta dedicada, como `~/mlflow`.
Executá-los diretamente no checkout cria os dados ao lado dos scripts.

| Persistência nessa pasta | Conteúdo |
| --- | --- |
| `mlflow.db` | Metadados de experiências/runs. |
| `artifacts/` | Artefactos publicados. |
| `basic_auth.ini` / `basic_auth.db` | Configuração local e contas/permissões. |
| `.mlflow-secret-key` | Chave persistente usada pela autenticação. |
| `mlflow.log` / `mlflow.pid` | Log e PID da instância gerida pelos scripts. |

Na VM, antes do primeiro arranque:

1. Instalar `python3`, `python3-venv`, `python3-pip`, `iproute2` e `procps`.
2. Criar `~/mlflow-venv` e instalar `mlflow[auth]` na versão validada pela equipa.
3. Copiar os dois scripts para a pasta persistente do servidor.
4. Provisionar `basic_auth.ini` local com a configuração da instalação e
   credenciais iniciais próprias. Esse ficheiro é exigido pelo script e não é
   distribuído no repositório. Numa instalação existente, preservar o INI e a
   base de contas em vez de reinicializar o servidor.
5. Confirmar endereço/porta nos argumentos do script e as opções disponíveis
   com `~/mlflow-venv/bin/mlflow server --help`.

```bash
cd ~/mlflow
bash start_mlflow.sh
curl -f http://127.0.0.1:8080/health
```

O arranque usa basic auth, porta 8080, escuta `0.0.0.0` e um worker. Procura
primeiro `~/mlflow-venv/bin/mlflow`; `MLFLOW_BIN` permite outra venv. Verifica
`ss`, a porta e o ficheiro de autenticação. Cria/reutiliza a chave secreta,
inicia com `nohup` e guarda o PID. A mensagem inicial confirma o processo após
três segundos; confirmar disponibilidade com `/health` e logs.

Para parar a instância gerida por estes scripts:

```bash
cd ~/mlflow
bash stop_mlflow.sh
```

Atualizações dos scripts não migram bases nem artefactos. Para uma cópia
consistente, parar o serviço e copiar em conjunto metadados, artefactos,
autenticação e chave; depois reiniciar. Não apagar a base de contas nos reinícios.

## Verificação e diagnóstico

```bash
sudo ss -lptn 'sport = :8080'
tail -n 100 ~/mlflow/mlflow.log
curl -o /dev/null -s -w '%{http_code}\n' \
  http://127.0.0.1:8080/api/2.0/mlflow/experiments/search \
  -H 'Content-Type: application/json' -d '{}'
```

O recurso protegido deve rejeitar um pedido sem credenciais com 401. Repetir
com `curl -u UTILIZADOR ...` para testar a conta; o curl pede a palavra-passe.
`/health` verifica disponibilidade, não proteção de recursos.

Se mudar o endereço, rever `--allowed-hosts` e `--cors-allowed-origins` no script,
a URI dos clientes e as variáveis GitHub. Hosts e origens têm funções diferentes;
um erro 403 de origem não se resolve recriando contas. HTTP basic auth não
cifra o tráfego: a instalação atual depende do contexto de rede da equipa;
exposição fora desse contexto exige proteção adequada.

Porta ocupada: identificar a instância antes de a parar. Terminar só um worker
não termina necessariamente o servidor principal. Usar a venv correta para
instalar dependências e executar MLflow. Para evitar CRLF nos scripts, manter
os finais de linha LF definidos em `.gitattributes`.
