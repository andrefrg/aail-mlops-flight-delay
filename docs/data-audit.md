# Auditoria inicial dos dados

`notebooks/01_data_audit.ipynb` apresenta a análise inicial. A lógica reutilizável
está em `src/flight_delay/data/audit.py`, com CLI em `scripts/audit_data.py`.
A auditoria não altera os CSV nem treina modelos. O notebook conserva saídas
agregadas para leitura; afirmações sobre decisões futuras pertencem à fase
inicial. As regras adotadas depois estão em [baseline-workflow.md](baseline-workflow.md).

## Executar

Usar o ambiente do projeto (Python >=3.10). Para abrir notebooks, instalar também
as dependências de `requirements-audit.txt` num ambiente apropriado.

```bash
uv run --frozen python scripts/audit_data.py
```

As fontes predefinidas são `dataset/flights_2022.csv` e `dataset/flights_2023.csv`,
relativas ao repositório, independentemente do diretório corrente. `--data-dir`
permite outro local. No notebook, definir `FLIGHT_DATA_DIR` antes de iniciar o
kernel para mudar a origem.

A leitura usa blocos de 100 000 linhas (ajustável com `--chunksize`).
`reports/generated/data_audit/`, fora do Git, recebe schema, hashes, contagens
de qualidade, ausências brutas/elegíveis, classes, cobertura e subgrupos.
`summary.json` inclui versões e proveniência; o notebook verifica alterações
nas fontes e política antes de reutilizar resultados, e rejeita resumos parciais.

## Interpretação

A política `configs/feature_policy.csv` revê os 109 campos e os oito inputs
iniciais. Um campo candidato precisa de disponibilidade pré-partida confirmada
no contrato de inferência; a classificação documental não mede importância
preditiva. A auditoria distingue ausência estrutural, valor inválido e zero.
ArrDelay negativo representa chegada antecipada, não ausência.

A contagem de chaves candidatas repetidas usa SQLite temporário em disco. Uma
repetição não prova igualdade de todas as colunas nem autoriza remoção automática.
Campos sem chave válida são reportados separadamente. `--skip-duplicates` omite
este controlo e assinala-o. A memória dos contadores cresce com a cardinalidade;
os hashes completos exigem uma passagem adicional pelos CSV.

Na primeira auditoria encontraram-se cinco voos elegíveis com duração prevista
não positiva. A preparação adotou a passagem desses valores a ausência, com
imputação aprendida apenas no treino. O notebook conserva a investigação inicial.

Os controlos de qualidade podem cobrir toda a fonte; a seleção de features/modelos
não deve usar outcomes do teste. Por omissão, o notebook mostra distribuições
do alvo só até junho de 2023.

## Verificação

```bash
PYTHONPATH=src:tests:. uv run --frozen python -m pytest tests/test_data_audit.py
uv run --frozen python scripts/audit_data.py --max-chunks 1 --chunksize 1000 --skip-duplicates
```

O segundo comando é um smoke test parcial, com saída própria `data_audit_smoke`;
não é uma amostra representativa. Interpretar a auditoria completa apenas após
uma execução concluída e com `summary.json` atualizado.
