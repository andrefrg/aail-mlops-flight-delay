# LightGBM com features de rota

A variante `lgbm_schedule_route` acrescenta duas categorias ao LightGBM com horário. `route` junta origem e destino e preserva a direção. `carrier_route` junta companhia, origem e destino. Ambas são calculadas no pipeline a partir dos campos que a API já recebe.

`configs/lightgbm_route_experiment.json` compara as duas variantes nas mesmas partições temporais. `configs/lightgbm_challenger.json` contém apenas o LightGBM original como candidato para uma futura comparação em staging com o CatBoost v54. Os workflows existentes continuam a usar a configuração de sete candidatos.

| Modelo | 2022 Q4 | 2023 Q1 | 2023 Q2 | Média dos folds | Teste histórico | Média por batch live |
|---|---:|---:|---:|---:|---:|---:|
| CatBoost v54 | 0,3918 | 0,3889 | 0,4245 | 0,4017 | 0,4094 | 0,3353 |
| LightGBM original | 0,3924 | 0,3874 | 0,4208 | 0,4002 | 0,4111 | 0,3434 |
| LightGBM com rota | 0,3879 | 0,3844 | 0,4175 | 0,3966 | 0,4057 | 0,3490 |

O teste histórico contém 3.463.444 voos de julho a dezembro de 2023. A comparação live reproduz 378 batches de 1.000 voos de fevereiro de 2024 com os multiplicadores definidos no treino histórico. O LightGBM com rota superou o original em 225 batches e 18 de 23 dias. Isto é evidência retrospetiva, pois esses batches já tinham sido analisados. Em sandbox, 19 pedidos repetiram os mesmos 1.000 voos de janeiro de 2024. Nesse conjunto, a v54 fez 0,3137 e o LightGBM com rota fez 0,3375.

O critério atual dos folds favorece o CatBoost. A vantagem do LightGBM original no teste histórico e no replay live justifica a sua comparação em staging. A variante de rota precisa de confirmação em rondas novas antes de qualquer proposta de promoção.

## Reproduzir

Usar uma checkout de experiência com as dependências de treino e o dataset base preparado pelo DVC. O treino escreve modelos e relatórios nos diretórios locais dessa checkout.

```bash
python train.py --config configs/lightgbm_route_experiment.json --no-tracking
```

Para preparar só o candidato LightGBM original, usar `configs/lightgbm_challenger.json` no mesmo comando. O modelo exportado em `models/model.joblib` pode ser carregado pela API existente com `MODEL_PATH`. Para comparar com a v54, usar os mesmos pedidos e rótulos em ambos, calcular o macro-F1 por batch e fazer a média. Preservar o identificador do batch no relatório e mantê-lo fora das features.
