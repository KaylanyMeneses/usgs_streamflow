# Estudo de caso numa estação

Os três modelos (GP Student‑t, RGP‑t e Bayesian GPLVM) rodam numa única estação, com **o mesmo protocolo**, escrito uma vez em `src/caso_unico.py`. Cada modelo tem um notebook curto, com os seus resultados, e um quarto notebook junta os três.

| Arquivo | Conteúdo |
|---|---|
| `src/caso_unico.py` | o protocolo: estação, alvos, iterações, busca e regra de escolha, calibração, avaliação, picos sintéticos, figuras e gravação |
| `src/caso_unico_modelos.py` | os três modelos no formato comum (`ajustar`, `reconstruir`, `prever`); o código dos modelos não é alterado |
| `src/caso_unico_figuras.py` | figuras e tabelas do artigo (notebooks 08 e 12) |
| `notebooks/08_caso_unico_descritiva.ipynb` | análise descritiva da estação, sem modelos |
| `notebooks/09_caso_unico_modelo1.ipynb` | Modelo 1, GP Student‑t (`src/model1_gp.py`) |
| `notebooks/10_caso_unico_modelo2.ipynb` | Modelo 2, RGP‑t (`src/model2_rgp.py`, do Murilo) |
| `notebooks/11_caso_unico_modelo3.ipynb` | Modelo 3, Bayesian GPLVM (`src/gplvm3/`, da Kaylany) |
| `notebooks/12_caso_unico_comparacao.ipynb` | tabelas e figuras dos três lado a lado; só lê as saídas gravadas |
| `notebooks/13_caso_unico_projecao.ipynb` | projeção única sobre todo o teste, a partir do fim da calibração, com os modelos gravados |

As saídas ficam em `data/exports/serie_2010_2025_200est/caso_unico/<modelo>/`: `resultados.parquet` e `forecast.parquet` (com o fator conformal), `picos.csv`, `busca.csv`, `referencia.json`, `config.json` e as tabelas do teste (`teste_*.csv`). Depois vieram o `modelo.pt` (o modelo ajustado), o `fator_projecao.json` e o `projecao_teste.parquet` (seção abaixo).

As figuras finais são gravadas em PDF em `docs/artigo/figuras/` por `cu.salvar_figura`, que nunca troca um PDF existente por outro diferente:
- `perfil_sazonal`, `diferencas_diarias` e `autocorrelacao`, no notebook 08 (análise descritiva, sem modelos), que também grava `docs/artigo/descritiva.csv`;
- `serie_blocos`, `rmse_horizonte` e `picos_auc`, no notebook 12;
- `reconstrucao_zoom`, `reconstrucao_dispersao`, `forecast_origens` e `escore_teste`, no notebook 12 (seção 6, `src/caso_unico_figuras.py`), com 5,5 polegadas de largura e os intervalos conformais;
- `reconstrucao_m1`, `reconstrucao_m2` e `reconstrucao_m3`, nos notebooks 09 a 11;
- `projecao_teste`, no notebook 13.

Na `forecast_origens`, as três origens foram escolhidas pelo comportamento observado (maior subida, pico e maior queda), só para ilustrar. No exemplo de pico da `escore_teste`, cada `modelo.pt` refaz só a inferência do teste com os picos (semente 0, 2 σ_Δ), sem gravar nenhuma métrica; os escores aparecem como posto entre os escores da calibração de cada modelo, porque as escalas dos três são diferentes.

## Modelos gravados e projeção longa

- **`modelo.pt`.** Os ajustes finais foram refeitos depois dos notebooks 09–11, com os hiperparâmetros e o `ITERS` do `config.json`, a semente 0 e o mesmo número de threads (`cu.gravar_modelo`), e gravados inteiros. Para ler: `cu.carregar_modelo(modelo)`, com o mesmo código de `src/`. O notebook 13 confere que o modelo regravado reproduz o `forecast.parquet` salvo.
- **Projeção longa (notebook 13).** Uma única previsão por modelo, do último dia da calibração até o fim do teste (h = 1 a 877), lendo só os dias visíveis até a origem e sem picos sintéticos.
- **Fator conformal da projeção.** Um único fator para todos os horizontes, tirado de uma projeção do último dia da validação até o fim da calibração, com a fórmula de `forecast_conformal_factors` aplicada a todos os dias juntos. É uma simplificação: os resíduos de uma mesma projeção são autocorrelacionados, e a cobertura de 95% não é garantida. As métricas oficiais do teste continuam as dos notebooks 09–11.

## Regras de condução

- Nenhuma decisão usa resultados de teste. Tudo abaixo foi fixado antes de rodar.
- O teste roda uma única vez, no fim de cada notebook.

## Decisões fixadas

| Item | Decisão |
|---|---|
| Estação | `USGS-11224000` (regra prévia: pelo menos 20 rótulos e 80% de dias visíveis no teste; entre essas, a com mais rótulos). Todos os rótulos são `ESTIMATED;ICE`. |
| Dados | a mesma `serie` (blocos, dias escondidos, normalização), filtrada para a estação |
| θ | treinado só no treino, nos três modelos |
| Sementes | fixas (`SEMENTE = 0`) no ajuste, nas amostras preditivas, nos picos e no BoTorch |
| Orçamento de busca | 12 avaliações por modelo, só na validação |
| Regra de escolha | média dos postos: `posto_is` (média dos postos do interval score em h = 1, 7 e 30) e `posto_nlpd` (NLPD nos dias escondidos); vence a menor; desempate pelo menor IS médio. Coluna de sensibilidade com a regra dos 2% (`select_hyperparameters`). |
| Iterações | escolhidas por modelo numa rodada de referência, olhando só a loss do treino; iguais na busca e no ajuste final |
| Forecast | origens a cada 7 dias; h de 1 a 30; oficiais 1, 7 e 30 |
| Linhas de base | persistência e climatologia (funções comuns), também com conformal |
| Calibração | limiar no quantil de 99% do escore; um fator conformal para a reconstrução e um por horizonte no forecast, todos da calibração da estação |
| Picos sintéticos | 20 sementes × amplitudes 1, 2 e 3 em `y` (trocadas depois do teste por 1, 2 e 3 × σ_Δ; ver abaixo). Em cada semente: dias do teste visíveis, sem rótulo e não escondidos, espaçados pelo menos 30 dias, metade com pico e metade de controle. O modelo refaz a inferência no teste com os picos inseridos. Reporta-se a média e a faixa da AUC. |
| Escalas | métricas em `y` e em ft³/s (o NLPD fica sempre em `y`) |

| bloco | dias | escondidos | rótulos |
|---|---|---|---|
| treino | 3506 | — | 41 |
| validação | 877 | 87 | 0 |
| calibração | 584 | 56 | 23 |
| teste | 877 | 75 | 125 |

## Busca de cada modelo

| Modelo | Método | Espaço | Escore de detecção |
|---|---|---|---|
| M1, GP Student‑t | grade completa | ν {3, 5, 10} × M {128, 350} × curto {não, sim} = 12 | 1/E[τ], com o dia dentro do ajuste |
| M2, RGP‑t | grade completa | ν {3, 5, 10} × lags {1, 2} × M {32, 64}, com hidden = 32: 12 | 1/E[τ] contra a previsão de 1 passo, sem o dia |
| M3, GPLVM | BoTorch: 4 pontos Sobol + 8 propostas qLogNEHVI | Q {2, 3, 5} × M {32, 64} × W {7, 14} × ν {3, 5, 10, 20} = 48 combinações, 12 tentativas | −log p do dia, com o dia fora da janela |

No M3, W = 30 e M = 128 ficaram de fora antes de rodar: com uma estação, o treino tem cerca de 485 janelas com W = 7, 243 com W = 14 e 116 com W = 30. A aquisição é a de `src/gplvm3/search.py` (`_next_candidate`); a escolha usa a regra comum sobre as 12 tentativas.

Nos Modelos 1 e 2, os candidatos rodam em processos paralelos (um núcleo cada). O resultado é o mesmo da execução em sequência.

**Iterações.** A rodada de referência usa o candidato mais pesado da grade (M1: ν = 3, M = 350, curto; M2: ν = 3, lags = 2, M = 64; M3: Q = 5, M = 64, W = 7, ν = 3), com 5000 iterações (3000 no M2). `ITERS` é a primeira iteração em que a média móvel da loss do treino (500 iterações) já fez 95% da queda total, da média das 50 primeiras à média das 500 últimas, arredondada para cima a um múltiplo de 100. Resultado: M1, 800; M2, 1100; M3, 1400. Uma primeira versão da regra ("a média móvel fica a menos de 2% da queda total do nível final") não funcionou: no M1, o ruído do minilote é maior que essa tolerância, e a regra devolvia o fim da rodada.

## Amplitudes dos picos: mudança depois do teste

Com as amplitudes 1, 2 e 3 em `y`, a AUC dos picos ficou em cerca de 1,0 nos três modelos já na menor amplitude: a medida principal da detecção não separava os modelos. **Depois do teste**, as amplitudes passaram a ser 1, 2 e 3 × σ_Δ, com σ_Δ = 0,1269, o desvio padrão das diferenças diárias de `y` no treino (pares de dias consecutivos, ambos observados e visíveis; `cu.sigma_delta`). Por isso, os picos novos não são uma medida fixada antes de ver o teste, e isso deve ser declarado no artigo.

- **Só os picos foram refeitos** (`cu.refazer_picos`). Foram usados os `modelo.pt` gravados, sem reajuste, com as mesmas 20 sementes, o mesmo espaçamento e os mesmos dias sorteados.
- Treino, busca, calibração, as outras métricas do teste e a projeção não mudaram.
- Os resultados anteriores continuam gravados em `picos_amplitude_original.csv` e `teste_picos_amplitude_original.csv`; os novos usam os nomes originais (`picos.csv` e `teste_picos.csv`).
- No `config.json`, só a entrada `picos` foi atualizada (σ_Δ, múltiplos e amplitudes novas e originais).
- Os notebooks 09–11 mostram ainda os picos com as amplitudes originais; o notebook 12 mostra os novos, ao lado dos originais.

## Interface de cada modelo

- `ajustar(serie_est, hiper, iters)` devolve o modelo e a loss do treino (`history`).
- `reconstruir(modelo, serie_est, bloco, dias=None)` devolve `media`, `q025`, `q975`, `escore` e `logp` de cada dia do bloco.
  - No M1, a Etapa B usa a janela de contexto (3 anos antes do bloco) e o bloco inteiro.
  - No M2, é a previsão causal de 1 passo de cada dia.
  - No M3, os dias visíveis vêm das janelas do bloco, os dias sem valor visível são imputados por uma janela centrada, e `escore` é o escore do dia ("deixa um de fora").
  - `dias=` é opcional e só restringe quais dias são pontuados; a inferência de cada modelo continua usando o que ele normalmente usa.
- `prever(modelo, serie_est, alvos)` devolve `media`, `q025` e `q975` de cada (origem, h).
  - No M2, a GRU codifica a série inteira uma vez só, em vez de uma vez por origem. Isso é válido porque ela é causal: o notebook 10 confere que o estado na origem é o mesmo com a série cortada na origem e que alterar os dias depois da origem não muda a previsão. A diferença para `model2_rgp.run_forecast` é só o ruído de Monte Carlo.

Os picos usam a mesma função: `reconstruir(modelo, serie_com_picos, "teste", dias=picos_e_controles)`, lendo a coluna `escore`.

## Limitações a declarar

- É um estudo de caso: os resultados valem para essa estação.
- As amostras são pequenas: 87 dias escondidos na validação e 75 no teste.
- Os Modelos 2 e 3 rodam como locais, sem compartilhar informação entre estações.
- A reconstrução não é simétrica: M1 e M3 usam os dois lados da lacuna, e o M2 só o passado.
- Os escores têm naturezas diferentes: dentro do ajuste (M1), previsão de 1 passo (M2) e dia deixado de fora (M3).
- Os rótulos são todos de gelo estimado, por isso a detecção principal é pelos picos sintéticos.
- A busca do M3 é Bayesiana e a dos outros é em grade, mas o orçamento e a regra de escolha são os mesmos.
- As origens a cada 7 dias se sobrepõem: os resíduos não são independentes, o que enfraquece a garantia do conformal.
