# Resultados do estudo de caso numa estação

Gerado por `docs/artigo/gerar_resultados.py` a partir dos arquivos gravados em `data/exports/serie_2010_2025_200est/caso_unico/` e da base comum; nenhum modelo foi rodado. Valores na escala de `y`, salvo indicação. Protocolo e decisões em `docs/caso_unico.md`.

## 1. Dados

- **Estação:** `USGS-11224000`, MF SAN JOAQUIN R NR MAMMOTH LAKES CA (Madera County, California); área de drenagem 43,8 mi².
- **Variável:** vazão média diária (USGS, parâmetro 00060, estatística 00003), em ft³/s.
- **Período:** 01/01/2010 a 31/12/2025 (5.844 dias).
- **Transformação:** y = (log(1 + Q) − μ) / σ, com μ = 3,9687 e σ = 1,3579 (média e desvio de log(1 + Q) nos dias visíveis do treino). As métricas em ft³/s desfazem essa transformação.
- **Rótulos:** dia com qualificador USGS de problema de medição (gelo, equipamento, remanso, manutenção, cheia); esses dias não entram nas métricas de reconstrução e de forecast.

| bloco | início | fim | dias | observados | visíveis | escondidos | rotulados | tipos de rótulo |
|---|---|---|---|---|---|---|---|---|
| treino | 01/01/2010 | 07/08/2019 | 3.506 | 3.401 | 3.401 | 0 | 41 | `ESTIMATED;ICE` (41) |
| validação | 08/08/2019 | 31/12/2021 | 877 | 877 | 790 | 87 | 0 | — |
| calibração | 01/01/2022 | 07/08/2023 | 584 | 584 | 528 | 56 | 23 | `ESTIMATED;ICE` (23) |
| teste | 08/08/2023 | 31/12/2025 | 877 | 877 | 802 | 75 | 125 | `ESTIMATED;ICE` (125) |

## 2. Protocolo

- **Semente:** 0 (ajuste, amostras preditivas, picos e BoTorch).
- **Contexto do M1 (`ctx_years`):** 3,0 anos antes do bloco ou da origem.
- **Forecast:** origens a cada 7 dias em cada bloco, h = 1 a 30; horizontes oficiais 1, 7, 30. Origens: validação 126, calibração 84, teste 126.
- **α:** 0,05 (intervalos de 95%). **Limiar de alerta:** quantil 0,99 do escore nos dias visíveis da calibração.
- **Regra de seleção:** média dos postos (IS em h = 1, 7, 30 e NLPD); desempate pelo IS médio; sensibilidade: regra dos 2% (select_hyperparameters). Orçamento: 12 avaliações por modelo, só na validação.
- **Regra das iterações:** numa rodada de referência longa, a primeira iteração em que a média móvel da loss do treino (janela 500) fez 95% da queda total (da média das 50 primeiras à média das 500 últimas), arredondada para cima a um múltiplo de 100. O mesmo ITERS vale na busca e no ajuste final.

| modelo | rodada de referência | iterações da referência | ITERS |
|---|---|---|---|
| M1 GP Student‑t | nu = 3, M = 350, curto = sim | 5.000 | 800 |
| M2 RGP‑t | nu = 3, lags = 2, M = 64 | 3.000 | 1.100 |
| M3 GPLVM | Q = 5, M = 64, W = 7, nu = 3 | 5.000 | 1.400 |

## 3. Busca de hiperparâmetros

### M1 GP Student‑t

- **Espaço:** nu {3, 5, 10} × M {128, 350} × curto {não, sim}
- **Método:** grade completa (12 combinações).
- **Escolhida (média dos postos):** nu = 3, M = 350, curto = sim. Regra dos 2% (sensibilidade): nu = 3, M = 350, curto = sim.

Ordem da regra (a primeira linha é a escolhida); NLPD nos dias escondidos da validação, IS do forecast sem o fator conformal.

| nu | M | curto | NLPD | IS h=1 | IS h=7 | IS h=30 | IS médio | nota (postos) | min | 2% |
|---|---|---|---|---|---|---|---|---|---|---|
| 3 | 350 | sim | -0,398 | 1,630 | 2,235 | 3,332 | 2,399 | 1,67 | 3,0 | vence |
| 10 | 350 | sim | -0,321 | 1,485 | 2,098 | 3,345 | 2,309 | 2,17 | 2,1 |  |
| 5 | 350 | sim | -0,344 | 1,572 | 2,179 | 3,402 | 2,384 | 2,17 | 2,8 |  |
| 3 | 128 | sim | -0,174 | 2,257 | 3,208 | 3,861 | 3,109 | 5,00 | 1,0 |  |
| 5 | 128 | sim | -0,151 | 1,978 | 3,002 | 3,893 | 2,958 | 5,17 | 0,9 |  |
| 10 | 128 | sim | -0,111 | 1,799 | 2,964 | 4,075 | 2,946 | 5,33 | 1,0 |  |
| 10 | 128 | não | 0,293 | 2,345 | 2,996 | 8,193 | 4,511 | 7,33 | 0,7 |  |
| 5 | 128 | não | 0,310 | 2,655 | 3,121 | 7,975 | 4,584 | 8,33 | 0,7 |  |
| 3 | 350 | não | 0,271 | 2,955 | 3,642 | 10,629 | 5,742 | 9,33 | 2,6 |  |
| 5 | 350 | não | 0,323 | 2,708 | 3,389 | 9,468 | 5,188 | 10,33 | 2,5 |  |
| 10 | 350 | não | 0,355 | 2,481 | 3,350 | 9,370 | 5,067 | 10,50 | 2,1 |  |
| 3 | 128 | não | 0,343 | 2,964 | 3,377 | 8,261 | 4,867 | 10,67 | 0,9 |  |

### M2 RGP‑t

- **Espaço:** nu {3, 5, 10} × lags {1, 2} × M {32, 64}
- **Método:** grade completa (12 combinações), hidden = 32 fixo.
- **Escolhida (média dos postos):** nu = 3, lags = 2, M = 64. Regra dos 2% (sensibilidade): nu = 3, lags = 2, M = 64.

Ordem da regra (a primeira linha é a escolhida); NLPD nos dias escondidos da validação, IS do forecast sem o fator conformal.

| nu | lags | M | NLPD | IS h=1 | IS h=7 | IS h=30 | IS médio | nota (postos) | min | 2% |
|---|---|---|---|---|---|---|---|---|---|---|
| 3 | 2 | 64 | -0,253 | 1,987 | 2,146 | 2,789 | 2,308 | 3,17 | 21,0 | vence |
| 3 | 1 | 32 | -0,134 | 1,946 | 2,146 | 3,000 | 2,364 | 5,00 | 20,6 |  |
| 5 | 2 | 64 | -0,035 | 1,899 | 2,227 | 2,774 | 2,300 | 5,33 | 63,6 |  |
| 3 | 2 | 32 | -0,084 | 2,276 | 2,130 | 2,974 | 2,460 | 5,83 | 20,5 |  |
| 5 | 1 | 64 | 0,030 | 1,889 | 2,153 | 2,896 | 2,313 | 6,00 | 21,0 |  |
| 5 | 1 | 32 | 0,156 | 1,895 | 2,127 | 2,927 | 2,316 | 6,00 | 20,7 |  |
| 10 | 1 | 32 | 0,238 | 1,668 | 2,151 | 2,931 | 2,250 | 6,83 | 63,4 |  |
| 5 | 2 | 32 | 0,024 | 1,944 | 2,211 | 2,961 | 2,372 | 7,00 | 63,3 |  |
| 3 | 1 | 64 | -0,126 | 2,402 | 2,315 | 2,987 | 2,568 | 7,33 | 20,9 |  |
| 10 | 2 | 32 | 0,301 | 1,858 | 2,264 | 2,837 | 2,320 | 8,00 | 63,3 |  |
| 10 | 1 | 64 | 0,330 | 1,841 | 2,208 | 2,930 | 2,326 | 8,17 | 63,5 |  |
| 10 | 2 | 64 | 0,592 | 1,978 | 2,242 | 2,680 | 2,300 | 9,33 | 63,5 |  |

### M3 GPLVM

- **Espaço:** Q {2, 3, 5} × M {32, 64} × W {7, 14} × nu {3, 5, 10, 20}
- **Método:** BoTorch: 4 pontos Sobol + 8 propostas qLogNEHVI (aquisição de `src/gplvm3/search.py`), entre 48 combinações.
- **Escolhida (média dos postos):** Q = 5, M = 64, W = 7, nu = 10. Regra dos 2% (sensibilidade): Q = 5, M = 64, W = 7, nu = 20.

Ordem da regra (a primeira linha é a escolhida); NLPD nos dias escondidos da validação, IS do forecast sem o fator conformal.

| tentativa | origem | Q | M | W | nu | NLPD | IS h=1 | IS h=7 | IS h=30 | IS médio | nota (postos) | min | 2% |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 6 | qLogNEHVI | 5 | 64 | 7 | 10 | -1,443 | 0,471 | 1,892 | 3,336 | 1,900 | 2,50 | 0,5 | elegível |
| 8 | qLogNEHVI | 5 | 64 | 7 | 20 | -1,419 | 0,500 | 1,844 | 3,333 | 1,892 | 3,83 | 0,5 | vence |
| 3 | Sobol | 3 | 64 | 7 | 3 | -1,442 | 0,738 | 1,903 | 3,200 | 1,947 | 4,00 | 0,6 | elegível |
| 1 | Sobol | 3 | 64 | 7 | 10 | -1,418 | 0,659 | 1,905 | 3,157 | 1,907 | 4,83 | 0,8 | elegível |
| 10 | qLogNEHVI | 3 | 32 | 7 | 5 | -1,426 | 0,688 | 2,336 | 3,066 | 2,030 | 4,83 | 0,4 | elegível |
| 12 | qLogNEHVI | 3 | 64 | 7 | 20 | -1,396 | 0,588 | 1,948 | 3,174 | 1,903 | 5,33 | 0,5 |  |
| 9 | qLogNEHVI | 5 | 32 | 7 | 20 | -1,366 | 0,557 | 1,977 | 3,397 | 1,977 | 6,67 | 0,4 |  |
| 7 | qLogNEHVI | 5 | 64 | 7 | 3 | -1,363 | 0,636 | 2,312 | 3,311 | 2,086 | 7,50 | 0,5 |  |
| 2 | Sobol | 5 | 32 | 14 | 20 | -1,300 | 0,963 | 4,214 | 3,071 | 2,750 | 8,83 | 0,7 |  |
| 5 | qLogNEHVI | 2 | 64 | 7 | 20 | -1,088 | 0,758 | 2,020 | 3,452 | 2,077 | 9,83 | 0,5 |  |
| 11 | qLogNEHVI | 2 | 64 | 7 | 5 | -1,045 | 0,672 | 2,308 | 3,401 | 2,127 | 9,83 | 0,5 |  |
| 4 | Sobol | 2 | 32 | 14 | 10 | -0,667 | 1,500 | 3,685 | 2,959 | 2,715 | 10,00 | 0,5 |  |

## 4. Teste

Medido uma vez, no fim de cada notebook (09–11). "Bruto" é o intervalo do próprio modelo; "conformal", depois do fator da calibração.

### 4.1 Reconstrução (dias escondidos do teste)

| modelo | intervalo | n | RMSE | RMSE (ft³/s) | NLPD | cobertura 95% | largura média | IS |
|---|---|---|---|---|---|---|---|---|
| M1 GP Student‑t | bruto | 75 | 0,108 | 39,8 | -0,594 | 100,0% | 0,998 | 0,998 |
| M1 GP Student‑t | conformal | 75 | 0,108 | 39,8 | -0,594 | 100,0% | 1,015 | 1,015 |
| M2 RGP‑t | bruto | 75 | 0,278 | 52,1 | -0,602 | 92,0% | 0,395 | 2,159 |
| M2 RGP‑t | conformal | 75 | 0,278 | 52,1 | -0,602 | 98,7% | 2,319 | 2,575 |
| M3 GPLVM | bruto | 75 | 0,043 | 10,3 | -1,508 | 100,0% | 0,301 | 0,301 |
| M3 GPLVM | conformal | 75 | 0,043 | 10,3 | -1,508 | 100,0% | 0,381 | 0,381 |

### 4.2 Forecast (h = 1, 7 e 30)

O NLPD do forecast não está disponível: a saída de forecast grava só a média e os quantis 2,5% e 97,5%.

| h | modelo | n | RMSE | IS bruto | cobertura bruto | IS conformal | cobertura conformal |
|---|---|---|---|---|---|---|---|
| 1 | M1 GP Student‑t | 110 | 0,183 | 1,293 | 98,2% | 1,621 | 99,1% |
| 1 | M2 RGP‑t | 110 | 0,211 | 1,647 | 90,9% | 3,078 | 100,0% |
| 1 | M3 GPLVM | 110 | 0,097 | 0,605 | 91,8% | 0,656 | 98,2% |
| 1 | persistência | 110 | 0,085 | 0,527 | 97,3% | 0,600 | 97,3% |
| 1 | climatologia | 110 | 0,494 | 2,520 | 95,5% | 2,611 | 98,2% |
| 7 | M1 GP Student‑t | 106 | 0,331 | 1,857 | 93,4% | 2,038 | 99,1% |
| 7 | M2 RGP‑t | 106 | 0,354 | 2,181 | 91,5% | 4,370 | 100,0% |
| 7 | M3 GPLVM | 106 | 0,310 | 1,855 | 97,2% | 1,986 | 97,2% |
| 7 | persistência | 106 | 0,324 | 1,749 | 97,2% | 1,935 | 99,1% |
| 7 | climatologia | 106 | 0,507 | 2,645 | 95,3% | 2,737 | 97,2% |
| 30 | M1 GP Student‑t | 103 | 0,436 | 2,005 | 100,0% | 2,696 | 100,0% |
| 30 | M2 RGP‑t | 103 | 0,383 | 1,877 | 100,0% | 3,834 | 100,0% |
| 30 | M3 GPLVM | 103 | 0,422 | 2,063 | 100,0% | 2,474 | 100,0% |
| 30 | persistência | 103 | 0,695 | 2,779 | 96,1% | 3,045 | 100,0% |
| 30 | climatologia | 103 | 0,436 | 2,303 | 98,1% | 2,768 | 100,0% |

Origens do teste em que o modelo erra menos que a persistência: M1 GP Student‑t: h = 1 25/110, h = 7 49/106, h = 30 75/103; M2 RGP‑t: h = 1 58/110, h = 7 53/106, h = 30 77/103; M3 GPLVM: h = 1 47/110, h = 7 48/106, h = 30 78/103.

### 4.3 Detecção contra os rótulos da USGS (teste)

| modelo | dias | rotulados | taxa base | AUC | AP | alertas | precisão | recall |
|---|---|---|---|---|---|---|---|---|
| M1 GP Student‑t | 802 | 125 | 0,156 | 0,466 | 0,153 | 6 | 0,333 | 0,016 |
| M2 RGP‑t | 802 | 125 | 0,156 | 0,409 | 0,123 | 2 | 0,000 | 0,000 |
| M3 GPLVM | 802 | 125 | 0,156 | 0,500 | 0,170 | 10 | 0,200 | 0,016 |

Todos os rótulos do teste são `ESTIMATED;ICE` (tabela da seção 1).

### 4.4 Picos sintéticos (teste)

20 sementes; em cada uma, dias do teste visíveis, sem rótulo e não escondidos, espaçados pelo menos 30 dias, metade com pico e metade de controle; AUC entre os escores dos dias com pico e de controle. Amplitudes originais: 1, 2, 3 em y. Amplitudes novas: 1, 2, 3 × σ_Δ, com σ_Δ = 0,1269 (desvio padrão das diferenças diárias de y no treino, pares de dias consecutivos observados e visíveis). As amplitudes foram trocadas depois do teste, porque a AUC saturava em 1,0; só os picos foram refeitos.

| modelo | amplitudes | amplitude (y) | AUC média | AUC mínima | AUC máxima | sementes |
|---|---|---|---|---|---|---|
| M1 GP Student‑t | original | 1 | 0,998 | 0,977 | 1,000 | 20 |
| M1 GP Student‑t | original | 2 | 1,000 | 1,000 | 1,000 | 20 |
| M1 GP Student‑t | original | 3 | 1,000 | 1,000 | 1,000 | 20 |
| M1 GP Student‑t | nova | 1 σ_Δ = 0,127 | 0,766 | 0,473 | 0,927 | 20 |
| M1 GP Student‑t | nova | 2 σ_Δ = 0,254 | 0,887 | 0,673 | 0,992 | 20 |
| M1 GP Student‑t | nova | 3 σ_Δ = 0,381 | 0,949 | 0,791 | 1,000 | 20 |
| M2 RGP‑t | original | 1 | 0,988 | 0,909 | 1,000 | 20 |
| M2 RGP‑t | original | 2 | 0,995 | 0,909 | 1,000 | 20 |
| M2 RGP‑t | original | 3 | 1,000 | 1,000 | 1,000 | 20 |
| M2 RGP‑t | nova | 1 σ_Δ = 0,127 | 0,707 | 0,424 | 0,826 | 20 |
| M2 RGP‑t | nova | 2 σ_Δ = 0,254 | 0,873 | 0,644 | 1,000 | 20 |
| M2 RGP‑t | nova | 3 σ_Δ = 0,381 | 0,925 | 0,735 | 1,000 | 20 |
| M3 GPLVM | original | 1 | 1,000 | 1,000 | 1,000 | 20 |
| M3 GPLVM | original | 2 | 1,000 | 1,000 | 1,000 | 20 |
| M3 GPLVM | original | 3 | 1,000 | 1,000 | 1,000 | 20 |
| M3 GPLVM | nova | 1 σ_Δ = 0,127 | 0,896 | 0,765 | 1,000 | 20 |
| M3 GPLVM | nova | 2 σ_Δ = 0,254 | 0,981 | 0,856 | 1,000 | 20 |
| M3 GPLVM | nova | 3 σ_Δ = 0,381 | 0,996 | 0,932 | 1,000 | 20 |

### 4.5 Projeção longa (notebook 13)

Uma única previsão do último dia da calibração (07/08/2023) até o fim do teste (h = 1 a 877), lendo só os dias visíveis até a origem. Fator conformal único, de uma projeção do fim da validação até o fim da calibração (561 dias avaliados). Métricas nos dias avaliados do teste (com valor e sem rótulo).

| modelo | n | RMSE | cobertura (modelo) | cobertura (conformal) | fator |
|---|---|---|---|---|---|
| M1 GP Student‑t | 752 | 0,573 | 99,5% | 100,0% | 1,427 |
| M2 RGP‑t | 752 | 0,424 | 99,1% | 99,1% | 0,985 |
| M3 GPLVM | 752 | 0,492 | 98,8% | 99,1% | 1,114 |
| climatologia | 752 | 0,502 | — | — | — |

## 5. Fatores conformais e limiar

Todos tirados do bloco de calibração da estação. O fator multiplica a meia‑largura do intervalo em torno da média (> 1 alarga, < 1 estreita).

| modelo | limiar (escore) | fator reconstrução | fator h = 1 | fator h = 7 | fator h = 30 | fator h = 1–30 (mín–máx) | fator projeção longa |
|---|---|---|---|---|---|---|---|
| M1 GP Student‑t | 5,308 | 1,017 | 1,438 | 1,521 | 1,344 | 1,119 – 1,778 | 1,427 |
| M2 RGP‑t | 1816,982 | 5,867 | 7,651 | 3,719 | 2,042 | 2,000 – 7,651 | 0,985 |
| M3 GPLVM | 3,347 | 1,263 | 1,802 | 1,186 | 1,199 | 0,965 – 3,671 | 1,114 |
| persistência | — | — | 1,379 | 1,240 | 1,163 | 0,997 – 1,379 | — |
| climatologia | — | — | 1,143 | 1,143 | 1,261 | 1,103 – 1,262 | — |

## 6. Tempo e hardware

- **CPU:** 12th Gen Intel(R) Core(TM) i5-12450H, 8 núcleos físicos, 12 lógicos; sem GPU (PyTorch para CPU). Sistema: Windows-11-10.0.26300-SP0.
- **Threads:** busca do M1 em 4 processos e do M2 em 6 processos, 1 thread cada; M3 em sequência, com 4 threads (`cu.THREADS_AJUSTE` registra as threads do ajuste final de cada modelo).
- O M2 rodou com o computador entrando em suspensão em dois intervalos; os tempos do M2 na busca podem incluir esse tempo parado.

| modelo | ITERS | referência: iterações | referência: min | referência: s/iteração | escolhido na busca: min (ajuste + validação) | busca: soma dos 12 candidatos (min) | threads do ajuste final |
|---|---|---|---|---|---|---|---|
| M1 GP Student‑t | 800 | 5.000 | 7,3 | 0,088 | 3,0 | 20,1 | 1 |
| M2 RGP‑t | 1.100 | 3.000 | 34,9 | 0,698 | 21,0 | 505,4 | 1 |
| M3 GPLVM | 1.400 | 5.000 | 1,1 | 0,013 | 0,5 | 6,6 | 4 |

## 7. Versões

| pacote | versão |
|---|---|
| Python | 3.14.8 |
| torch | 2.15.0 |
| gpytorch | 1.15.2 |
| botorch | 0.18.1 |
| numpy | 2.5.4 |
| pandas | 3.0.6 |
| scipy | 1.18.1 |
| matplotlib | 3.11.2 |
