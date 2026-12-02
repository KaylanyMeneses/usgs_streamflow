# Modelo 3: Bayesian GPLVM com ruído Student-t sobre janelas

Um único modelo para as três tarefas do projeto: **reconstruir** dias sem valor, **detectar** dias anômalos e **prever** a vazão em h = 1, 7 e 30 dias. Ele usa a mesma base, os mesmos dias escondidos, os mesmos blocos e as mesmas métricas dos Modelos 1 e 2 (`src/evaluation.py`, `src/forecast.py`).

- **Execução oficial** (usada na comparação entre os modelos): `20261126_180720`, com busca Bayesiana de hiperparâmetros (notebook `16b`).
- **Execução de referência**: `20261126_145621`, com hiperparâmetros fixos (notebook `16`). Serve para medir o efeito da busca.

Este arquivo descreve o código atual. O documento `references/Modelo 3, Bayesian GPLVM/latex/modelo3_gplvm.tex` descreve a primeira versão (janela de 7 dias, sem janelas centradas nem ancoradas) e não foi atualizado.

---

## Sumário

1. [Como rodar](#1-como-rodar)
2. [Ideia do modelo](#2-ideia-do-modelo)
3. [Modelo gerador e kernel](#3-modelo-gerador-e-kernel)
4. [Inferência: Etapa A e Etapa B](#4-inferência-etapa-a-e-etapa-b)
5. [As três tarefas](#5-as-três-tarefas)
6. [Hiperparâmetros e busca Bayesiana](#6-hiperparâmetros-e-busca-bayesiana)
7. [Calibração conformal e limiares](#7-calibração-conformal-e-limiares)
8. [Protocolo: o que cada etapa pode ler](#8-protocolo-o-que-cada-etapa-pode-ler)
9. [Código](#9-código)
10. [Notebooks](#10-notebooks)
11. [Resultados salvos](#11-resultados-salvos)
12. [Principais resultados no teste](#12-principais-resultados-no-teste)
13. [Limitações conhecidas](#13-limitações-conhecidas)
14. [Referências](#14-referências)

---

## 1. Como rodar

### Ambiente

Testado com Python 3.12.16, torch 2.15.0 (CPU), gpytorch 1.15.2, botorch 0.18.1, pandas 3.1.0 e numpy 2.5.4 (as versões de cada execução ficam gravadas no seu `manifesto.json`). As bibliotecas estão no `requirements.txt` da raiz. Não é preciso GPU: o código foi feito para uma CPU de 2 núcleos e 4 GB de RAM.

### Dados de entrada

O modelo lê só a base comum, que já está no repositório:

- `data/exports/serie_2010_2025_200est.parquet`: a `serie` (uma linha por estação e dia), gerada no `notebooks/02_serie_modelos.ipynb`;
- `data/exports/serie_2010_2025_200est_stats.csv`: média e desvio do treino de cada estação, para voltar à escala de vazão.

Não é preciso rodar o `06_entradas_modelo3_gplvm.ipynb`: o Modelo 3 monta as janelas sozinho a partir da `serie`.

### Pelo notebook

Abra `notebooks/16_modelo3_gplvm_3_200est.ipynb` (sem busca) ou `notebooks/16b_modelo3_gplvm_3_otimizado.ipynb` (com busca) e ajuste a célula de configuração:

| Variável | O que faz |
|---|---|
| `PERFIL` | Orçamento de computação: `"fumaca"` (minutos, só confere que tudo roda; os números não valem), `"rapido"` (cerca de 40 min, sem escore do dia) ou `"completo"` (o que é reportado). |
| `OTIMIZAR` | `False`: hiperparâmetros fixos. `True`: busca Bayesiana antes do ajuste. |
| `EXECUCAO` | `None` cria uma execução nova. Um id (por exemplo `"20261126_180720"`) **continua ou relê** uma execução salva. |
| `N_ESTACOES` | `None` usa as 200 estações; um número usa as primeiras por `sensor_id` (só para testes). |
| `ESTACAO` | Estação mostrada nas figuras. `None` aplica a regra fixada antes de rodar: pelo menos 20 dias rotulados e 80% de dias visíveis no teste; entre essas, a com mais rótulos (`USGS-11224000`). |

Com `EXECUCAO` apontando para uma execução salva, o notebook **não treina de novo**: cada etapa lê o seu arquivo na pasta da execução. Só a calibração e as métricas são recalculadas, e dão os mesmos valores.

### Pelo terminal

Mais leve que o Jupyter, e não para se o editor for fechado. Rode da raiz do projeto, com o ambiente ativado:

```bash
python -m src.gplvm3 --perfil completo              # hiperparâmetros fixos
python -m src.gplvm3 --perfil completo --otimizar   # com busca Bayesiana
python -m src.gplvm3 --perfil completo --execucao 20261126_180720   # continua uma execução
python -m src.gplvm3 --perfil fumaca --estacoes 10  # teste rápido com 10 estações
```

Depois, o notebook só lê os resultados, com o mesmo `EXECUCAO`.

### Tempo e memória

Tempos medidos num notebook de 2 núcleos e 3,7 GB de RAM, com as 200 estações e o perfil `completo`:

| Etapa | Sem busca (W = 14) | Com busca (W = 30) |
|---|---|---|
| Busca Bayesiana (8 tentativas) | — | cerca de 1 h 15 min (de 1,5 a 18 min por tentativa) |
| Etapa A (3 000 passos) | 3 min | 16 min |
| Execução inteira | cerca de 1 h | algumas horas, por causa do escore do dia com W = 30 |

Cada etapa grava o seu resultado assim que termina. Se o kernel cair, rode de novo com o mesmo `EXECUCAO`: a execução continua da etapa em que parou. Não rode o modelo enquanto outro notebook pesado estiver aberto.

---

## 2. Ideia do modelo

O modelo não descreve a série dia a dia. Ele aprende as formas típicas de um trecho de **W dias consecutivos** (uma *janela*) e resume cada janela num **código** de Q números. Um **decodificador** formado por GPs leva o código de volta aos W valores da janela.

As três tarefas usam a mesma operação: inferir o código de uma janela a partir dos seus dias visíveis e decodificar os dias que se quer prever. O que muda entre as tarefas é **qual janela é montada** em torno do dia de interesse:

| Tarefa | Janela | Saída |
|---|---|---|
| Reconstrução | centrada no dia a prever | média, intervalo de 95% e log p do dia |
| Escore da janela | blocos de W dias sem sobreposição | −L_n / dias visíveis, igual para os dias da janela |
| Escore do dia | centrada no dia, com o próprio dia retirado | −log p do dia |
| Previsão, h < W | termina em origem + h; dias depois da origem mascarados | valor na última posição |
| Previsão, h ≥ W | termina na origem; código levado adiante pela dinâmica | valor na posição do dia alvo |

Há **um só modelo para as 200 estações**: as janelas de todas são empilhadas e compartilham o decodificador. A diferença entre estações e épocas fica no código de cada janela.

---

## 3. Modelo gerador e kernel

A série de cada estação está na escala `y` da base comum: `y = (log(1 + Q) − média do treino) / desvio do treino`, por estação. Cada janela n é o vetor `y_n = (y_n1, …, y_nW)`, com a máscara `m_nd = 1` se o dia tem valor visível e 0 se está escondido ou sem medição.

```
x_n  ~ N(0, I_Q)                         código da janela n
f_d  ~ GP(c_d, k)                        um GP por posição d = 1..W da janela
τ_nd ~ Gama(ν/2, ν/2)                    precisão de cada célula
y_nd | x_n, τ_nd ~ N(f_d(x_n), σ²/τ_nd)  integrando τ: Student-t com ν graus de liberdade
```

### O kernel

- **Tipo:** RBF com determinação automática de relevância (ARD) sobre os códigos:
  `k(x, x') = s² · exp(−½ Σ_q (x_q − x'_q)² / ℓ_q²)`.
- **Compartilhado:** é o mesmo kernel para as W posições da janela. O que muda por posição é a média constante `c_d` e os valores de indução.
- **Hiperparâmetros aprendidos:** a amplitude `s²` e uma escala `ℓ_q` por dimensão latente. Uma escala grande indica uma dimensão que o decodificador quase não usa; assim o modelo ajusta a dimensão efetiva do código.
- **GP esparso:** cada `f_d` tem M pontos de indução, com os locais aprendidos no treino e iniciados por sorteio entre os códigos iniciais.
- **Otimização:** kernel, médias, pontos de indução, `q(u)` e σ² são ajustados **junto com os códigos desde a primeira iteração** do treino (`model.py`, `fit`).
- **Sem aquecimento:** uma prática comum no GPLVM é congelar o kernel e o ruído nas primeiras centenas de iterações, para os códigos se organizarem antes; isso evita que o ruído cresça e explique os dados sozinho, ou que uma escala ARD cresça e desligue uma dimensão cedo demais. **Este código não faz isso.** A estabilidade vem da inicialização (códigos pela PCA das janelas, pontos de indução sorteados entre esses códigos, σ² inicial = 0,1) e do limite de 100 na norma do gradiente. Nas duas execuções o ajuste não divergiu: o ruído caiu de 0,1 para 0,017 e 0,0086, e todas as escalas ARD ficaram entre 4,6 e 6,6.
- **Não confundir** com o início da busca Bayesiana (seção 6.1): lá, as 4 primeiras **tentativas** são pontos Sobol, e só depois a otimização propõe candidatos. Isso acontece entre treinos, não dentro de um.

Valores aprendidos (`modelo.pt` de cada execução):

| | Sem busca (145621) | Com busca (180720) |
|---|---|---|
| Q, M, W, ν | 3, 96, 14, 5 | 5, 128, 30, 3 |
| Escalas ARD ℓ_q | 4,6 / 5,1 / 5,4 | 6,0 / 5,9 / 6,3 / 6,6 / 6,3 |
| Amplitude s² | 0,49 | 0,36 |
| Ruído σ² (início 0,1) | 0,017 | 0,0086 |

Nenhuma escala foi para o infinito nem para perto de zero: todas as dimensões ficaram em uso.

### Por que Student-t

A vazão tem caudas muito mais pesadas que a Gaussiana (tabela de caudas no notebook 19). Com ruído gaussiano, um único dia de cheia deslocaria o decodificador inteiro; com Student-t, um dia extremo pesa menos no ajuste. Dado `q(f)`, a distribuição ótima de cada precisão `q(τ_nd)` tem forma fechada, e o código a calcula diretamente, sem gradiente (`model.py`, `student_t_terms`).

---

## 4. Inferência: Etapa A e Etapa B

### 4.1 O ELBO

**Por que é preciso.** O que se quer é a posteriori `p(x, u, τ | y)`: quais códigos, decodificador e precisões explicam os dados. Com os códigos como entrada dos GPs e ruído Student-t, essa posteriori não tem forma fechada. A saída é a inferência variacional: escolhe-se uma família de distribuições simples `q` e procura-se, dentro dela, a mais próxima da posteriori verdadeira. Aqui,

```
q = Π_n N(x_n | μ_n, diag(s_n²)) · Π_d q(u_d) · Π_{n,d} q(τ_nd)
```

ou seja, uma normal com covariância diagonal para o código de cada janela, uma normal para os valores de indução de cada posição e uma gama para a precisão de cada célula.

**O que ele é.** O ELBO (*evidence lower bound*) é um limite inferior do log da evidência, `log p(y)`:

```
ELBO = log p(y) − KL(q || posteriori verdadeira)  ≤  log p(y)
```

Como o KL é sempre ≥ 0, maximizar o ELBO faz duas coisas ao mesmo tempo: aumenta o quanto o modelo explica os dados e aproxima `q` da posteriori verdadeira. Ele é calculado sem conhecer a posteriori.

**Os termos.** O ELBO de cada janela n é

```
L_n = Σ_d m_nd ( E_q[log p(y_nd | f_d(x_n), τ_nd)] − KL(q(τ_nd) || p(τ_nd)) ) − KL(q(x_n) || p(x_n))
```

| Termo | Quantos | O que mede |
|---|---|---|
| `E_q[log p(y_nd \| f_d(x_n), τ_nd)]` | um por dia visível | O quanto o código e o decodificador explicam o valor observado. É o termo de ajuste aos dados. |
| `KL(q(τ_nd) \|\| p(τ_nd))` | um por dia visível | O custo de a precisão da célula se afastar da sua priori Gama(ν/2, ν/2). É por aqui que um dia extremo recebe precisão baixa e pesa menos. |
| `KL(q(x_n) \|\| N(0, I))` | um por janela | O custo de o código se afastar da priori normal padrão. Impede que os códigos se espalhem sem limite. |
| `KL(q(u_d) \|\| p(u_d))` | um por posição, somado uma vez para todo o treino | O custo de o decodificador se afastar da priori do GP. Controla a complexidade do decodificador. |

A máscara `m_nd` retira da soma os dias sem valor visível: eles não entram em nenhum termo.

**Como é calculado.**
- **Forma fechada:** o valor esperado sobre `f_d` e `τ_nd`, dado o código. Para cada célula, a `q(τ_nd)` ótima é `Gama((ν+1)/2, ν/2 + E[(y − f)²]/(2σ²))`, calculada direto, sem gradiente.
- **Monte Carlo:** o valor esperado sobre o código `x_n`, com sorteios reparametrizados de `q(x_n)` (1 por passo no treino; 16 no escore da janela). No Bayesian GPLVM original, esse valor esperado tem forma fechada pelas estatísticas Ψ; com ruído Student-t, elas deixam de existir.

**Onde ele é usado.**
1. **Treino (Etapa A):** é o objetivo maximizado, em relação a todos os parâmetros (seção 4.2).
2. **Janelas novas (Etapa B):** é o mesmo `L_n`, maximizado só em relação ao código da janela nova.
3. **Escore da janela:** `−L_n / (dias visíveis)`. Um ELBO baixo indica uma janela que o modelo acha pouco plausível (seção 5.2).
4. **Acompanhamento do treino:** o `log.txt` mostra o −ELBO dividido pelo número de dias visíveis, a cada 500 passos. A divisão deixa o número na escala de um dia, comparável ao longo do treino. No fim dos 3 000 passos, o ELBO por dia visível foi −0,132 sem busca e +0,109 com busca, e variou menos de 0,006 nos últimos 500 passos: o ajuste convergiu. Um ELBO positivo não é erro: a densidade de uma variável contínua pode passar de 1, e então o seu log é positivo.

**Por que o ELBO não escolhe os hiperparâmetros.** W e ν mudam o próprio modelo e o conjunto de janelas de treino, e o ELBO é medido no treino. Os ELBOs de duas configurações, portanto, não são comparáveis entre si. Por isso a escolha usa a NLPD na validação (seção 6).

### 4.2 Etapas de ajuste

**Etapa A, treino** (`model.py`, `fit`)
- Usa só as janelas do bloco `treino`; janelas com mais de 50% de dias sem valor são descartadas.
- Maximiza `(N/B) Σ_{n no lote} L_n − Σ_d KL(q(u_d) || p(u_d))`, com lotes de B = 1 024 janelas e 3 000 passos de Adam (taxa 0,02 para o decodificador e o ruído, 0,05 para os códigos).
- Os códigos começam pela PCA das janelas. Só nessa inicialização os dias sem valor recebem a média da sua posição.
- No fim, tudo é congelado e salvo em `modelo.pt`.

**Etapa B, janelas novas** (`inference.py`)
- Com o decodificador congelado, só o código `q(x_*)` de cada janela nova é otimizado (200 passos), com os dias visíveis daquela janela.
- O ponto de partida é o código da janela de treino mais parecida, entre uma amostra de 8 192, comparando os dias visíveis em comum.
- As janelas novas são independentes dado o decodificador, então são processadas em lotes de 4 096.

**Distribuição preditiva**
- Para a posição d: `x^(j) ~ q(x_*)`, `f^(j) ~ q(f_d(x^(j)))`, `y^(j) = f^(j) + σ ε^(j)`, com ε de uma Student-t padrão; J = 100 sorteios.
- A média e os quantis de 2,5% e 97,5% dão a previsão e o intervalo de 95%.
- `log p(y_t) ≈ log (1/J) Σ_j St(y_t | f^(j), σ², ν)`. O valor verdadeiro só é lido depois da inferência.

---

## 5. As três tarefas

### 5.1 Reconstrução (imputação)

Cada dia sem valor visível, escondido para avaliação ou realmente faltante, fica na **posição central** de uma janela de W dias dentro do mesmo bloco (`reconstruction.py`, `impute`). O código é inferido com os dias visíveis **dos dois lados**, e o dia é previsto na sua posição. A NLPD da reconstrução é a média de −log p nos dias escondidos.

O valor do dia escondido nunca entra no modelo: na base comum, todo dia escondido tem `visivel = 0` (`src/model_data.py`), e o modelo só recebe os valores com máscara 1 (`data.py`). Usar os vizinhos posteriores é próprio da tarefa de preencher um dia no meio da série; o Modelo 2 (RGP-t) usa só o passado, e essa diferença deve ser lembrada ao comparar os dois.

### 5.2 Detecção de anomalias

Dois escores, cada um com o seu limiar:

- **Escore da janela**, o previsto no protocolo: `e_n = −L_n / (número de dias visíveis da janela)`, em blocos de W dias sem sobreposição. Todos os dias da janela recebem o mesmo valor. A divisão impede que uma janela com muitos faltantes pareça normal só por ter menos termos.
- **Escore do dia**, adaptação nossa e **o escore que representa o Modelo 3 na comparação**: `e_t = −log p(y_t | demais dias visíveis da janela centrada em t)`. Para cada dia visível de validação, calibração e teste: monta-se a janela centrada no dia, retira-se o próprio dia, infere-se o código em 80 passos e mede-se −log p do valor verdadeiro com J = 32 sorteios.

O escore do dia foi escolhido antes de olhar os resultados, porque os rótulos do USGS são por dia, porque na janela um dia atípico pesa só 1/W do escore, e porque os Modelos 1 e 2 também dão um escore por dia.

**Limiar:** o quantil 99% dos escores dos dias visíveis da calibração, um para cada escore. Por construção, cerca de 1% dos dias gera alerta. Os rótulos do USGS (`anomalia`) não entram no ajuste, nos escores nem nos limiares; servem só para avaliar.

**Picos sintéticos:** para ter rótulos exatos, soma-se +3 ou +5 (na escala `y`) a um dia de metade das janelas limpas do teste e mede-se a AUC contra a outra metade (`evaluation.py`, `synthetic_peaks`).

### 5.3 Previsão

Numa origem `o`, o modelo lê só os dias visíveis até `o` e prevê o dia `o + h` (`forecasting.py`). As origens são as da tarefa comum: a cada 30 dias, em validação, calibração e teste.

- **h < W, janela ancorada:** a janela vai de `o + h − W + 1` a `o + h`; os dias depois de `o` são mascarados, o código é inferido com os dias até `o`, e o dia `o + h` é decodificado na última posição. Não é preciso nenhuma dinâmica.
- **h ≥ W, dinâmica dos códigos:** o código da janela que termina em `o` é levado `⌈h/W⌉` janelas à frente por

  ```
  x_{k+1} = A x_k + B s_{k+1} + c + η,   η ~ N(0, Σ)
  ```

  em que `s` é o seno e o cosseno do dia do ano no primeiro dia da janela seguinte. A, B, c e Σ vêm de mínimos quadrados sobre pares de janelas de treino consecutivas da mesma estação, com os códigos da Etapa A. O código propagado é decodificado na posição `((h − 1) mod W) + 1`. Na previsão, a incerteza entra pelos 100 códigos sorteados na origem e pelo ruído η de cada passo.

Com W = 30 (execução oficial), h = 1 e 7 usam a janela ancorada, e h = 30 usa um passo da dinâmica. Com W = 14, h = 30 usa três passos. O R² da dinâmica por dimensão latente fica em `dinamica.json` (oficial: 0,72 / 0,14 / 0,02 / 0,01 / 0,02).

As linhas de base, persistência e climatologia, são calculadas junto, com as mesmas origens e a mesma calibração.

---

## 6. Hiperparâmetros e busca Bayesiana

Q, M, W e ν não são ajustados por gradiente. Com `OTIMIZAR = True`, eles são escolhidos **só na validação** (`search.py`):

- **Grade de candidatos:** Q ∈ {2, 3, 5}, M ∈ {32, 64, 128}, W ∈ {7, 14, 30}, ν ∈ {3, 5, 10, 20}: 108 combinações.
- **Dois objetivos**, ambos minimizados, cada um vindo de uma tarefa:
  - **NLPD, só da reconstrução:** a média de −log p nos dias escondidos da validação, cada um previsto pela sua janela centrada. A previsão não entra nessa NLPD.
  - ***Interval score*, só da previsão:** a média do *interval score* da previsão nas origens da validação, nos três horizontes (h = 1, 7 e 30).

  A detecção não entra em nenhum dos dois: os rótulos do USGS nunca são usados para escolher hiperparâmetros.
- **Orçamento:** 8 tentativas. Uma **tentativa** é uma configuração (Q, M, W, ν) treinada do zero, com 1 500 passos, e avaliada na validação com orçamentos de inferência menores que os da execução final. Não confundir com **iteração**, que é um passo do otimizador dentro de um treino.
- As tentativas são executadas uma por vez e gravadas em `busca.csv` assim que terminam; uma busca interrompida continua de onde parou.

### 6.1 Como a busca funciona, passo a passo

Treinar todas as 108 combinações custaria 108 treinos. A busca Bayesiana treina só 8 e usa os resultados já obtidos para escolher a próxima combinação a testar (`search.py`, `bayesian_search`).

**Passo 0: pôr os candidatos na mesma escala.** Cada hiperparâmetro é levado para o intervalo [0, 1] pelo mínimo e pelo máximo da grade (por exemplo, W = 7 vira 0, W = 30 vira 1). Cada candidato vira um ponto de um cubo de 4 dimensões, e as distâncias entre candidatos passam a ser comparáveis.

**Passo 1: tentativas 1 a 4, pontos Sobol.** Antes de existir qualquer resultado, não há como saber onde procurar. Então as 4 primeiras tentativas são espalhadas pelo cubo com uma **sequência de Sobol**: uma sequência de pontos construída para cobrir o espaço de forma uniforme mesmo com poucos pontos. Com sorteios aleatórios comuns, 4 pontos podem cair todos perto uns dos outros; com Sobol, isso não acontece. A sequência é embaralhada com semente fixa (`seed = 42`), então a busca é reproduzível. Cada ponto Sobol é trocado pelo candidato da grade mais próximo que ainda não foi testado.

**Passo 2: tentativas 5 a 8, propostas pela otimização.** Daqui em diante, antes de cada tentativa:

1. **Os dois objetivos são postos na mesma escala.** Para cada objetivo, o resultado de cada tentativa vira um valor entre −1 (a pior até agora) e 0 (a melhor até agora). Assim, uma diferença em NLPD e uma diferença em *interval score* pesam igual.
2. **Dois GPs substitutos são ajustados**, um por objetivo, com todas as tentativas já feitas: o GP da NLPD prevê, para qualquer candidato não testado, qual NLPD ele teria, com uma incerteza; o outro faz o mesmo para o *interval score*. Esses GPs (`SingleTaskGP` do BoTorch, com o kernel padrão da biblioteca) são diferentes do decodificador do modelo e só servem à busca. Eles são ajustados de novo a cada tentativa, pela verossimilhança marginal.
3. **A função de aquisição qLogNEHVI dá uma nota a cada candidato não testado**, e o de maior nota é o próximo a treinar:
   - **Fronteira de Pareto:** entre as tentativas já feitas, as que não perdem para nenhuma outra nos dois objetivos ao mesmo tempo.
   - **Hipervolume:** a área do plano (NLPD × *interval score*) coberta por essa fronteira, medida a partir de um ponto de referência um pouco pior que a pior tentativa. Quanto maior, melhor a fronteira como um todo.
   - **EHVI (*Expected Hypervolume Improvement*):** quanto, em média, o hipervolume cresceria se esse candidato fosse treinado, levando em conta a incerteza dos dois GPs substitutos (estimado com 64 sorteios quase aleatórios).
   - **N (*Noisy*)** indica que os objetivos observados são tratados como medidas com ruído; **q** indica que a função aceita propor vários candidatos de uma vez (aqui, um por vez); **Log** é uma versão em logaritmo que evita que a nota fique numericamente zero quando a melhora esperada é pequena (Ament et al., 2023).

   Na prática, a nota é alta para um candidato que os GPs preveem como bom em pelo menos um objetivo, ou cuja previsão ainda é muito incerta. A grade é finita, então todos os candidatos restantes recebem nota e o de maior nota é escolhido.

**Passo 3: escolher a vencedora entre as 8.** Separado da busca, e explicado a seguir.

### 6.2 Dois objetivos na busca, um critério na escolha

A busca e a escolha usam os dois objetivos de formas diferentes:

- **Na busca (qual testar a seguir):** os dois objetivos contam igual. A qLogNEHVI procura de propósito configurações boas em reconstrução, em previsão ou nas duas, para que a fronteira de Pareto fique bem explorada.
- **Na escolha (qual usar):** vale a regra do grupo, a mesma dos três modelos e fixada antes de rodar. Vence a menor NLPD (reconstrução); tentativas a menos de 2% dela empatam, e o empate é decidido pelo menor *interval score* (previsão). Ou seja, a **reconstrução decide**, e a previsão só desempata.

A regra dá prioridade à reconstrução porque o protocolo do grupo define a NLPD dos dias escondidos como o objetivo da otimização, e porque um único conjunto de hiperparâmetros precisa servir às três tarefas. Fixar a regra antes de rodar impede escolher a configuração depois de ver qual deu o melhor resultado em cada tarefa.

Resultado da busca oficial:

| # | Q | M | W | ν | NLPD | IS | Origem |
|---|---|---|---|---|---|---|---|
| 1 | 5 | 32 | 30 | 10 | −0,367 | 4,68 | Sobol |
| 2 | 3 | 128 | 7 | 10 | −0,199 | 3,68 | Sobol |
| 3 | 3 | 64 | 30 | 5 | −0,340 | 5,07 | Sobol |
| 4 | 5 | 64 | 14 | 20 | −0,314 | 4,08 | Sobol |
| 5 | 5 | 32 | 7 | 5 | −0,255 | 3,83 | qLogNEHVI |
| **6** | **5** | **128** | **30** | **3** | **−0,609** | **4,97** | **qLogNEHVI (escolhida)** |
| 7 | 5 | 128 | 7 | 20 | −0,142 | 3,60 | qLogNEHVI |
| 8 | 2 | 128 | 30 | 3 | −0,205 | 5,43 | qLogNEHVI |

Como ler a tabela:

- **Fronteira de Pareto:** as tentativas 1, 2, 4, 5, 6 e 7. As tentativas 3 e 8 perdem para a 1 nos dois objetivos.
- **O que a aquisição fez:** depois dos 4 pontos Sobol, ela alternou entre as duas pontas da fronteira. Propôs a 5 e a 7 (W = 7, os melhores *interval scores*, 3,83 e 3,60) e a 6 e a 8 (W = 30 com ν = 3, as melhores NLPD da busca). A vencedora, a 6, veio da aquisição, e não dos pontos Sobol.
- **O que a regra escolheu:** a tentativa 6 tem NLPD de −0,609; a margem de 2% aceitaria até −0,597. A segunda melhor foi a 1, com −0,367, longe da margem. O desempate não foi usado, e a escolha foi decidida **só pela reconstrução**.
- **O conflito:** as tentativas com W = 7 tiveram previsão melhor na validação, mas reconstrução bem pior (NLPD entre −0,14 e −0,26). Por isso a configuração escolhida é boa na reconstrução e mais fraca na previsão de curto prazo (seção 13). Mesmo assim, o modelo final venceu a persistência na validação em h = 7 (RMSE 0,548 contra 0,596) e em h = 30 (0,853 contra 0,967), e perdeu em h = 1 (0,449 contra 0,344).

O `busca.csv` também guarda o RMSE de cada tentativa por horizonte (`rmse_h1`, `rmse_h7`, `rmse_h30`) e marca a fronteira (`pareto`), os empates (`empate_nlpd`) e a escolhida (`escolhido`).

Com `OTIMIZAR = False`, os hiperparâmetros são os de `FitConfig` (Q = 3, M = 96, W = 14, ν = 5), vindos da melhor NLPD de validação de uma busca anterior.

---

## 7. Calibração conformal e limiares

Os intervalos crus do modelo saem estreitos demais. Na calibração, um fator multiplica a meia-largura dos intervalos para que 95% dos valores caiam dentro (`evaluation.py`, `calibrate`):

- um fator para a reconstrução, calculado nos dias escondidos da calibração;
- um fator para cada horizonte de previsão, do modelo e de cada linha de base.

A NLPD é calculada na densidade original, antes do fator. Os fatores e os limiares ficam congelados em `calibracao.json` e são aplicados sem mudança ao teste.

| Fator | Sem busca | Com busca |
|---|---|---|
| Reconstrução | 1,26 | 1,66 |
| Previsão h = 1 / 7 / 30 | 1,78 / 3,56 / 1,25 | 2,38 / 4,45 / 1,42 |

---

## 8. Protocolo: o que cada etapa pode ler

| Etapa | Pode ler | Grava |
|---|---|---|
| Hiperparâmetros | validação (dias escondidos e origens de previsão) | `hiperparametros.json`, `busca.csv` |
| Ajuste (Etapa A) | só janelas de treino | `modelo.pt` |
| Reconstrução e escores | dias visíveis de cada janela; o valor escondido só depois da inferência, para log p | `reconstrucao_*.parquet`, `imputacao.parquet`, `escore_dia.parquet`, `saida_bruta.parquet` |
| Previsão | dias visíveis até cada origem | `forecast_bruto.parquet`, `dinamica.json` |
| Calibração | só as saídas da calibração | `calibracao.json`, `resultados.parquet`, `forecast.parquet` |
| Teste | mede uma vez; nada é ajustado | `teste_*.csv` |

Os rótulos (`anomalia`, `qualificador`, `aprovacao`) nunca chegam ao modelo. Eles só são lidos para medir (`evaluation.py`), para escolher a estação mostrada em detalhe (regra fixada antes de rodar) e para colorir as figuras do espaço latente.

---

## 9. Código

Tudo em `src/gplvm3/`. Não depende dos notebooks nem das versões antigas.

| Arquivo | Conteúdo |
|---|---|
| `config.py` | Todas as configurações (`FitConfig`, `InferenceConfig`, `SearchConfig`, `RunConfig`) e os perfis `fumaca`, `rapido` e `completo`. |
| `data.py` | Grade estação × dia a partir da `serie` e os três tipos de janela (bloco, centrada, ancorada), guardados como índices para não copiar os dados. |
| `model.py` | Decodificador GP esparso, termos Student-t, ELBO, Etapa A (`fit`), salvar e carregar o modelo. |
| `inference.py` | Etapa B: códigos de janelas novas e sorteios da distribuição preditiva, em lotes. |
| `reconstruction.py` | Reconstrução por bloco com escore da janela, imputação por janela centrada e escore do dia. |
| `forecasting.py` | Janela ancorada (h < W) e dinâmica linear dos códigos (h ≥ W). |
| `search.py` | Busca Bayesiana multiobjetivo e a regra de escolha do grupo. |
| `evaluation.py` | Calibração, limiares, relatório do teste, métricas por estação, picos sintéticos e diagnósticos. Usa as métricas de `src/evaluation.py`. |
| `latent.py` | Tabelas do espaço latente: códigos do treino e de uma estação. |
| `plots.py` | Figuras de uma execução. |
| `runs.py` | Pasta de cada execução: grava cada etapa e permite continuar. |
| `pipeline.py` | As etapas em ordem, usadas pelo notebook e pelo terminal. |
| `__main__.py` | Linha de comando (`python -m src.gplvm3`). |
| `improvements.py` | Melhorias estudadas depois da execução oficial (limiar por estação, correção de nível, sazonalidade por estação). Grava em outra pasta e **não entra no artigo**. |

---

## 10. Notebooks

| Notebook | O que faz | Grava em |
|---|---|---|
| `17_analise_exploratoria_dados.ipynb` | Análise exploratória da `serie`, ligada às decisões do modelo: faltantes e tamanho da janela, caudas e Student-t, sazonalidade, autocorrelação e persistência, estações fora da faixa do treino, rótulos do USGS, estações vizinhas. | `data/exports/serie_2010_2025_200est/analise_exploratoria/` |
| `16_modelo3_gplvm_3_200est.ipynb` | Execução com hiperparâmetros fixos: ajuste, reconstrução, escores, previsão, calibração, teste, picos sintéticos, uma estação em detalhe, espaço latente e métricas por estação. | `modelo3_gplvm_3/20261126_145621/` |
| `16b_modelo3_gplvm_3_otimizado.ipynb` | O mesmo, com a busca Bayesiana antes do ajuste. **Execução oficial.** | `modelo3_gplvm_3/20261126_180720/` |
| `19_figuras_artigo.ipynb` | Figuras e tabelas do artigo, no formato ICML: séries por estado, grade das 200 estações, quadro das estações e as tabelas de autocorrelação, caudas, picos e dias escondidos. Usa `src/article_figures.py` e `src/article_eda.py`. | `data/exports/serie_2010_2025_200est/figuras_artigo/` |

Os notebooks 09 a 15 eram versões anteriores do Modelo 3 (janelas fixas de 7 dias, depois 30 estações). Os resultados delas motivaram as janelas centradas e ancoradas desta versão. Elas não estão no repositório.

---

## 11. Resultados salvos

Cada execução fica em `data/exports/serie_2010_2025_200est/modelo3_gplvm_3/<execucao>/`:

| Arquivo | Conteúdo |
|---|---|
| `manifesto.json` | Configuração completa, estações e versões das bibliotecas. |
| `log.txt` | Registro de cada etapa, com horários. |
| `hiperparametros.json` | Q, M, W, ν e a origem (fixos ou busca). |
| `busca.csv` | Só com busca: cada tentativa, os dois objetivos e a escolhida. |
| `modelo.pt` | Modelo treinado (decodificador, ruído, códigos de treino) e a curva do ELBO. |
| `resultados.parquet` | **Saída final** de reconstrução e detecção, uma linha por estação e dia: `media`, `q025`, `q975`, `logp`, `escore`, `escore_dia`, `alerta`, `alerta_dia`, já com a calibração. |
| `forecast.parquet` | **Saída final** da previsão: uma linha por estação, origem e horizonte, já calibrada. |
| `calibracao.json` | Limiares dos dois escores e fatores conformais. |
| `dinamica.json` | A, B, c, Σ da dinâmica dos códigos e o R² por dimensão. |
| `teste_reconstrucao.csv`, `teste_deteccao.csv`, `teste_deteccao_grupos.csv`, `teste_forecast.csv`, `teste_cobertura.csv` | Métricas do teste. |
| `teste_por_estacao.csv` | Métricas do teste por estação, com o ganho sobre a persistência. |
| `teste_curva_limiar.csv` | Só na oficial: precisão e revocação em outros cortes de limiar. |
| `picos_sinteticos.csv` | AUC dos dois escores para picos de +3 e +5. |
| `latente_treino.parquet`, `latente_USGS-11224000.parquet` | Códigos para as figuras do espaço latente. |
| `reconstrucao_*.parquet`, `imputacao.parquet`, `escore_dia.parquet`, `saida_bruta.parquet`, `forecast_bruto.parquet` | Saídas intermediárias, antes da calibração. Permitem reler a execução sem recalcular. |
| `figuras/` | Curva de ajuste, estação em detalhe, espaço latente, RMSE por horizonte, escore por faixa de vazão. |

---

## 12. Principais resultados no teste

Escala `y`, 200 estações, execução oficial (com busca) e, entre parênteses, a de referência (sem busca).

**Reconstrução** (16 305 dias escondidos)

| RMSE | MAE | NLPD | Cobertura 95% | Interval score | RMSE mediano por estação |
|---|---|---|---|---|---|
| 0,651 (0,642) | 0,142 (0,134) | −0,540 (−0,436) | 95,6% (95,3%) | 2,81 (2,61) | 0,158 (0,152) |

**Detecção** (552 dias rotulados)

| | AUC contra os rótulos do USGS | Acertos | AUC, pico de +3 em um dia |
|---|---|---|---|
| Escore do dia | 0,468 (0,450) | 8 (6) | 0,991 (0,997) |
| Escore da janela | 0,428 (0,405) | 0 (0) | 0,673 (0,862) |

**Previsão**

| | h = 1 | h = 7 | h = 30 |
|---|---|---|---|
| RMSE do modelo | 0,754 (0,732) | 0,869 (0,881) | 0,978 (0,975) |
| RMSE da persistência | 0,288 | 0,571 | 0,939 |
| Estações em que o modelo vence a persistência (de 197) | 5 (14) | 99 (92) | 165 (165) |

O que esses números mostram:

- A busca melhorou a NLPD em cerca de 0,10 nos três blocos, inclusive fora da validação; RMSE e MAE ficaram um pouco maiores. O ganho vem da forma da distribuição preditiva (ν = 3), não da média.
- Os dois escores ficam abaixo de 0,5 contra os rótulos do USGS, mas acertam picos sintéticos de um dia (AUC de 0,99 pelo escore do dia). Os 8 acertos são os quatro primeiros dias da cheia da tempestade Hilary (agosto de 2023) em `USGS-10257500` e `USGS-10257501`.
- Na previsão, o modelo perde para a persistência no RMSE agregado, mas vence em h = 30 em 165 das 197 estações. A derrota no agregado vem de poucas estações com erros grandes (seção 13).

---

## 13. Limitações conhecidas

- **Rótulos do USGS:** 70% dos rótulos do teste são de gelo (`ICE`), quase sempre junto de `ESTIMATED`: o USGS trocou o valor medido por uma estimativa suave, em trechos longos (78% em sequências de 7 dias ou mais). O modelo reconstrói esses trechos tão bem quanto um dia normal, por isso eles recebem escore baixo. Inverter o sinal do escore não é uma correção válida.
- **Estações fora da faixa do treino:** algumas estações têm treino quase constante, e um valor comum no teste vira dezenas de desvios (`USGS-11238270` chega a y ≈ 21; no treino, o máximo foi 13,7). Oito estações com |y| > 6 no teste dominam o RMSE agregado de qualquer modelo. O notebook 16 mostra as métricas sem elas como diagnóstico.
- **Um limiar para todas as estações:** os alertas se concentram nas estações fora da faixa (pelo escore da janela, 72% dos alertas caem em 5 estações).
- **Intervalos crus estreitos:** sobretudo na previsão em h = 7 (cobertura crua de 72% e fator conformal de 4,45). O fator conformal corrige a cobertura, mas não a NLPD.
- **Dinâmica simplificada:** a dinâmica dos códigos é linear e ajustada só com as médias dos códigos de treino, sem a sua incerteza; é uma versão em dois passos do VGPDS.
- **Um conjunto de hiperparâmetros para três tarefas:** W = 30 favorece a reconstrução, e janelas menores favorecem a previsão de curto prazo. Com W = 30, o modelo vence a persistência em h = 1 em só 5 estações.
- **Reconstrução com os dois lados:** o Modelo 3 usa dias anteriores e posteriores ao dia escondido, e o Modelo 2 só o passado. Isso deve ser declarado ao comparar a reconstrução dos dois.

---

## 14. Referências

- Lawrence, N. (2005). *Probabilistic Non-linear Principal Component Analysis with Gaussian Process Latent Variable Models.* JMLR 6.
- Titsias, M. e Lawrence, N. (2010). *Bayesian Gaussian Process Latent Variable Model.* AISTATS.
- Lalchand, V., Ravuri, A. e Lawrence, N. (2022). *Generalised GPLVM with Stochastic Variational Inference.* AISTATS.
- Hensman, J., Fusi, N. e Lawrence, N. (2013). *Gaussian Processes for Big Data.* UAI.
- Damianou, A., Titsias, M. e Lawrence, N. (2011). *Variational Gaussian Process Dynamical Systems.* NeurIPS.
- Ament, S., Daulton, S., Eriksson, D., Balandat, M. e Bakshy, E. (2023). *Unexpected Improvements to Expected Improvement for Bayesian Optimization.* NeurIPS.
- Daulton, S., Balandat, M. e Bakshy, E. (2021). *Parallel Bayesian Optimization of Multiple Noisy Objectives with Expected Hypervolume Improvement.* NeurIPS.
- Balandat, M. et al. (2020). *BoTorch: A Framework for Efficient Monte-Carlo Bayesian Optimization.* NeurIPS.
- Vovk, V., Gammerman, A. e Shafer, G. (2005). *Algorithmic Learning in a Random World.* Springer.

Os PDFs de Lawrence, Titsias e Lawrence, Lalchand, Hensman, Damianou e Vovk estão em `references/`.
