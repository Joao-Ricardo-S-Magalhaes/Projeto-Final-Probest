# Relatório do Projeto — Análise Estatística, Máxima Verossimilhança, Inferência Bayesiana e Teste de Hipótese (M-Lab NDT)

**Disciplinas:** COE241 — Estatística e Modelos Probabilísticos / COS868 — Probabilidade e Estatística para Aprendizado de Máquina  
**Período:** Segundo Semestre de 2026  
**Professora:** Rosa Maria Meri Leão  
**Repositório do Código:** [https://github.com/Joao-Ricardo-S-Magalhaes/Projeto-Final-Probest](https://github.com/Joao-Ricardo-S-Magalhaes/Projeto-Final-Probest)

---

# Parte 1 — Análise Estatística, MLE e Inferência Bayesiana

## 1. Introdução

O objetivo deste trabalho é aplicar os fundamentos de Estatística Descritiva, Estimação por Máxima Verossimilhança (MLE) e Inferência Bayesiana com distribuições *a priori* conjugadas a um conjunto de dados real de desempenho de redes Internet, proveniente das medições do sistema **M-Lab NDT** (*Network Diagnostic Test*). Além do ajuste paramétrico e da avaliação preditiva, busca-se interpretar criticamente os resultados à luz da dinâmica física das redes de comunicação.

As análises conduzidas na Parte 1 incluem:
1. Cálculo de estatísticas descritivas (tendência central, dispersão e quantis de cauda) por variável, por cliente e por servidor, acompanhado de gráficos exploratórios (histogramas, *boxplots* e *scatter plots*).
2. Seleção de dois clientes com perfis contrastantes (`client08` e `client13`) para modelagem paramétrica das cinco métricas de rede: *throughput* de download, *throughput* de upload, RTT de download, RTT de upload e fração de perda de pacotes.
3. Estimação pontual dos parâmetros via Máxima Verossimilhança ($\hat{\theta}_{\text{MLE}}$) e diagnóstico visual e quantitativo do ajuste (curvas teóricas sobre histogramas, *QQ-plots* e estatística Kolmogorov–Smirnov).
4. Inferência Bayesiana com *priors* conjugadas (Normal–Normal para RTT, Beta–Binomial para perda de pacotes e Gama–Gama para *throughput*), particionando os dados cronologicamente em **70% treino** e **30% teste** para avaliar a distribuição preditiva posterior frente às observações reais futuras.
5. Comparação sistemática entre estimativas MLE e médias da *posterior* ($\mathbb{E}[\theta \mid \text{dados}]$), avaliando o peso relativo da *prior* e dos dados.

### Hipóteses Iniciais
Antes da inspeção numérica dos dados, formularam-se as seguintes hipóteses físicas sobre o tráfego NDT:
- **H1 (Assimetria positiva e limites de capacidade):** taxas de transferência (*throughput*) são estritamente positivas e frequentemente assimétricas, podendo ser modeladas por distribuições contínuas positivas como a Gama.
- **H2 (Impacto da topologia cliente–servidor):** clientes e servidores geograficamente próximos exibem baixo RTT e alto *throughput*; servidores distantes elevam o RTT em uma ordem de grandeza e reduzem a vazão obtida pelo controle de congestionamento TCP.
- **H3 (Dominância dos dados na *posterior*):** para amostras na casa de centenas de testes por cliente ($n > 400$), *priors* fracamente informativas devem exercer influência mínima sobre a *posterior*, fazendo com que as estimativas bayesianas convirjam para os respectivos MLEs.

---

## 2. Descrição do Dataset

O conjunto de dados original foi fornecido no arquivo `data/ndt_tests_corrigido.csv`, contendo medições de testes NDT realizadas entre **`2025-08-01 00:02:31+00:00`** e **`2025-08-30 23:54:52+00:00`**, abrangendo **13 clientes** (`client01` a `client13`) e **7 servidores** (`server01` a `server07`), num total de **7.087 linhas brutas**.

### Variáveis e Unidades
| Coluna Bruta | Variável Derivada na Análise | Descrição | Unidade |
| :--- | :--- | :--- | :--- |
| `timestamp` | `timestamp` (UTC) | Data e hora da coleta do teste | ISO-8601 UTC |
| `download_throughput_bps` | `download_throughput_mbps` | Vazão de download (`bps / 1e6`) | bps / Mbps |
| `upload_throughput_bps` | `upload_throughput_mbps` | Vazão de upload (`bps / 1e6`) | bps / Mbps |
| `rtt_download_sec` | `rtt_download_sec` | Tempo de ida e volta no download | segundos (s) |
| `rtt_upload_sec` | `rtt_upload_sec` | Tempo de ida e volta no upload | segundos (s) |
| `packet_loss_percent` | `packet_loss_frac` | Fração de perda de pacotes (`%/100`) | `%` / $[0, 1]$ |
| `client`, `server` | `client`, `server` | Identificadores de cliente e servidor | categórico |

### Pré-processamento e Recuperação de Formatação (`src/preprocessing.py`)
Ao inspecionar o arquivo bruto, constatou-se uma corrupção de formatação típica de exportação em localidade PT-BR: números em ponto flutuante IEEE-754 perderam o ponto decimal original e foram reformatados com `.` como separador de milhar (ex.: `8.223.656.799.545.360`, `2.318.619.999.999.990`, `82.259.725.165.313`, `14.544`), enquanto sentinelas (`-1`, `-1.0`), zeros (`0.0`), valores curtos (`0.01`, `0.12`) e três medições de upload (`180262572.8`, `97120375.2`, `719430345.6`) mantiveram ponto decimal padrão.

O pipeline implementado em `src/preprocessing.py` executa as seguintes etapas determinísticas:
1. **Remoção de sentinelas:** quaisquer linhas com `-1`, `-1.0` ou valores vazios nas cinco variáveis numéricas foram descartadas (**7 linhas removidas**, restando **`7.080` medições válidas**).
2. **Decodificação de `packet_loss_percent`:** `"0.0"` é mapeado para `0.0`; demais cadeias têm os pontos removidos e são convertidas por $\text{int}(\text{dígitos}) / 10^{16}$, gerando `packet_loss_frac = packet_loss_percent / 100`.
3. **Decodificação de *throughput* (`download` e `upload`):** floats não corrompidos são lidos diretamente; para os demais, extrai-se a mantissa `0.<dígitos>` e aplica-se escala de $10^{10}$ bps para medições acima de 1 Gbps (`client05` com prefixos `10`/`11` e `client11` com prefixos `13`/`14` quando `packet_loss_percent == "0.0"`) e $10^9$ bps nos demais casos.
4. **Decodificação de RTT (`download` e `upload`):** em um primeiro passo, floats exatos e strings no padrão `XXX.YYY` (`int(dígitos)/1e6`, microssegundos para segundos) estabelecem a mediana de referência de cada par `(cliente, servidor)`; no segundo passo, inteiros sem ponto, strings com $\ge 4$ pontos e valores `XXX.YYY` discrepantes ($>3\times$ da referência) têm sua escala recuperada escolhendo entre $0{,}\text{dígitos} \times 10^k$ ($k \in \{0, -1, -2\}$) o candidato mais próximo em distância logarítmica da mediana de referência do par `(cliente, servidor)`.
5. **Ordenação cronológica e exportação:** os dados limpos são ordenados por `timestamp` e salvos em `data/ndt_tests_limpo.csv`.

As faixas resultantes validam a consistência física da limpeza:
- `download_throughput_mbps`: $[100{,}152,\; 1469{,}245]$ Mbps
- `upload_throughput_mbps`: $[97{,}120,\; 1087{,}904]$ Mbps
- `rtt_download_sec`: $[0{,}00115,\; 0{,}39805]$ s
- `rtt_upload_sec`: $[0{,}00158,\; 0{,}36023]$ s
- `packet_loss_frac`: $[0{,}00000,\; 0{,}07564]$

---

## 3. Análise Exploratória de Dados (EDA)

### 3.1 Estatísticas Descritivas Globais (`outputs/tables/eda_overall.csv`, $n = 7.080$)

| Variável | Média | Mediana | Variância | Desvio Padrão | q10 | q25 | q75 | q90 | q95 | q99 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `download_throughput_mbps` | 679,80 | 791,86 | 86.916,74 | 294,82 | 174,81 | 498,88 | 901,82 | 932,84 | 997,08 | 1397,29 |
| `upload_throughput_mbps` | 563,71 | 588,34 | 78.822,49 | 280,75 | 183,13 | 300,38 | 794,54 | 923,04 | 973,38 | 1085,85 |
| `rtt_download_sec` | 0,03799 | 0,01100 | 0,00365 | 0,06040 | 0,00380 | 0,00800 | 0,01600 | 0,12000 | 0,21807 | 0,23225 |
| `rtt_upload_sec` | 0,03744 | 0,01085 | 0,00373 | 0,06109 | 0,00343 | 0,00492 | 0,01770 | 0,11984 | 0,21983 | 0,23653 |
| `packet_loss_frac` | 0,00443 | 0,00097 | $6{,}29\times 10^{-5}$ | 0,00793 | 0,00000 | $8{,}5\times 10^{-6}$ | 0,00601 | 0,01146 | 0,01813 | 0,03799 |

### Justificativa da Escolha dos Quantis
Em redes de computadores, distribuições de desempenho raramente são simétricas e médias isoladas escondem degradações severas de qualidade de serviço (QoS):
- **Quantis de cauda superior (`q90`, `q95`, `q99`):** fundamentais para **RTT** e **perda de pacotes**. No dataset global, enquanto a mediana de `rtt_download_sec` é de apenas $11{,}0\text{ ms}$, o quantil `q90` sobe para $120{,}0\text{ ms}$ ($10{,}9\times$ maior) e `q99` atinge $232{,}3\text{ ms}$ ($21{,}1\times$ maior). Essa *tail latency* determina a experiência real de aplicações interativas e reflete o impacto de rotas longas ou congestionamento. Da mesma forma, na perda de pacotes, `q99` ($3{,}80\%$) evidencia surtos de descarte ocultos pela mediana ($0{,}097\%$).
- **Quantis de cauda inferior (`q10`, `q25`):** indispensáveis para **throughput**, pois quantificam os piores 10% ou 25% das conexões (ex.: `q10` de download em $174{,}81\text{ Mbps}$, muito abaixo da mediana de $791{,}86\text{ Mbps}$).

### 3.2 Comparação entre Clientes e entre Servidores

Os resultados completos para todos os 13 clientes e 7 servidores encontram-se em `outputs/tables/eda_by_client.csv` e `outputs/tables/eda_by_server.csv`. Abaixo destacam-se os contrastes principais para `download_throughput_mbps` e `rtt_download_sec`:

#### Resumo por Servidor (7 servidores)
| Servidor | $n$ | Download Média (Mbps) | Download Mediana (Mbps) | RTT Download Média (s) | RTT Download Mediana (s) | RTT Download q90 (s) | Perda Média (frac.) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `server01` | 536 | 750,32 | 808,70 | 0,01129 | 0,01100 | 0,01442 | 0,00672 |
| `server02` | 573 | 756,90 | 822,02 | 0,01142 | 0,01100 | 0,01500 | 0,00660 |
| `server03` | 544 | 758,40 | 826,64 | 0,01147 | 0,01100 | 0,01500 | 0,00697 |
| `server04` | 578 | 458,54 | 202,92 | 0,12760 | 0,11836 | 0,22388 | 0,00291 |
| `server05` | 545 | 492,57 | 495,71 | 0,12308 | 0,11895 | 0,22349 | 0,00401 |
| `server06` | 560 | 477,63 | 445,73 | 0,12946 | 0,11885 | 0,22768 | 0,00290 |
| `server07` | 3.744 | 738,14 | 842,30 | 0,00984 | 0,00900 | 0,01500 | 0,00393 |

**Análise entre servidores:** observa-se uma clara divisão em dois grupos estruturais:
1. **Servidores de baixa latência (`server01`, `server02`, `server03`, `server07`):** apresentam RTT mediano entre $9{,}0\text{ ms}$ e $11{,}0\text{ ms}$, baixa dispersão de latência ($\sigma_{\text{RTT}} \approx 2{,}3\text{ a }11{,}8\text{ ms}$) e elevado *throughput* médio de download ($\approx 738\text{ a }758\text{ Mbps}$). O `server07` responde por $52{,}9\%$ de toda a base ($3.744$ testes).
2. **Servidores de alta latência (`server04`, `server05`, `server06`):** apresentam RTT mediano na faixa de $118\text{ a }119\text{ ms}$ (`q90` acima de $223\text{ ms}$) e queda expressiva no *throughput* mediano de download (entre $202{,}9\text{ e }495{,}7\text{ Mbps}$) e upload (entre $191{,}3\text{ e }291{,}1\text{ Mbps}$), coerente com servidores geograficamente distantes sujeitos à limitação da janela TCP pelo produto banda-atraso (*BDP*).

#### Resumo por Cliente (13 clientes)
| Cliente | $n$ | Download Média (Mbps) | Download Mediana (Mbps) | Upload Média (Mbps) | RTT Download Média (s) | RTT Download Mediana (s) | Perda Média (frac.) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `client01` | 476 | 668,86 | 892,95 | 715,79 | 0,03303 | 0,01100 | 0,00248 |
| `client02` | 500 | 665,29 | 826,35 | 570,27 | 0,02972 | 0,00900 | 0,00366 |
| `client03` | 533 | 642,46 | 817,61 | 531,66 | 0,03452 | 0,01000 | 0,00367 |
| `client04` | 457 | 619,00 | 819,31 | 555,15 | 0,03902 | 0,01200 | 0,00272 |
| `client05` | 482 | 888,20 | 995,82 | 935,02 | 0,03593 | 0,01140 | 0,00545 |
| `client06` | 533 | 648,06 | 832,99 | 620,40 | 0,03460 | 0,00900 | 0,00537 |
| `client07` | 539 | 670,97 | 840,37 | 510,29 | 0,03554 | 0,01204 | 0,00258 |
| **`client08`** | **625** | **808,99** | **910,37** | **808,62** | **0,04567** | **0,01082** | **0,00966** |
| `client09` | 498 | 680,82 | 895,22 | 627,31 | 0,03564 | 0,01000 | 0,00280 |
| `client10` | 664 | 468,81 | 413,01 | 383,23 | 0,06588 | 0,01523 | 0,00285 |
| `client11` | 489 | 813,39 | 750,52 | 480,62 | 0,01264 | 0,01296 | 0,00514 |
| `client12` | 640 | 726,99 | 708,61 | 427,20 | 0,06823 | 0,01283 | 0,00036 |
| **`client13`** | **644** | **593,93** | **596,14** | **296,74** | **0,01147** | **0,01192** | **0,00968** |

**Análise entre clientes e justificativa da seleção (`client08` vs `client13`):**  
Clientes como `client05` e `client08` atingem vazões próximas ou superiores a 900 Mbps, enquanto `client10` tem mediana de apenas $413{,}0\text{ Mbps}$ e `client12` apresenta perda quase nula ($0{,}00036$) com forte variação de RTT (`q90` $= 0{,}229\text{ s}$). Para modelagem e comparação aprofundada selecionamos **`client08`** ($n = 625$) e **`client13`** ($n = 644$), pois ambos possuem grande volume amostral e perfis altamente contrastantes:
- **`client08`:** link simétrico de alta capacidade (medianas de $910{,}37\text{ Mbps}$ download e $970{,}43\text{ Mbps}$ upload), porém com alta variância e comportamento multimodal por alternar entre servidores de ~10 ms e servidores de ~120 ms e ~220 ms (média de RTT download $45{,}7\text{ ms}$ vs mediana $10{,}8\text{ ms}$).
- **`client13`:** link assimétrico (download $\approx 594\text{ Mbps}$, upload $\approx 297\text{ Mbps}$), notavelmente estável e concentrado ($\sigma_{\text{dl}} = 22{,}02\text{ Mbps}$, $\sigma_{\text{RTT}} = 2{,}74\text{ ms}$, `q99` $= 16{,}0\text{ ms}$), mantendo perda média parecida com a do `client08` ($\approx 0{,}97\%$), porém com cauda mais pesada (`q99` $= 6{,}66\%$).

### 3.3 Gráficos Exploratórios

![Visão Geral entre Clientes e Servidores](outputs/figures/eda/boxplots_all_clients_servers.png)

![Histogramas Comparativos client08 vs client13](outputs/figures/eda/histograms_selected_clients.png)

![Boxplots Comparativos client08 vs client13](outputs/figures/eda/boxplots_selected_clients.png)

![Relações Bivariadas client08 vs client13](outputs/figures/eda/scatter_selected_clients.png)

**Interpretação dos gráficos:**
- Nos *scatter plots*, vê-se nitidamente a separação de regimes no `client08`: quando o RTT de download permanece abaixo de ~20 ms, o *throughput* concentra-se entre 800 e 970 Mbps; quando o RTT salta para ~120 ms ou ~220 ms, o *throughput* cai para a faixa de ~175–850 Mbps. Já o `client13` forma um núcleo compacto em torno de $(\text{RTT} \approx 11{,}5\text{ ms},\; \text{Download} \approx 595\text{ Mbps},\; \text{Upload} \approx 299\text{ Mbps})$.
- Os histogramas mostram que `packet_loss_frac` possui grande massa próxima de zero com cauda positiva decrescente.

### 3.4 Modelos Paramétricos Candidatos
A partir dos gráficos e da Seção 4 do enunciado, adotam-se:
1. **`download_throughput_mbps` e `upload_throughput_mbps` $\rightarrow$ $\text{Gamma}(k, \beta)$:** suporte estritamente positivo ($y > 0$), flexível para capturar diferentes graus de assimetria e concentração via parâmetros de forma ($k$) e taxa ($\beta$).
2. **`rtt_download_sec` e `rtt_upload_sec` $\rightarrow$ $\mathcal{N}(\mu, \sigma^2)$:** adotada conforme o modelo Normal–Normal sugerido para médias de RTT pelo Teorema do Limite Central.
3. **`packet_loss_frac` $\rightarrow$ $\text{Binomial}(n_t = 1000, p)$:** fração no intervalo $[0, 1]$ convertida em contagem discreta de pacotes perdidos $X_t = \text{round}(1000 \cdot p_t)$ em $n_t = 1000$ pacotes transmitidos por teste.

---

## 4. Modelagem e Inferência

### 4.1 Máxima Verossimilhança — MLE (`src/mle.py`)

#### Parametrização e Estimadores
- **Gamma$(k, \beta)$:** densidade $f(y \mid k, \beta) = \frac{\beta^k}{\Gamma(k)} y^{k-1} e^{-\beta y}$ ($y > 0$). O par $(\hat{k}_{\text{MLE}}, \hat{\beta}_{\text{MLE}})$ é obtido numericamente maximizando a log-verossimilhança com localização fixa em zero (`scipy.stats.gamma.fit(x, floc=0)`), onde $\hat{\beta}_{\text{MLE}} = 1 / \widehat{\text{scale}}$ satisfaz $\hat{\beta}_{\text{MLE}} = \hat{k}_{\text{MLE}} / \bar{y}$.
- **Normal$(\mu, \sigma^2)$:** estimadores analíticos exatos $\hat{\mu}_{\text{MLE}} = \bar{r} = \frac{1}{n}\sum_{i=1}^n r_i$ e $\hat{\sigma}^2_{\text{MLE}} = \frac{1}{n}\sum_{i=1}^n (r_i - \bar{r})^2$.
- **Binomial$(n_t=1000, p)$:** $\hat{p}_{\text{MLE}} = \frac{\sum_{t=1}^n x_t}{n \cdot n_t}$, com $x_t = \text{round}(1000 \cdot p_t)$.

#### Estimativas Obtidas (`outputs/tables/mle_estimates.csv`)

| Cliente | Variável | Modelo | $\hat{\theta}_1$ | $\hat{\theta}_2$ | $\hat{\beta}$ ($\text{bps}^{-1}$) | Log-Verossimilhança | KS Stat | KS $p$-valor |
| :--- | :--- | :--- | :--- | :--- | ---: | ---: | ---: | ---: |
| `client08` | `download_throughput_mbps` | Gamma$(k, \beta)$ | $k = 5{,}2922$ | $\beta = 0{,}006542$ | $6{,}542\times 10^{-9}$ | $-4509{,}73$ | 0,3240 | $6{,}57\times 10^{-59}$ |
| `client08` | `upload_throughput_mbps` | Gamma$(k, \beta)$ | $k = 6{,}2351$ | $\beta = 0{,}007711$ | $7{,}711\times 10^{-9}$ | $-4464{,}70$ | 0,2699 | $1{,}06\times 10^{-40}$ |
| `client08` | `rtt_download_sec` | Normal$(\mu, \sigma^2)$ | $\mu = 0{,}045671$ | $\sigma^2 = 0{,}004034$ | — | $+836{,}00$ | 0,3702 | $2{,}29\times 10^{-77}$ |
| `client08` | `rtt_upload_sec` | Normal$(\mu, \sigma^2)$ | $\mu = 0{,}040777$ | $\sigma^2 = 0{,}003855$ | — | $+850{,}17$ | 0,4100 | $1{,}52\times 10^{-95}$ |
| `client08` | `packet_loss_frac` | Binomial$(1000, p)$ | $p = 0{,}009632$ | $n_t = 1000$ | — | $-5051{,}98$ | 0,5219 | $6{,}16\times 10^{-159}$ |
| `client13` | `download_throughput_mbps` | Gamma$(k, \beta)$ | $k = 348{,}7817$ | $\beta = 0{,}587241$ | $5{,}872\times 10^{-7}$ | $-3141{,}13$ | 0,4024 | $1{,}18\times 10^{-94}$ |
| `client13` | `upload_throughput_mbps` | Gamma$(k, \beta)$ | $k = 208{,}1283$ | $\beta = 0{,}701393$ | $7{,}014\times 10^{-7}$ | $-2860{,}07$ | 0,3720 | $1{,}64\times 10^{-80}$ |
| `client13` | `rtt_download_sec` | Normal$(\mu, \sigma^2)$ | $\mu = 0{,}011473$ | $\sigma^2 = 7{,}519\times 10^{-6}$ | — | $+2885{,}18$ | 0,1487 | $6{,}72\times 10^{-13}$ |
| `client13` | `rtt_upload_sec` | Normal$(\mu, \sigma^2)$ | $\mu = 0{,}012750$ | $\sigma^2 = 8{,}861\times 10^{-6}$ | — | $+2832{,}32$ | 0,1962 | $3{,}46\times 10^{-22}$ |
| `client13` | `packet_loss_frac` | Binomial$(1000, p)$ | $p = 0{,}009671$ | $n_t = 1000$ | — | $-4985{,}15$ | 0,6273 | $1{,}46\times 10^{-245}$ |

#### Gráficos Diagnósticos do Ajuste MLE

![Ajuste MLE client08](outputs/figures/mle/mle_fit_client08.png)

![QQ-Plot MLE client08](outputs/figures/mle/mle_qq_client08.png)

![Ajuste MLE client13](outputs/figures/mle/mle_fit_client13.png)

![QQ-Plot MLE client13](outputs/figures/mle/mle_qq_client13.png)

**Avaliação do Ajuste:**
- **Throughput (Gamma):** no `client13`, o parâmetro de forma elevado ($k = 348{,}78$ no download; $k = 208{,}13$ no upload) reflete um coeficiente de variação muito pequeno ($\sigma/\mu \approx 1/\sqrt{k} \approx 5{,}4\%$); ainda assim, os degraus no *QQ-plot* revelam discreta concentração multimodal de taxas. No `client08`, a cauda esquerda em torno de ~180 Mbps (sessões de alta latência) puxa $k$ para baixo ($5{,}29$), afastando a curva unimodal dos picos reais em ~965 Mbps.
- **RTT (Normal):** no `client13`, a distribuição Normal reproduz razoavelmente a região central (`KS = 0,149` no download), com leve desvio nas caudas por quantização em milissegundos inteiros. No `client08`, os três modos de RTT (~10 ms, ~120 ms, ~220 ms) geram degraus pronunciados no *QQ-plot* e `KS = 0,370`.
- **Perda de Pacotes (Binomial):** embora $\hat{p}_{\text{MLE}} \approx 0{,}0096$ recupere corretamente a média de ~9,6 pacotes perdidos em 1.000, a distribuição Binomial possui variância teórica $n_t p (1-p) \approx 9{,}54$, muito menor que a dispersão empírica observada (há grande número de testes com 0 perdas e testes com até 40–67 pacotes perdidos). Isso aparece claramente no *QQ-plot* com inclinação superior à reta $y=x$ (*superdispersão*).

---

### 4.2 Inferência Bayesiana (`src/bayesian.py`)

Para avaliar a capacidade preditiva fora da amostra, os registros de cada cliente foram ordenados cronologicamente e divididos em **70% treino** (`client08`: $n_{\text{treino}} = 437$; `client13`: $n_{\text{treino}} = 450$) e **30% teste** (`client08`: $n_{\text{teste}} = 188$; `client13`: $n_{\text{teste}} = 194$). Os parâmetros assumidos como conhecidos ($\sigma^2$ na Normal–Normal e $k$ na Gama–Gama) foram estimados por MLE exclusivamente no **conjunto de treino**, evitando vazamento de dados (*data leakage*).

#### Especificação dos Modelos, *Priors*, *Posteriors* e Preditivas

1. **Modelo Normal–Normal para RTT (`rtt_download_sec`, `rtt_upload_sec`):**
   - *Likelihood:* $r_i \mid \mu \sim \mathcal{N}(\mu, \sigma^2)$, com $\sigma^2 = \hat{\sigma}^2_{\text{MLE, treino}}$.
   - *Prior conjugada:* $\mu \sim \mathcal{N}(\mu_0 = 0{,}05,\; \tau_0^2 = 0{,}01)$. **Justificativa:** *prior* fracamente informativa centrada em 50 ms com desvio padrão $\tau_0 = 100\text{ ms}$, cobrindo com folga tanto enlaces locais (~5–15 ms) quanto rotas intercontinentais (~120–250 ms).
   - *Posterior:* $\mu \mid \mathbf{r} \sim \mathcal{N}(\mu_n, \tau_n^2)$, onde:
     $$\tau_n^2 = \left(\frac{1}{\tau_0^2} + \frac{n}{\sigma^2}\right)^{-1}, \qquad \mu_n = \tau_n^2 \left(\frac{\mu_0}{\tau_0^2} + \frac{n\bar{r}}{\sigma^2}\right).$$
   - *Distribuição Preditiva Posterior:*
     $$R_{\text{novo}} \mid \mathbf{r} \sim \mathcal{N}\!\left(\mu_n,\; \sigma^2 + \tau_n^2\right), \quad \mathbb{E}[R_{\text{novo}} \mid \mathbf{r}] = \mu_n, \quad \text{Var}[R_{\text{novo}} \mid \mathbf{r}] = \sigma^2 + \tau_n^2.$$

2. **Modelo Beta–Binomial para Fração de Perda (`packet_loss_frac`):**
   - *Likelihood:* $X_t \mid p \sim \text{Binomial}(n_t, p)$ com número fixo $n_t = 1000$ pacotes por observação ($x_{\text{tot}} = \sum_{t=1}^n x_t$ e $n_{\text{tot}} = 1000 \cdot n$). Para previsão de uma nova observação, adota-se $n_\star = 1000$.
   - *Prior conjugada:* $p \sim \text{Beta}(a_0 = 1{,}0,\; b_0 = 1{,}0)$ (distribuição Uniforme em $[0, 1]$). **Justificativa:** *prior* não informativa padrão, atribuindo probabilidade igual a todas as taxas de perda sem viés inicial.
   - *Posterior:* $p \mid D \sim \text{Beta}(a_n, b_n)$, com $a_n = a_0 + x_{\text{tot}}$ e $b_n = b_0 + (n_{\text{tot}} - x_{\text{tot}})$.
   - *Distribuição Preditiva Posterior:* Beta–Binomial para $k \in \{0, \dots, n_\star\}$:
     $$P(X_{\text{novo}} = k \mid D) = \binom{n_\star}{k}\frac{\text{B}(a_n+k,\; b_n+n_\star-k)}{\text{B}(a_n, b_n)},$$
     $$\mathbb{E}[X_{\text{novo}} \mid D] = n_\star\frac{a_n}{a_n+b_n}, \quad \mathbb{E}[X_{\text{novo}}/n_\star \mid D] = \frac{a_n}{a_n+b_n}, \quad \text{Var}[X_{\text{novo}} \mid D] = n_\star\frac{a_n b_n (a_n+b_n+n_\star)}{(a_n+b_n)^2(a_n+b_n+1)}.$$

3. **Modelo Gama–Gama para *Throughput* (`download_throughput_mbps`, `upload_throughput_mbps`):**
   - *Likelihood:* $y_i \mid \beta \sim \text{Gamma}(k, \beta)$ em Mbps, com $k = \hat{k}_{\text{MLE, treino}}$.
   - *Prior conjugada:* $\beta \sim \text{Gamma}(a_0 = 1{,}0,\; b_0 = 1{,}0)$. **Justificativa:** *prior* fracamente informativa (Exponencial$(1)$) que garante positividade de $\beta$ e influência desprezível frente a $n k > 14.000$.
   - *Posterior:* $\beta \mid \mathbf{y} \sim \text{Gamma}(a_n, b_n)$, com $a_n = a_0 + n k$ e $b_n = b_0 + \sum_{i=1}^n y_i$.
   - *Distribuição Preditiva Posterior (Beta-prime escalada por $1/b_n$):*
     $$p(y_{\text{novo}} \mid \mathbf{y}) = \frac{\Gamma(k+a_n)}{\Gamma(k)\Gamma(a_n)}\frac{1}{b_n}\left(\frac{y_{\text{novo}}}{b_n}\right)^{k-1}\left(1 + \frac{y_{\text{novo}}}{b_n}\right)^{-(k+a_n)},$$
     $$\mathbb{E}[Y_{\text{novo}} \mid \mathbf{y}] = \frac{k\,b_n}{a_n - 1}\;(a_n > 1), \qquad \text{Var}[Y_{\text{novo}} \mid \mathbf{y}] = \frac{k(k + a_n - 1)b_n^2}{(a_n - 1)^2(a_n - 2)}\;(a_n > 2).$$

#### Parâmetros da *Posterior* e Comparação Preditiva com Dados de Teste (`outputs/tables/bayesian_results.csv`)

| Cliente | Variável | Parâm. Fixo (Treino) | Hiperparâmetros da *Posterior* ($\theta_n$) | Média Pred. | Média Teste | Var. Pred. | Var. Teste | Erro Rel. |
| :--- | :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| `client08` | `download_throughput_mbps` | $k = 52{,}0879$ | $a_n = 22.763{,}39$, $b_n = 392.087{,}85$ | 897,23 | 603,88 | 15.490,99 | 114.740,91 | 48,58% |
| `client08` | `upload_throughput_mbps` | $k = 32{,}2719$ | $a_n = 14.103{,}83$, $b_n = 400.030{,}30$ | 915,40 | 560,42 | 26.026,84 | 66.753,63 | 63,34% |
| `client08` | `rtt_download_sec` | $\sigma^2 = 0{,}004686$ | $\mu_n = 0{,}047649$, $\tau_n^2 = 1{,}071\times 10^{-5}$ | 0,04765 | 0,04108 | 0,00470 | 0,00250 | 16,00% |
| `client08` | `rtt_upload_sec` | $\sigma^2 = 0{,}004394$ | $\mu_n = 0{,}041325$, $\tau_n^2 = 1{,}004\times 10^{-5}$ | 0,04132 | 0,03952 | 0,00440 | 0,00261 | 4,56% |
| `client08` | `packet_loss_frac` | $n_t = n_\star = 1000$ | $a_n = 5.489{,}0$, $b_n = 431.513{,}0$ | 0,01256 (12,56 pct) | 0,00283 (2,83 pct) | $1{,}24\times 10^{-5}$ (12,43) | $2{,}66\times 10^{-5}$ (26,63) | 343,87% |
| `client13` | `download_throughput_mbps` | $k = 306{,}7237$ | $a_n = 138.026{,}69$, $b_n = 267.349{,}75$ | **594,11** | **593,53** | 1.153,33 | 466,78 | **0,10%** |
| `client13` | `upload_throughput_mbps` | $k = 199{,}8388$ | $a_n = 89.928{,}45$, $b_n = 133.418{,}76$ | **296,49** | **297,32** | 440,86 | 503,26 | **0,28%** |
| `client13` | `rtt_download_sec` | $\sigma^2 = 7{,}766\times 10^{-6}$ | $\mu_n = 0{,}011476$, $\tau_n^2 = 1{,}726\times 10^{-8}$ | **0,01148** | **0,01147** | $7{,}78\times 10^{-6}$ | $6{,}98\times 10^{-6}$ | **0,09%** |
| `client13` | `rtt_upload_sec` | $\sigma^2 = 8{,}722\times 10^{-6}$ | $\mu_n = 0{,}012790$, $\tau_n^2 = 1{,}938\times 10^{-8}$ | **0,01279** | **0,01266** | $8{,}74\times 10^{-6}$ | $9{,}22\times 10^{-6}$ | **1,06%** |
| `client13` | `packet_loss_frac` | $n_t = n_\star = 1000$ | $a_n = 4.442{,}0$, $b_n = 445.560{,}0$ | 0,00987 (9,87 pct) | 0,00921 (9,21 pct) | $9{,}80\times 10^{-6}$ (9,80) | $1{,}58\times 10^{-4}$ (157,64) | 7,16% |

*(Entre parênteses em `packet_loss_frac` estão as médias e variâncias em contagem de pacotes perdidos $X_{\text{novo}}$ para $n_\star = 1000$).*

#### Gráficos da Inferência Bayesiana

![Preditiva Posterior vs Teste client08](outputs/figures/bayesian/posterior_predictive_client08.png)

![Preditiva Posterior vs Teste client13](outputs/figures/bayesian/posterior_predictive_client13.png)

![Comparação MLE vs Bayes](outputs/figures/bayesian/mle_vs_bayes_comparison.png)

---

## 5. Discussão e Conclusão (Parte 1)

### Comparação MLE vs Bayes (`outputs/tables/mle_vs_bayes.csv`)

| Cliente | Variável | Parâmetro | $\hat{\theta}_{\text{MLE}}$ (Treino) | $\mathbb{E}[\theta \mid \text{Treino}]$ | Diferença ($\text{Bayes} - \text{MLE}$) | Diferença Relativa |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: |
| `client08` | `download_throughput_mbps` | $\beta$ | 0,0580545 | 0,0580569 | $+2{,}40\times 10^{-6}$ | +0,0041% |
| `client08` | `upload_throughput_mbps` | $\beta$ | 0,0352545 | 0,0352569 | $+2{,}41\times 10^{-6}$ | +0,0068% |
| `client08` | `rtt_download_sec` | $\mu$ | 0,0476466 | 0,0476491 | $+2{,}52\times 10^{-6}$ | +0,0053% |
| `client08` | `rtt_upload_sec` | $\mu$ | 0,0413161 | 0,0413248 | $+8{,}72\times 10^{-6}$ | +0,0211% |
| `client08` | `packet_loss_frac` | $p$ | 0,0125584 | 0,0125606 | $+2{,}23\times 10^{-6}$ | +0,0178% |
| `client13` | `download_throughput_mbps` | $\beta$ | 0,5162758 | 0,5162776 | $+1{,}81\times 10^{-6}$ | +0,0004% |
| `client13` | `upload_throughput_mbps` | $\beta$ | 0,6740291 | 0,6740316 | $+2{,}44\times 10^{-6}$ | +0,0004% |
| `client13` | `rtt_download_sec` | $\mu$ | 0,0114762 | 0,0114762 | $+6{,}65\times 10^{-8}$ | +0,0006% |
| `client13` | `rtt_upload_sec` | $\mu$ | 0,0127899 | 0,0127899 | $+7{,}21\times 10^{-8}$ | +0,0006% |
| `client13` | `packet_loss_frac` | $p$ | 0,0098689 | 0,0098711 | $+2{,}18\times 10^{-6}$ | +0,0221% |

### Interpretação Crítica e Limitações dos Modelos
1. **Efeito mínimo da *prior* em grandes amostras:** todas as estimativas pontuais bayesianas no treino ficaram a menos de **0,023%** dos MLEs. Na fórmula Normal–Normal, a precisão da *prior* ($1/\tau_0^2 = 100$) é ordens de grandeza menor que a precisão dos dados ($n/\sigma^2 > 9{,}3\times 10^4$ para `client08` e $>5{,}1\times 10^7$ para `client13`), puxando $\mu_n$ infinitesimalmente na direção de $\mu_0 = 0{,}05\text{ s}$. No caso Beta–Binomial, $a_0 = b_0 = 1$ equivale a apenas 2 pseudo-observações frente a $\ge 437.000$ pacotes reais; na Gama–Gama, $a_0 = b_0 = 1$ frente a $n k > 14.000$ e $\sum y_i > 133.000$.
2. **Estacionariedade (`client13`) vs Mudança de Regime Temporal (`client08`):** o split cronológico 70/30 revelou um achado importante nos dados reais. O **`client13`** mantém comportamento estacionário ao longo de agosto de 2025, fazendo a preditiva posterior prever as médias do período de teste com erro entre **0,09% e 1,06%** para *throughput* e RTT (e variâncias preditivas muito próximas às observadas, ex. `rtt_upload_sec`: $8{,}74\times 10^{-6}$ vs $9{,}22\times 10^{-6}$). Em contraste, o **`client08`** sofre uma degradação estrutural de *throughput* nos últimos 30% do mês (média de download cai de ~897 Mbps no treino para ~604 Mbps no teste; perda cai de 1,26% para 0,28%), violando a premissa IID estacionária e gerando desvios preditivos elevados (48,6% no download).
3. **Limitações dos modelos aplicados:**
   - **Multimodalidade por servidor:** misturar testes para servidores locais (~10 ms) e distantes (~120–220 ms) em um único modelo unimodal (Normal ou Gamma) infla artificialmente a variância e prejudica o ajuste global (visível nos *QQ-plots* do `client08`). Uma extensão natural seria modelar condicionalmente por servidor ou via misturas.
   - **Parâmetro $n_t$ fixo e superdispersão na Binomial:** assumir $n_t = 1000$ pacotes constantes e um único $p$ fixo não captura a variabilidade da quantidade real de pacotes transmitidos em cada teste nem a heterogeneidade entre sessões (excesso de zeros e surtos), motivo pelo qual a variância observada de perda no teste supera a variância preditiva Beta–Binomial (ex. `client13`: $157{,}64$ vs $9{,}80$ em contagem).
   - **Parâmetros fixos ($\sigma^2$, $k$):** fixar $\sigma^2$ e $k$ no valor MLE do treino ignora a incerteza sobre esses parâmetros de forma/escala (o que seria resolvido por modelos Normal-Inverse-Gamma ou Bayesiano hierárquico).

---

## 6. Uso de Ferramentas de IA e Link para o Código (Parte 1)

*(Nota transparente: foi solicitado inicialmente o uso do modelo Claude Opus 5.5; como esse modelo não está disponível neste ambiente, todo o desenvolvimento em Python, a análise numérica e a redação técnica foram conduzidos no ambiente Antigravity com o modelo ativo disponível.)*

A ferramenta de IA atuou como assistente técnico em:
- **Diagnóstico e pré-processamento:** identificação da corrupção decimal PT-BR no CSV bruto e construção do decodificador determinístico em `src/preprocessing.py`.
- **Implementação modular e estabilidade numérica:** escrita dos módulos `src/eda.py`, `src/mle.py` e `src/bayesian.py`, incluindo avaliação da PDF Beta-prime escalada em espaço logarítmico (`gammaln` e `log1p`) para evitar *overflow*.
- **Geração de gráficos e síntese interpretativa:** criação automática de todas as figuras e tabelas e interpretação estatística dos fenômenos reais observados.

- **Link para o código no GitHub:** [https://github.com/Joao-Ricardo-S-Magalhaes/Projeto-Final-Probest](https://github.com/Joao-Ricardo-S-Magalhaes/Projeto-Final-Probest)

---
---

# Parte 2 — Teste de Hipótese (Testes de Razão de Verossimilhança)

## 1. Teste de Hipótese (`src/hypothesis_testing.py`)

### Justificativa da Escolha dos Clientes
Mantendo a coerência com a Parte 1, comparam-se **`client08` ($A$, $n_A = 625$)** e **`client13` ($B$, $n_B = 644$)** ($n = n_A + n_B = 1.269$). Conforme evidenciado na EDA (Seção 3.2), os dois clientes possuem perfis fortemente distintos tanto em capacidade quanto em latência:
- **Throughput:** `client08` possui médias de $808{,}99\text{ Mbps}$ (download) e $808{,}62\text{ Mbps}$ (upload), enquanto `client13` registra médias de $593{,}93\text{ Mbps}$ e $296{,}74\text{ Mbps}$.
- **RTT:** `client08` apresenta média de $0{,}04567\text{ s}$ (download) e $0{,}04078\text{ s}$ (upload), cerca de $3{,}2\times\text{ a }4{,}0\times$ maior que `client13` ($0{,}01147\text{ s}$ e $0{,}01275\text{ s}$).

Adota-se nível de significância $\alpha = 0{,}05$, cujo valor crítico na distribuição $\chi^2_1$ é $\chi^2_{1,\,0{,}95} = 3{,}8415$.

---

### 1.1 Teste de Razão de Verossimilhança (LRT) — Modelo Gama–Gama para *Throughput*

Sejam $Y_{gi}$ ($g \in \{A, B\}$, $i = 1, \dots, n_g$) as observações de *throughput* sob o modelo $Y_{gi} \mid \beta_g \stackrel{\text{iid}}{\sim} \text{Gamma}(k, \beta_g)$ com parâmetro *shape* $k > 0$ conhecido (estimado por MLE conjunta nos dados agrupados $A \cup B$) e densidade $f(y \mid \beta_g) = \frac{\beta_g^k}{\Gamma(k)} y^{k-1} e^{-\beta_g y}$. Deseja-se testar:
$$H_0 : \beta_A = \beta_B = \beta \qquad \text{vs.} \qquad H_1 : \beta_A \ne \beta_B.$$

#### Item 1 — Verossimilhança sob $H_0$
Sob $H_0$, todas as $n = n_A + n_B$ observações compartilham o mesmo parâmetro $\beta$:
$$L_0(\beta) = \prod_{g \in \{A, B\}} \prod_{i=1}^{n_g} \frac{\beta^k}{\Gamma(k)} y_{gi}^{k-1} e^{-\beta y_{gi}} = \frac{\beta^{n k}}{\Gamma(k)^n} \left(\prod_{g \in \{A, B\}} \prod_{i=1}^{n_g} y_{gi}^{k-1}\right) \exp\!\left(-\beta \sum_{g, i} y_{gi}\right).$$
Como $\sum_{g,i} y_{gi} = n\bar{Y}$ (onde $\bar{Y} = \frac{n_A\bar{Y}_A + n_B\bar{Y}_B}{n}$), derivando $\ell_0(\beta) = \log L_0(\beta)$ em $\beta$ e igualando a zero:
$$\frac{\partial \ell_0}{\partial \beta} = \frac{nk}{\beta} - n\bar{Y} = 0 \implies \hat{\beta} = \frac{k}{\bar{Y}}.$$
Logo, o máximo sob $H_0$ é:
$$L_0(\hat{\beta}) = \frac{(k/\bar{Y})^{nk}}{\Gamma(k)^n} \left(\prod_{g,i} y_{gi}^{k-1}\right) e^{-nk}.$$

#### Item 2 — Verossimilhança sob $H_1$
Sob $H_1$, cada grupo possui sua própria taxa $\beta_A, \beta_B$:
$$L_1(\beta_A, \beta_B) = \frac{\beta_A^{n_A k} \beta_B^{n_B k}}{\Gamma(k)^n} \left(\prod_{g,i} y_{gi}^{k-1}\right) \exp\!\left(-\beta_A n_A \bar{Y}_A - \beta_B n_B \bar{Y}_B\right).$$
Maximizando separadamente em $\beta_A$ e $\beta_B$, obtêm-se os MLEs individuais $\hat{\beta}_A = \frac{k}{\bar{Y}_A}$ e $\hat{\beta}_B = \frac{k}{\bar{Y}_B}$, resultando em:
$$L_1(\hat{\beta}_A, \hat{\beta}_B) = \frac{(k/\bar{Y}_A)^{n_A k} (k/\bar{Y}_B)^{n_B k}}{\Gamma(k)^n} \left(\prod_{g,i} y_{gi}^{k-1}\right) e^{-(n_A + n_B)k}.$$

#### Item 3 — Demonstração de $-2\log\Lambda$
Dividindo $L_0(\hat{\beta})$ por $L_1(\hat{\beta}_A, \hat{\beta}_B)$, os termos comuns $\Gamma(k)^{-n}$, $\prod_{g,i} y_{gi}^{k-1}$, $k^{nk}$ e $e^{-nk}$ cancelam-se exatamente:
$$\Lambda = \frac{L_0(\hat{\beta})}{L_1(\hat{\beta}_A, \hat{\beta}_B)} = \frac{\bar{Y}^{-nk}}{\bar{Y}_A^{-n_A k}\bar{Y}_B^{-n_B k}} = \left(\frac{\bar{Y}_A}{\bar{Y}}\right)^{n_A k}\left(\frac{\bar{Y}_B}{\bar{Y}}\right)^{n_B k}.$$
Aplicando $-2\log(\cdot)$:
$$-2\log\Lambda = -2k\left[n_A \log\!\left(\frac{\bar{Y}_A}{\bar{Y}}\right) + n_B \log\!\left(\frac{\bar{Y}_B}{\bar{Y}}\right)\right] = 2k\left[n_A \log\!\left(\frac{\bar{Y}}{\bar{Y}_A}\right) + n_B \log\!\left(\frac{\bar{Y}}{\bar{Y}_B}\right)\right]. \quad \blacksquare$$

---

### 1.2 Teste de Razão de Verossimilhança (LRT) — Modelo Normal–Normal para RTT

Sejam $Y_{gi} \mid \mu_g \stackrel{\text{iid}}{\sim} \mathcal{N}(\mu_g, \sigma^2)$ ($g \in \{A, B\}$) com variância $\sigma^2 > 0$ conhecida (estimada por $\hat{\sigma}^2_{\text{MLE}}$ nos dados agrupados). Deseja-se testar:
$$H_0 : \mu_A = \mu_B = \mu \qquad \text{vs.} \qquad H_1 : \mu_A \ne \mu_B.$$

#### Item 1 — Verossimilhança sob $H_0$
$$L_0(\mu) = (2\pi\sigma^2)^{-n/2} \exp\!\left(-\frac{1}{2\sigma^2}\sum_{g \in \{A,B\}}\sum_{i=1}^{n_g}(y_{gi} - \mu)^2\right), \quad \hat{\mu} = \bar{Y} = \frac{n_A\bar{Y}_A + n_B\bar{Y}_B}{n_A + n_B}.$$

#### Item 2 — Verossimilhança sob $H_1$
$$L_1(\mu_A, \mu_B) = (2\pi\sigma^2)^{-n/2} \exp\!\left(-\frac{1}{2\sigma^2}\left[\sum_{i=1}^{n_A}(y_{Ai} - \mu_A)^2 + \sum_{i=1}^{n_B}(y_{Bi} - \mu_B)^2\right]\right), \quad \hat{\mu}_A = \bar{Y}_A,\; \hat{\mu}_B = \bar{Y}_B.$$

#### Item 3 — Demonstração de $W = -2\log\Lambda$
Tomando a razão $\Lambda = \frac{L_0(\hat{\mu})}{L_1(\hat{\mu}_A, \hat{\mu}_B)}$, os fatores $(2\pi\sigma^2)^{-n/2}$ cancelam-se:
$$W = -2\log\Lambda = \frac{1}{\sigma^2}\left[\sum_{g \in \{A, B\}}\sum_{i=1}^{n_g}(y_{gi} - \bar{Y})^2 - \sum_{g \in \{A, B\}}\sum_{i=1}^{n_g}(y_{gi} - \bar{Y}_g)^2\right].$$
Pela identidade algébrica $\sum_{i=1}^{n_g}(y_{gi} - \bar{Y})^2 = \sum_{i=1}^{n_g}(y_{gi} - \bar{Y}_g)^2 + n_g(\bar{Y}_g - \bar{Y})^2$, obtém-se:
$$W = \frac{1}{\sigma^2}\left[n_A(\bar{Y}_A - \bar{Y})^2 + n_B(\bar{Y}_B - \bar{Y})^2\right].$$
Substituindo $\bar{Y}_A - \bar{Y} = \frac{n_B}{n_A + n_B}(\bar{Y}_A - \bar{Y}_B)$ e $\bar{Y}_B - \bar{Y} = -\frac{n_A}{n_A + n_B}(\bar{Y}_A - \bar{Y}_B)$:
$$W = \frac{1}{\sigma^2}\left[n_A\frac{n_B^2}{(n_A+n_B)^2} + n_B\frac{n_A^2}{(n_A+n_B)^2}\right](\bar{Y}_A - \bar{Y}_B)^2 = \frac{1}{\sigma^2}\frac{n_A n_B (n_B + n_A)}{(n_A+n_B)^2}(\bar{Y}_A - \bar{Y}_B)^2 = \frac{1}{\sigma^2}\frac{n_A n_B}{n_A + n_B}(\bar{Y}_A - \bar{Y}_B)^2. \quad \blacksquare$$

---

### 1.3 Resultados Numéricos e Decisão (Item 4, $\alpha = 0{,}05$)

Os quatro testes (download e upload para ambas as famílias) foram executados em `src/hypothesis_testing.py` e armazenados em `outputs/tables/lrt_results.csv`:

| Variável | Modelo LRT | $\bar{Y}_A$ (`client08`) | $\bar{Y}_B$ (`client13`) | $\bar{Y}$ (Conj.) | Parâmetro Conjunto | $W_{\text{obs}}$ | $-2(\ell_0-\ell_1)$ | $\chi^2_{1,\,0{,}95}$ | Valor-$p$ | Decisão ($\alpha=0{,}05$) |
| :--- | :--- | ---: | ---: | ---: | :--- | ---: | ---: | ---: | ---: | :--- |
| `download_throughput_mbps` | Gama–Gama | 808,99 | 593,93 | 699,85 | $k = 8{,}4107$ | **254,12** | 254,12 | 3,8415 | $3{,}28\times 10^{-57}$ | **Rejeita $H_0$** |
| `upload_throughput_mbps` | Gama–Gama | 808,62 | 296,74 | 548,85 | $k = 3{,}2245$ | **992,17** | 992,17 | 3,8415 | $9{,}06\times 10^{-218}$ | **Rejeita $H_0$** |
| `rtt_download_sec` | Normal–Normal | 0,04567 | 0,01147 | 0,02832 | $\sigma^2 = 0{,}002283$ | **162,50** | 162,50 | 3,8415 | $3{,}22\times 10^{-37}$ | **Rejeita $H_0$** |
| `rtt_upload_sec` | Normal–Normal | 0,04078 | 0,01275 | 0,02655 | $\sigma^2 = 0{,}002099$ | **118,68** | 118,68 | 3,8415 | $1{,}23\times 10^{-27}$ | **Rejeita $H_0$** |

![Comparação Visual dos Testes LRT](outputs/figures/lrt/lrt_comparison.png)

---

## 2. Discussão e Conclusão (Parte 2)

1. **Interpretação dos resultados:** em todos os quatro testes realizados ($W_{\text{obs}}$ entre $118{,}68$ e $992{,}17$, contra o limiar crítico $\chi^2_{1,\,0{,}95} = 3{,}8415$), rejeita-se $H_0$ com $p$-valores inferiores a $10^{-27}$. Há evidência estatística esmagadora de que `client08` e `client13` possuem taxas médias de *throughput* distintas (tanto em download quanto em upload, onde o `client08` supera o `client13` em mais de $510\text{ Mbps}$) e médias de latência RTT distintas (`client08` apresenta RTT médio $\approx 3{,}2\text{ a }4{,}0\times$ maior devido às sessões em servidores remotos).
2. **Validação numérica exata:** as expressões fechadas de $W_{\text{obs}}$ coincidiram com a avaliação direta $-2(\ell_0 - \ell_1)$ até a 12ª casa decimal (`np.isclose(..., rtol=1e-6)`).
3. **Limitações dos testes LRT aplicados:**
   - **Homoscedasticidade e *shape* comum:** o teste Normal–Normal assume variância idêntica ($\sigma_A^2 = \sigma_B^2 = \sigma^2$) e o Gama–Gama assume *shape* idêntico ($k_A = k_B = k$). Contudo, na Parte 1 vimos que `client08` tem dispersão muito superior à do `client13` ($\sigma_{\text{RTT},A}^2 \approx 0{,}0040$ vs $\sigma_{\text{RTT},B}^2 \approx 7{,}5\times 10^{-6}$; $k_A \approx 5{,}3$ vs $k_B \approx 348{,}8$). Ajustar um $k$ conjunto reduz a sensibilidade de escala do teste Gama ($k_{\text{conj}} = 8{,}41$), embora com $n > 600$ por grupo a diferença de médias seja tão grande que a conclusão permanece inalterada.
   - **Não-normalidade e multimodalidade no `client08`:** a distribuição empírica de RTT do `client08` é multimodal por misturar servidores próximos e distantes; ainda assim, graças ao grande tamanho amostral ($n_A=625, n_B=644$), o Teorema do Limite Central garante boa aproximação assintótica para a diferença entre as médias amostrais $\bar{Y}_A - \bar{Y}_B$.
   - **Dependência temporal e agrupamento por servidor:** os testes tratam as observações como IID, ignorando a mudança temporal de regime observada no `client08` e a correlação induzida pela escolha do servidor.

---

## 3. Uso de Ferramentas de IA e Link para o Código (Parte 2)

Na segunda parte do projeto, a IA auxiliou na formalização passo a passo das demonstrações algébricas dos testes LRT (Seções 6.1 e 6.2), na implementação automatizada em `src/hypothesis_testing.py` com verificação cruzada automática via `assert np.isclose(W_obs, W_direct)`, e na geração do painel gráfico comparativo `outputs/figures/lrt/lrt_comparison.png`.

- **Repositório completo (código, dados tratados, gráficos, README e relatório):**  
  [https://github.com/Joao-Ricardo-S-Magalhaes/Projeto-Final-Probest](https://github.com/Joao-Ricardo-S-Magalhaes/Projeto-Final-Probest)
