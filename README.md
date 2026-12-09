# Projeto Final — COE241 / COS868: Análise Estatística, MLE, Inferência Bayesiana e Teste de Hipótese (M-Lab NDT)

Este repositório contém a implementação completa em Python do projeto das disciplinas **COE241 — Estatística e Modelos Probabilísticos** e **COS868 — Probabilidade e Estatística para Aprendizado de Máquina** (2º semestre de 2026, Profa. Rosa Maria Meri Leão), aplicado a um subconjunto real de medições de desempenho de rede Internet **M-Lab NDT** (*Network Diagnostic Test*).

- **Relatório completo (seguindo as Seções 5 e 6.3 do enunciado):** [`RELATORIO.md`](RELATORIO.md) | versão para impressão/PDF: [`RELATORIO.html`](RELATORIO.html)
- **Repositório GitHub:** [https://github.com/Joao-Ricardo-S-Magalhaes/Projeto-Final-Probest](https://github.com/Joao-Ricardo-S-Magalhaes/Projeto-Final-Probest)

---

## 1. Estrutura do Projeto

```text
Projeto-Final-Probest/
├── data/
│   ├── ndt_tests_corrigido.csv      # Dataset bruto fornecido (7.087 registros)
│   └── ndt_tests_limpo.csv          # Dataset decodificado e limpo (7.080 registros)
├── outputs/
│   ├── resumo_resultados.json       # Síntese estruturada JSON (RFC 8259) de todo o pipeline
│   ├── tables/
│   │   ├── eda_overall.csv          # Estatísticas descritivas globais
│   │   ├── eda_by_client.csv        # Estatísticas descritivas por cliente (13 clientes)
│   │   ├── eda_by_server.csv        # Estatísticas descritivas por servidor (7 servidores)
│   │   ├── mle_estimates.csv        # Estimativas MLE, log-verossimilhança e teste KS
│   │   ├── bayesian_results.csv     # Hiperparâmetros da posterior e preditiva vs teste (30%)
│   │   ├── mle_vs_bayes.csv         # Comparação direta entre MLE e média da posterior (treino)
│   │   ├── prior_sensitivity.csv    # Experimento de sensibilidade à prior (Fraca/Moderada/Forte)
│   │   └── lrt_results.csv          # Estatísticas W_obs, valor-p e decisão dos testes LRT
│   └── figures/
│       ├── eda/                     # Histogramas, boxplots e scatter plots exploratórios
│       ├── mle/                     # Curvas ajustadas e QQ-plots diagnósticos
│       ├── bayesian/                # Preditivas posteriores, MLE vs Bayes e sensibilidade à prior
│       └── lrt/                     # Comparação visual dos testes LRT (client08 vs client13)
├── scripts/
│   └── build_report.py              # Converte RELATORIO.md em RELATORIO.html (pronto para PDF)
├── src/
│   ├── __init__.py
│   ├── config.py                    # Constantes, rótulos e paleta compartilhada
│   ├── models.py                    # Dataclasses tipadas (PipelineConfig, MLEResult, LRTResult, etc.)
│   ├── plotting.py                  # Helpers compartilhados de estilo e grades Matplotlib
│   ├── preprocessing.py             # Decodificação vetorizada (PT-BR), cache e limpeza
│   ├── eda.py                       # Análise Exploratória de Dados (Seção 3.1)
│   ├── mle.py                       # Estimação por Máxima Verossimilhança e diagnósticos (Seção 3.2)
│   ├── bayesian.py                  # Inferência Bayesiana conjugada, preditiva e sensibilidade
│   └── hypothesis_testing.py        # Testes de Razão de Verossimilhança — Parte 2 (Seção 6)
├── tests/
│   ├── test_preprocessing.py        # Testes do decodificador PT-BR e invariantes do dataset
│   └── test_stats_and_models.py     # Testes de quantis, MLE, Bayes, LRT e JSON estrito
├── .gitignore
├── main.py                          # Orquestrador CLI com logging e exportação JSON estrita
├── requirements.txt                 # Dependências Python (inclui pytest)
├── RELATORIO.md                     # Relatório completo (Parte 1 e Parte 2)
├── RELATORIO.html                   # Versão formatada do relatório pronta para impressão/PDF
└── README.md                        # Documentação do código e resumo dos resultados
```

---

## 2. Como Executar

### Pré-requisitos
- Python 3.10+ (executado e verificado em Python 3.14.4)
- Bibliotecas listadas em `requirements.txt` (`numpy`, `pandas`, `scipy`, `matplotlib`, `pytest`)

### Instalação, Execução e Opções de CLI
```bash
pip install -r requirements.txt

# Pipeline completo padrão (client08 vs client13, gera tabelas, gráficos e JSON)
python main.py

# Execução rápida usando cache do CSV limpo e sem gerar PNGs
python main.py --use-clean-cache --skip-plots

# Comparar outro par de clientes dentro de um servidor específico
python main.py --clients client01 client10 --server server07 --alpha 0.01

# Regenerar RELATORIO.html a partir de RELATORIO.md
python scripts/build_report.py

# Executar suíte de testes unitários
python -m pytest -v
```

O script `main.py` executa todas as etapas com `logging` cronometrado e salva as tabelas em `outputs/tables/`, as figuras em `outputs/figures/` e o consolidado em JSON estrito (`allow_nan=False`) em `outputs/resumo_resultados.json`.

---

## 3. Descrição do Dataset e Pré-processamento (`src/preprocessing.py`)

O arquivo bruto `data/ndt_tests_corrigido.csv` possui **7.087 medições** coletadas entre `2025-08-01 00:02:31+00:00` e `2025-08-30 23:54:52+00:00`, distribuídas entre **13 clientes** (`client01`–`client13`) e **7 servidores** (`server01`–`server07`). As cinco variáveis analisadas são:

1. `download_throughput_bps` (convertida também para `download_throughput_mbps`)
2. `upload_throughput_bps` (convertida também para `upload_throughput_mbps`)
3. `rtt_download_sec` (em segundos)
4. `rtt_upload_sec` (em segundos)
5. `packet_loss_percent` (convertida para fração `packet_loss_frac` em $[0, 1]$)

### Problema de Formatação no CSV Bruto e Decodificação Determinística
Durante a inspeção dos dados brutos, identificou-se que o CSV passou por uma reexportação em localidade PT-BR (Excel/Planilhas): pontos decimais de números em ponto flutuante IEEE-754 foram interpretados ou removidos e reformatados com `.` como separador de milhar (ex.: `8.223.656.799.545.360`, `2.318.619.999.999.990`, `82.259.725.165.313`, `14.544`), enquanto sentinelas (`-1`, `-1.0`), zeros (`0.0`), valores curtos (`0.01`, `0.12`) e três floats de upload (`180262572.8`, `97120375.2`, `719430345.6`) permaneceram com um único ponto decimal não-milhar.

O módulo `src/preprocessing.py` corrige essa corrupção de forma determinística e auditável:
- **Sentinelas**: linhas contendo `-1`, `-1.0` ou strings vazias em qualquer uma das 5 variáveis foram removidas (**7 linhas removidas**, restando **7.080 linhas válidas**).
- **Perda de pacotes (`packet_loss_percent`)**: `"0.0"` mapeia para `0.0`; demais strings têm os pontos removidos e são escaladas por $10^{-16}$ (`int(digits) / 1e16`), recuperando percentuais entre $0\%$ e $7{,}56\%$ (`packet_loss_frac` $\in [0, 0{,}07564]$).
- **Throughput (download e upload)**: floats exatos não corrompidos (`count('.') == 1` com parte fracionária $\ne 3$ dígitos) são convertidos diretamente com `float(s)`. Para os demais, constrói-se a mantissa `0.<dígitos>`: valores acima de 1 Gbps (`client05` com prefixo `10`/`11` e `client11` com prefixo `13`/`14` quando `packet_loss_percent == "0.0"`) são escalados por $10^{10}$ bps, e os demais por $10^{9}$ bps.
- **RTT (download e upload)**:
  1. No **1º passo**, floats exatos (`0.01`, `0.12`) e strings no formato `XXX.YYY` (`count('.') == 1` com 3 casas, correspondendo a microssegundos `int(digits)/1e6`) formam a mediana de referência por par `(cliente, servidor)` (com *fallback* para mediana do cliente e global).
  2. No **2º passo**, inteiros sem ponto, strings com $\ge 4$ pontos e valores `XXX.YYY` discrepantes ($>3\times$ da referência) têm sua escala recuperada escolhendo o candidato $0{,}\text{dígitos} \times 10^k$ ($k \in \{0, -1, -2\}$) mais próximo da mediana de referência do par `(cliente, servidor)` em escala logarítmica.

Faixas obtidas após a limpeza (`ndt_tests_limpo.csv`):
- `download_throughput_mbps`: $[100{,}15,\; 1469{,}24]$ Mbps
- `upload_throughput_mbps`: $[97{,}12,\; 1087{,}90]$ Mbps
- `rtt_download_sec`: $[0{,}00115,\; 0{,}39805]$ s
- `rtt_upload_sec`: $[0{,}00158,\; 0{,}36023]$ s
- `packet_loss_frac`: $[0{,}0,\; 0{,}07564]$

---

## 4. Análise Exploratória de Dados — EDA (`src/eda.py`)

### Estatísticas Globais (`outputs/tables/eda_overall.csv`, $n = 7.080$)

| Variável | Média | Mediana | Desvio Padrão | q10 | q90 | q95 | q99 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `download_throughput_mbps` | 679,80 | 791,86 | 294,82 | 174,81 | 932,84 | 997,08 | 1397,29 |
| `upload_throughput_mbps` | 563,71 | 588,34 | 280,75 | 183,13 | 923,04 | 973,38 | 1085,85 |
| `rtt_download_sec` | 0,0380 | 0,0110 | 0,0604 | 0,0038 | 0,1200 | 0,2181 | 0,2323 |
| `rtt_upload_sec` | 0,0374 | 0,0109 | 0,0611 | 0,0034 | 0,1198 | 0,2198 | 0,2365 |
| `packet_loss_frac` | 0,00443 | 0,00097 | 0,00793 | 0,00000 | 0,01146 | 0,01813 | 0,03799 |

### Justificativa da Escolha dos Quantis
Em redes de computadores, médias isoladas ocultam eventos extremos e assimetrias severas:
- **`q90`, `q95` e `q99` (cauda superior)**: essenciais para **RTT** e **perda de pacotes**, pois capturam picos de latência (*tail latency*, afetados por congestionamento ou rotas intercontinentais — note como o RTT mediano global é ~11 ms, mas o `q95` salta para ~218 ms!) e surtos de perda. No throughput, `q90`/`q99` indicam a capacidade de pico próxima à saturação do enlace (~933 a 1397 Mbps).
- **`q10` e `q25` (cauda inferior)**: fundamentais para **throughput**, identificando degradações graves de banda (ex.: 10% piores testes de download caem abaixo de ~175 Mbps).

### Comparação entre Clientes e Servidores (`eda_by_client.csv`, `eda_by_server.csv`)
- **Entre servidores**: nota-se claramente dois regimes de rede. Os servidores `server01`, `server02`, `server03` e `server07` apresentam baixa latência (mediana de RTT de download entre 9,0 e 11,0 ms) e alto throughput médio (~738 a 758 Mbps). Já `server04`, `server05` e `server06` exibem latências ~10× maiores (mediana ~118–119 ms, `q90` ~224–228 ms) e throughput médio menor (~459 a 493 Mbps), indicando servidores geograficamente distantes. O `server07` concentra mais da metade das medições (3.744 de 7.080).
- **Entre clientes e escolha dos dois clientes selecionados**: foram selecionados **`client08`** ($n=625$) e **`client13`** ($n=644$) por possuírem amostras grandes e comportamentos diametralmente opostos:
  - **`client08`**: enlace de altíssima capacidade (mediana de download **910,37 Mbps** e upload **970,43 Mbps**), porém com **alta variabilidade e multimodalidade** ($\sigma_{\text{dl}} = 246{,}68$ Mbps; RTT download com média $45{,}7$ ms vs mediana $10{,}8$ ms e `q99` $= 221{,}0$ ms), pois se conecta a servidores próximos e distantes e apresenta mudança de regime ao longo do mês.
  - **`client13`**: enlace **estável, unimodal e assimétrico** (download com média **593,93 Mbps**, $\sigma = 22{,}02$ Mbps; upload ~metade do download, média **296,74 Mbps**, $\sigma = 26{,}39$ Mbps; RTT download baixo e muito concentrado em $11{,}47 \pm 2{,}74$ ms, `q99` $= 16{,}0$ ms).

### Modelos Paramétricos Candidatos
Com base na natureza física das variáveis e nos gráficos exploratórios (`outputs/figures/eda/`):
- **Throughput (Download e Upload)**: variáveis estritamente positivas ($y > 0$) $\rightarrow$ **Gamma**$(k, \beta)$ na parametrização *(shape, rate)*, conforme Seção 4.3 do enunciado.
- **RTT (Download e Upload)**: modelado por **Normal**$(\mu, \sigma^2)$, conforme especificado na Seção 4.1 do enunciado.
- **Fração de Perda de Pacotes**: proporção em $[0, 1]$ convertida em contagem $X_t = \text{round}(n_t \cdot p_t)$ com número fixo $n_t = 1000$ pacotes $\rightarrow$ **Binomial**$(n_t=1000, p)$, conforme Seção 4.2.

---

## 5. Máxima Verossimilhança — MLE (`src/mle.py`)

Resultados completos em `outputs/tables/mle_estimates.csv` e diagnósticos em `outputs/figures/mle/`:

| Cliente | Variável | Modelo | $\hat{\theta}_1$ | $\hat{\theta}_2$ | Log-Verossimilhança | Estatística KS |
| :--- | :--- | :--- | :--- | :--- | ---: | ---: |
| `client08` | `download_throughput_mbps` | Gamma$(k,\beta)$ | $k = 5{,}2922$ | $\beta = 0{,}006542\text{ Mbps}^{-1}$ | $-4509{,}73$ | $0{,}3240$ |
| `client08` | `upload_throughput_mbps` | Gamma$(k,\beta)$ | $k = 6{,}2351$ | $\beta = 0{,}007711\text{ Mbps}^{-1}$ | $-4464{,}70$ | $0{,}2699$ |
| `client08` | `rtt_download_sec` | Normal$(\mu,\sigma^2)$ | $\mu = 0{,}045671$ | $\sigma^2 = 0{,}004034$ | $+836{,}00$ | $0{,}3702$ |
| `client08` | `rtt_upload_sec` | Normal$(\mu,\sigma^2)$ | $\mu = 0{,}040777$ | $\sigma^2 = 0{,}003855$ | $+850{,}17$ | $0{,}4100$ |
| `client08` | `packet_loss_frac` | Binomial$(1000,p)$ | $p = 0{,}009632$ | $n_t = 1000$ | $-5051{,}98$ | $0{,}5219$ |
| `client13` | `download_throughput_mbps` | Gamma$(k,\beta)$ | $k = 348{,}7817$ | $\beta = 0{,}587241\text{ Mbps}^{-1}$ | $-3141{,}13$ | $0{,}4024$ |
| `client13` | `upload_throughput_mbps` | Gamma$(k,\beta)$ | $k = 208{,}1283$ | $\beta = 0{,}701393\text{ Mbps}^{-1}$ | $-2860{,}07$ | $0{,}3720$ |
| `client13` | `rtt_download_sec` | Normal$(\mu,\sigma^2)$ | $\mu = 0{,}011473$ | $\sigma^2 = 7{,}519\times 10^{-6}$ | $+2885{,}18$ | $0{,}1487$ |
| `client13` | `rtt_upload_sec` | Normal$(\mu,\sigma^2)$ | $\mu = 0{,}012750$ | $\sigma^2 = 8{,}861\times 10^{-6}$ | $+2832{,}32$ | $0{,}1962$ |
| `client13` | `packet_loss_frac` | Binomial$(1000,p)$ | $p = 0{,}009671$ | $n_t = 1000$ | $-4985{,}15$ | $0{,}6273$ |

*(Observação: os gráficos `mle_fit_*.png` e `mle_qq_*.png` mostram claramente que para o `client13` a Normal captura bem o centro do RTT [KS = 0,149], enquanto no `client08` a presença de clusters de servidores distintos gera afastamento nas caudas do QQ-plot; para perda de pacotes, a Binomial subestima a dispersão observada por haver muitos zeros e valores altos ocasionais — superdispersão).*

---

## 6. Inferência Bayesiana Conjugada (`src/bayesian.py`)

Cada cliente selecionado foi ordenado cronologicamente e dividido em **70% treino** (`client08`: $n=437$; `client13`: $n=450$) e **30% teste** (`client08`: $n=188$; `client13`: $n=194$).

### Modelos, Priors e Equações Utilizadas
1. **RTT — Normal–Normal** ($\sigma^2 = \hat{\sigma}^2_{\text{MLE, treino}}$):
   - *Prior* fracamente informativa: $\mu \sim \mathcal{N}(\mu_0 = 0{,}05\text{ s},\; \tau_0^2 = 0{,}01\text{ s}^2)$ ($\tau_0 = 0{,}10\text{ s}$).
   - *Posterior*: $\mu \mid \mathbf{r} \sim \mathcal{N}(\mu_n, \tau_n^2)$, com $\tau_n^2 = (1/\tau_0^2 + n/\sigma^2)^{-1}$ e $\mu_n = \tau_n^2(\mu_0/\tau_0^2 + n\bar{r}/\sigma^2)$.
   - *Preditiva Posterior*: $R_{\text{novo}} \mid \mathbf{r} \sim \mathcal{N}(\mu_n,\; \sigma^2 + \tau_n^2)$.
2. **Perda de Pacotes — Beta–Binomial** ($n_t = n_\star = 1000$):
   - *Prior* não informativa uniforme: $p \sim \text{Beta}(a_0 = 1,\; b_0 = 1)$.
   - *Posterior*: $p \mid D \sim \text{Beta}(a_n, b_n)$, com $a_n = a_0 + x_{\text{tot}}$ e $b_n = b_0 + (n_{\text{tot}} - x_{\text{tot}})$.
   - *Preditiva Posterior*: $X_{\text{novo}} \mid D \sim \text{Beta-Binomial}(n_\star, a_n, b_n)$, com $\mathbb{E}[X_{\text{novo}}/n_\star \mid D] = \frac{a_n}{a_n+b_n}$ e $\text{Var}[X_{\text{novo}} \mid D] = n_\star \frac{a_n b_n (a_n+b_n+n_\star)}{(a_n+b_n)^2(a_n+b_n+1)}$.
3. **Throughput — Gama–Gama** ($k = \hat{k}_{\text{MLE, treino}}$):
   - *Prior* conjugada fracamente informativa na taxa: $\beta \sim \text{Gamma}(a_0 = 1,\; b_0 = 1)$.
   - *Posterior*: $\beta \mid \mathbf{y} \sim \text{Gamma}(a_n, b_n)$, com $a_n = a_0 + n k$ e $b_n = b_0 + \sum_{i=1}^n y_i$.
   - *Preditiva Posterior* (Beta-prime escalada): $\mathbb{E}[Y_{\text{novo}} \mid \mathbf{y}] = \frac{k\,b_n}{a_n - 1}$ e $\text{Var}[Y_{\text{novo}} \mid \mathbf{y}] = \frac{k(k + a_n - 1)b_n^2}{(a_n - 1)^2(a_n - 2)}$.

### Preditiva Posterior vs Conjunto de Teste (`outputs/tables/bayesian_results.csv`)

| Cliente | Variável | Modelo | Média Pred. | Média Teste | Var. Pred. | Var. Teste | Erro Rel. Média |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| `client08` | `download_throughput_mbps` | Gama–Gama | 897,23 | 603,88 | 15.490,99 | 114.740,91 | 48,58% |
| `client08` | `upload_throughput_mbps` | Gama–Gama | 915,40 | 560,42 | 26.026,84 | 66.753,63 | 63,34% |
| `client08` | `rtt_download_sec` | Normal–Normal | 0,04765 | 0,04108 | 0,00470 | 0,00250 | 16,00% |
| `client08` | `rtt_upload_sec` | Normal–Normal | 0,04132 | 0,03952 | 0,00440 | 0,00261 | 4,56% |
| `client08` | `packet_loss_frac` | Beta–Binomial | 0,01256 | 0,00283 | $1{,}24\times 10^{-5}$ | $2{,}66\times 10^{-5}$ | 343,87% |
| `client13` | `download_throughput_mbps` | Gama–Gama | **594,11** | **593,53** | 1.153,33 | 466,78 | **0,10%** |
| `client13` | `upload_throughput_mbps` | Gama–Gama | **296,49** | **297,32** | 440,86 | 503,26 | **0,28%** |
| `client13` | `rtt_download_sec` | Normal–Normal | **0,01148** | **0,01147** | $7{,}78\times 10^{-6}$ | $6{,}98\times 10^{-6}$ | **0,09%** |
| `client13` | `rtt_upload_sec` | Normal–Normal | **0,01279** | **0,01266** | $8{,}74\times 10^{-6}$ | $9{,}22\times 10^{-6}$ | **1,06%** |
| `client13` | `packet_loss_frac` | Beta–Binomial | 0,00987 | 0,00921 | $9{,}80\times 10^{-6}$ | $1{,}58\times 10^{-4}$ | 7,16% |

### Discussão: MLE vs Bayes e Previsão no Teste
- **Efeito da *prior* (MLE vs Bayes no treino, `mle_vs_bayes.csv`)**: como o tamanho amostral do treino é grande ($n = 437$ para `client08` e $n = 450$ para `client13`, com $n_{\text{tot}} \ge 437.000$ pacotes no modelo Beta–Binomial), a precisão dos dados domina amplamente a *prior* fracamente informativa. Consequentemente, todas as estimativas pontuais bayesianas $\mathbb{E}[\theta \mid \text{treino}]$ diferem do $\hat{\theta}_{\text{MLE}}$ por **menos de 0,023%** (ex.: $\mu_n = 0{,}0476491$ vs $\hat{\mu}_{\text{MLE}} = 0{,}0476466$ em `client08` RTT download).
- **Estacionariedade vs Mudança de Regime**: no **`client13`**, cujo comportamento é estacionário ao longo do mês, a previsão Bayesiana foi extremamente precisa (erros relativos de apenas **0,09% a 1,06%** para throughput e RTT, e variâncias preditivas próximas às reais). Já no **`client08`**, houve queda acentuada do throughput no último terço do mês (média de download caiu de ~897 Mbps no treino para ~604 Mbps no teste, e perda média de 1,26% para 0,28%), violando a hipótese IID estacionária e explicando os desvios preditivos.
- **Superdispersão na perda de pacotes**: na variável `packet_loss_frac`, a variância real no teste é maior que a variância preditiva Beta–Binomial (ex. `client13`: $1{,}58\times 10^{-4}$ vs $9{,}80\times 10^{-6}$), pois a probabilidade de perda $p_t$ varia entre sessões individuais (mistura de regimes e excesso de zeros), gerando variância extra-binomial.

---

## 7. Segunda Parte: Testes de Razão de Verossimilhança — LRT (`src/hypothesis_testing.py`)

Comparamos `client08` ($A$, $n_A = 625$) vs `client13` ($B$, $n_B = 644$), total $n = 1269$, ao nível de significância $\alpha = 0{,}05$ ($\chi^2_{1,\,0{,}95} = 3{,}8415$).

### 7.1 Derivação do LRT Gama–Gama para Throughput (Seção 6.1)
Assumindo $Y_{gi} \mid \beta_g \stackrel{\text{iid}}{\sim} \text{Gamma}(k, \beta_g)$ com $k > 0$ conhecido (estimado por MLE conjunta) e densidade $f(y \mid \beta_g) = \frac{\beta_g^k}{\Gamma(k)} y^{k-1} e^{-\beta_g y}$:

1. **Verossimilhança sob $H_0 : \beta_A = \beta_B = \beta$**:
   $$L_0(\beta) = \prod_{g \in \{A,B\}} \prod_{i=1}^{n_g} \frac{\beta^k}{\Gamma(k)} y_{gi}^{k-1} e^{-\beta y_{gi}} = \frac{\beta^{n k}}{\Gamma(k)^n} \left(\prod_{g,i} y_{gi}^{k-1}\right) \exp\!\left(-\beta n \bar{Y}\right)$$
   Maximizando em $\beta$, obtém-se $\hat{\beta} = \frac{k}{\bar{Y}}$, onde $\bar{Y} = \frac{n_A \bar{Y}_A + n_B \bar{Y}_B}{n}$.

2. **Verossimilhança sob $H_1 : \beta_A \ne \beta_B$**:
   $$L_1(\beta_A, \beta_B) = \frac{\beta_A^{n_A k} \beta_B^{n_B k}}{\Gamma(k)^n} \left(\prod_{g,i} y_{gi}^{k-1}\right) \exp\!\left(-\beta_A n_A \bar{Y}_A - \beta_B n_B \bar{Y}_B\right)$$
   Os MLEs individuais são $\hat{\beta}_A = \frac{k}{\bar{Y}_A}$ e $\hat{\beta}_B = \frac{k}{\bar{Y}_B}$.

3. **Estatística $-2\log\Lambda$**:
   Note que os termos exponenciais valem $\exp(-nk)$ tanto em $L_0(\hat{\beta})$ quanto em $L_1(\hat{\beta}_A, \hat{\beta}_B)$, e os fatores em $\Gamma(k)$ e $y_{gi}^{k-1}$ se cancelam na razão $\Lambda = \frac{L_0(\hat{\beta})}{L_1(\hat{\beta}_A, \hat{\beta}_B)}$:
   $$\Lambda = \frac{\hat{\beta}^{nk}}{\hat{\beta}_A^{n_A k}\hat{\beta}_B^{n_B k}} = \left(\frac{\bar{Y}_A}{\bar{Y}}\right)^{n_A k}\left(\frac{\bar{Y}_B}{\bar{Y}}\right)^{n_B k}$$
   Logo:
   $$W = -2\log\Lambda = 2k\left[n_A \log\!\left(\frac{\bar{Y}}{\bar{Y}_A}\right) + n_B \log\!\left(\frac{\bar{Y}}{\bar{Y}_B}\right)\right]$$

### 7.2 Derivação do LRT Normal–Normal para RTT (Seção 6.2)
Assumindo $Y_{gi} \mid \mu_g \stackrel{\text{iid}}{\sim} \mathcal{N}(\mu_g, \sigma^2)$ com $\sigma^2 > 0$ conhecida ($\hat{\sigma}^2_{\text{MLE}}$ conjunta):

1. **Verossimilhança sob $H_0 : \mu_A = \mu_B = \mu$**:
   $$L_0(\mu) = (2\pi\sigma^2)^{-n/2} \exp\!\left(-\frac{1}{2\sigma^2}\sum_{g \in \{A,B\}}\sum_{i=1}^{n_g} (y_{gi} - \mu)^2\right), \quad \hat{\mu} = \bar{Y}$$
2. **Verossimilhança sob $H_1 : \mu_A \ne \mu_B$**:
   $$L_1(\mu_A, \mu_B) = (2\pi\sigma^2)^{-n/2} \exp\!\left(-\frac{1}{2\sigma^2}\left[\sum_{i=1}^{n_A}(y_{Ai}-\mu_A)^2 + \sum_{i=1}^{n_B}(y_{Bi}-\mu_B)^2\right]\right), \quad \hat{\mu}_g = \bar{Y}_g$$
3. **Estatística $-2\log\Lambda$**:
   Usando a decomposição $\sum_{i=1}^{n_g}(y_{gi} - \bar{Y})^2 = \sum_{i=1}^{n_g}(y_{gi} - \bar{Y}_g)^2 + n_g(\bar{Y}_g - \bar{Y})^2$, a diferença nas somas de quadrados reduz-se a:
   $$W = -2\log\Lambda = \frac{1}{\sigma^2}\left[n_A(\bar{Y}_A - \bar{Y})^2 + n_B(\bar{Y}_B - \bar{Y})^2\right]$$
   Como $\bar{Y}_A - \bar{Y} = \frac{n_B}{n_A+n_B}(\bar{Y}_A - \bar{Y}_B)$ e $\bar{Y}_B - \bar{Y} = -\frac{n_A}{n_A+n_B}(\bar{Y}_A - \bar{Y}_B)$:
   $$W = \frac{1}{\sigma^2}\frac{n_A n_B (n_B + n_A)}{(n_A+n_B)^2}(\bar{Y}_A - \bar{Y}_B)^2 = \frac{1}{\sigma^2}\frac{n_A n_B}{n_A + n_B}(\bar{Y}_A - \bar{Y}_B)^2$$

### 7.3 Resultados Numéricos Obtidos (`outputs/tables/lrt_results.csv`, $\alpha = 0{,}05$)

| Variável | Modelo LRT | $\bar{Y}_A$ (`client08`) | $\bar{Y}_B$ (`client13`) | Parâm. fixo conjunto | $W_{\text{obs}}$ | $\chi^2_{1,\,0{,}95}$ | Valor-$p$ | Decisão |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| `download_throughput_mbps` | Gama–Gama | 808,99 | 593,93 | $k = 8{,}4107$ | **254,12** | 3,8415 | $3{,}28\times 10^{-57}$ | **Rejeita $H_0$** |
| `upload_throughput_mbps` | Gama–Gama | 808,62 | 296,74 | $k = 3{,}2245$ | **992,17** | 3,8415 | $9{,}06\times 10^{-218}$ | **Rejeita $H_0$** |
| `rtt_download_sec` | Normal–Normal | 0,04567 | 0,01147 | $\sigma^2 = 0{,}002283$ | **162,50** | 3,8415 | $3{,}22\times 10^{-37}$ | **Rejeita $H_0$** |
| `rtt_upload_sec` | Normal–Normal | 0,04078 | 0,01275 | $\sigma^2 = 0{,}002099$ | **118,68** | 3,8415 | $1{,}23\times 10^{-27}$ | **Rejeita $H_0$** |

Em todos os testes, $W_{\text{obs}} \gg 3{,}8415$, rejeitando $H_0$ com fortíssima evidência estatística: `client08` e `client13` operam sob taxas médias de throughput e latências RTT significativamente diferentes. Os valores de $W_{\text{obs}}$ obtidos pelas fórmulas fechadas foram validados numericamente contra $-2(\ell_0 - \ell_1)$ com concordância exata ($<10^{-6}$).

---

## 8. Uso de Ferramentas de IA

*(Nota transparente de execução: o usuário solicitou o uso do modelo Claude Opus 5.5, porém esse modelo não está disponível neste ambiente; portanto, todo o código e esta documentação foram desenvolvidos com o agente Antigravity utilizando o modelo ativo do ambiente.)*

O assistente de IA auxiliou em todas as etapas do projeto:
1. **Diagnóstico e engenharia de dados**: detecção do padrão de corrupção decimal em estilo PT-BR no CSV bruto e construção do decodificador determinístico em `src/preprocessing.py`.
2. **Modularização estatística e matemática**: implementação limpa dos estimadores MLE, das equações conjugadas Normal–Normal, Beta–Binomial e Gama–Gama (incluindo cálculo numericamente estável em log-espaço da preditiva Beta-prime escalada), além da verificação cruzada entre as fórmulas fechadas de LRT e a razão direta $-2(\ell_0 - \ell_1)$.
3. **Visualização, relatório e interpretação**: criação de todos os gráficos diagnósticos em `matplotlib` puro, elaboração do relatório completo ([RELATORIO.md](RELATORIO.md) / [RELATORIO.html](RELATORIO.html)) e interpretação estatística dos fenômenos observados nos dados reais (multimodalidade por servidor, não-estacionariedade temporal do `client08` e superdispersão na perda de pacotes).

- **Repositório GitHub:** [https://github.com/Joao-Ricardo-S-Magalhaes/Projeto-Final-Probest](https://github.com/Joao-Ricardo-S-Magalhaes/Projeto-Final-Probest)
