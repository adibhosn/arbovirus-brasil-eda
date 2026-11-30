# Gravidade da dengue: Rede Bayesiana → Rede Neural, com auditoria de equidade

Base: *Arbovirus clinical data, Brazil, 2013–2020* (SINAN; Sampaio et al., 2022), arquivo já limpo no pipeline principal do repositório (sem cabeçalhos repetidos, anos fora de 2013–2020 e duplicatas). Scripts em `gravidade/`, executados na ordem `01` → `05`, com `random_state = 42` em todas as etapas aleatórias. Tabelas completas em `gravidade/resultados/`.

## 0. Desfecho de gravidade usado e por quê

O arquivo pré-processado pelos autores **não contém sinais de alarme, a classificação de dengue grave nem plaquetas**: a classificação final foi reduzida a "Dengue". Os desfechos de gravidade disponíveis são:

- **Internação** (`HOSPITALIZ`): 96.728 internações entre 2.605.102 casos confirmados com a informação preenchida (3,7%). É o **desfecho do modelo**.
- **Óbito por dengue** (`EVOLUCAO = 2`): 565 óbitos entre 3.998.864 casos com evolução conhecida (0,014%). É raro demais para treinar um modelo, então aparece só na análise exploratória.

Para usar sinais de alarme e dengue grave, seria preciso partir do arquivo bruto `dengue.csv` do mesmo dataset, ou do SINAN/DATASUS, que traz a classificação original e os campos de alarme.

A codificação de sexo, antes não confirmada, foi resolvida pelo cruzamento com gestação: todas as gestantes têm `CS_SEXO = 0`, logo 0 = feminino e 1 = masculino (2 e 9 = ignorado).

---

## 1. Achados da análise exploratória (`01_eda.py`)

População dos desfechos: 4.302.834 casos confirmados de dengue. Os intervalos são IC 95% de Wilson.

### 1.1 Sexo e gestação

![Sexo e gestação](figuras/01_sexo_gestacao.png)

| | Feminino | Masculino | Qui-quadrado |
|---|---|---|---|
| Casos | 2.400.653 (55,8%) | 1.895.427 (44,0%) | — |
| Internação | 3,67% (3,64–3,70) | 3,77% (3,73–3,80) | p = 9,5×10⁻⁵ |
| Letalidade | 0,013% (0,011–0,014) | 0,016% (0,014–0,018) | p = 0,004 |

- **Diferença pequena no geral.** Por ter milhões de casos, o teste dá significativo mesmo com 0,1 ponto percentual de diferença.
- **A faixa etária pesa muito mais que o sexo.** A internação tem forma de U: 7% abaixo de 2 anos, cerca de 3% entre 20 e 39 e 11–12% a partir de 80. Entre 20 e 39 anos as mulheres internam mais (3,06% contra 2,79%); a partir de 60, os homens (80+: 12,5% contra 10,8%). A letalidade dos homens com 60–79 anos é cerca de o dobro da das mulheres (0,072% contra 0,037%).
- **Gestantes** (mulheres de 10 a 49 anos com gestação informada): internação de **6,76%** (6,40–7,14) contra **3,29%** (3,24–3,33) nas não gestantes, p < 10⁻¹³⁰. Na letalidade, a diferença não é significativa (4 óbitos entre gestantes, p = 0,38). A gestação está "ignorada" em 21,9% das mulheres de 10 a 49 anos.

Os sinais de alarme e a dengue grave, pedidos no plano, não puderam ser analisados porque não existem no arquivo (seção 0).

### 1.2 Raça/cor: distribuição e qualidade do registro

![Registro de raça/cor](figuras/01_raca_registro.png)

- **Distribuição** (todas as notificações): parda 33,8%, branca 27,4%, preta 3,6%, amarela 0,7%, indígena 0,2%, **ignorado 34,2%**.
- **Por ano:** o "ignorado" fica em 39–43% de 2013 a 2016 e cai para cerca de 25% a partir de 2017, ano da Portaria MS nº 344/2017, que tornou obrigatório o quesito raça/cor. Em 2020 está em 15,8%.
- **Onde se concentra:** a fração da variância do "ignorado" explicada (η²) é de 0,04 pelo ano, 0,07 pela UF, **0,33 pelo município** e **0,42 pela unidade notificadora**. Ou seja, o não-preenchimento depende sobretudo de *quem* notifica. Entre unidades com 100 ou mais notificações, a mediana de "ignorado" é 11%, mas 10% delas passam de 71%.

![Mapa de faltantes](figuras/01_mapa_faltantes.png)

### 1.3 Raça/cor: gravidade e letalidade

![Desfechos por raça/cor](figuras/01_raca_desfechos.png)

| Raça/cor | Internação (IC 95%) | Letalidade (IC 95%) | % internação ignorada |
|---|---|---|---|
| Branca | 3,67% (3,63–3,71) | 0,017% (0,015–0,019) | 31,5% |
| Preta | 3,64% (3,53–3,76) | 0,022% (0,016–0,031) | 38,1% |
| Parda | 5,03% (4,98–5,08) | 0,017% (0,015–0,019) | 36,8% |
| Amarela | 4,54% (4,25–4,85) | 0,025% (0,012–0,052) | 37,0% |
| Indígena | **5,56%** (4,98–6,22) | 0,021% (0,006–0,076) | 48,4% |
| Ignorado | 2,36% (2,33–2,40) | 0,008% (0,007–0,010) | 48,0% |

- **Internação:** há diferença entre os grupos (qui-quadrado = 1.989, p ≈ 0). Indígenas e pardos aparecem como os mais afetados.
- **Letalidade:** sem diferença detectável entre as categorias preenchidas (p = 0,51). Os intervalos são largos para amarela e indígena.
- **O próprio desfecho falta de forma desigual:** a internação está "ignorada" em 31,5% dos brancos e em 48,4% dos indígenas.

### 1.4 A associação raça/cor → desfecho se mantém após ajuste?

Regressão logística com referência na raça branca. Covariáveis: faixa etária e sexo (M1), UF e ano (M2) e escolaridade (M3). No óbito, por haver poucos eventos, a região substitui a UF.

![Odds ratios](figuras/01_raca_odds_ratios.png)

| OR de internação | M0 bruto | M1 + idade, sexo | M2 + UF, ano | M3 + escolaridade |
|---|---|---|---|---|
| Preta | 0,99 (0,96–1,03) | 1,03 (1,00–1,07) | **0,82** (0,79–0,85) | 0,82 (0,79–0,85) |
| Parda | **1,39** (1,37–1,41) | 1,43 (1,41–1,45) | **0,88** (0,87–0,90) | 0,89 (0,87–0,90) |
| Amarela | 1,25 (1,17–1,34) | 1,27 (1,19–1,36) | 0,88 (0,82–0,95) | 0,89 (0,83–0,95) |
| Indígena | **1,55** (1,38–1,74) | 1,57 (1,40–1,77) | 1,04 (0,92–1,17) | 1,05 (0,93–1,19) |
| Ignorado | 0,64 (0,62–0,65) | 0,65 (0,64–0,66) | 0,49 (0,48–0,50) | 0,51 (0,50–0,52) |

- **O excesso de internação entre pardos e indígenas desaparece ou se inverte quando se ajusta por UF e ano.** O OR dos pardos passa de 1,39 para 0,88, e o dos indígenas de 1,55 para 1,04 (sem significância). A diferença bruta vem de *onde* e *quando* as pessoas foram notificadas: a composição racial muda entre estados e entre epidemias, e as taxas de internação também.
- **Escolaridade, a única variável socioeconômica individual disponível, quase não muda os ORs** depois de M2.
- Não havia dados socioeconômicos de território (IDH, saneamento, renda) para ajustar além da UF. O município tem cerca de 4,6 mil categorias e não entrou como efeito fixo.
- **Óbito:** nenhum OR por raça/cor é significativo em nenhum modelo. A raça preta tem OR de cerca de 1,35–1,45, no limite da significância em M1 (p = 0,051) e não em M2, com só 32 óbitos.

### 1.5 Perfil dos registros com raça/cor ignorada

| | Ignorado | Preenchido | SMD |
|---|---|---|---|
| % escolaridade ignorada | 88,7 | 41,2 | **1,15** |
| % notificados de 2013 a 2016 | 72,7 | 52,5 | **0,43** |
| % ficha clínica preenchida | 38,7 | 52,3 | −0,28 |
| % internação ignorada | 51,1 | 39,5 | 0,23 |
| % região Sudeste | 61,6 | 49,7 | 0,24 |
| % região Sul | 1,7 | 8,8 | −0,33 |
| Idade média | 32,5 | 32,4 | 0,01 |
| % feminino | 55,1 | 55,6 | −0,01 |

Os registros com raça/cor ignorada **não diferem em idade ou sexo**, mas são notificações de pior qualidade geral: faltam escolaridade, ficha clínica e internação, e se concentram nos anos anteriores à portaria e no Sudeste. O V de Cramér confirma que a raça/cor se associa mais a escolaridade (0,25) e região (0,20) do que ao desfecho (internação: 0,10).

![V de Cramér](figuras/01_cramers_v.png)

---

## 2. Justificativa da exclusão de raça/cor do modelo

A exclusão **não** se apoia na ausência de diferença entre os grupos: as taxas brutas de internação diferem, e indígenas e pardos aparecem mais afetados. Os motivos são estes:

1. **Raça/cor funciona como marcador de determinantes sociais e territoriais, não como causa biológica.** Na seção 1.4, o excesso de risco dos pardos (OR 1,39) e dos indígenas (OR 1,55) desaparece ou se inverte quando se ajusta só por UF e ano de notificação. Uma variável cujo efeito muda de sinal ao controlar o território está carregando informação de acesso, moradia e contexto epidemiológico. Num modelo, esse papel é melhor cumprido pelas variáveis de território (região, ano), que entram diretamente.
2. **O registro é de baixa qualidade e desigual.** 34% das notificações não têm raça/cor; o não-preenchimento é explicado sobretudo pela unidade notificadora (η² = 0,42) e mudou com a Portaria 344/2017. Os registros "ignorados" diferem sistematicamente dos preenchidos (seção 1.5). Um modelo que usasse raça/cor aprenderia, em boa parte, padrões de preenchimento de cada unidade.
3. **Há risco de reproduzir desigualdades de acesso.** O desfecho, internação, também depende de acesso a leito. Se um grupo interna menos por falta de acesso, um modelo com raça/cor aprende a atribuir-lhe menos risco e realimenta a desigualdade. Esse é o mecanismo descrito por Obermeyer et al. (2019) para um algoritmo que usava custo como proxy de necessidade.
4. **A literatura recomenda cautela.** Vyas, Eisenstein e Jones (2020) mostram como "correções por raça" em algoritmos clínicos podem desviar recursos de grupos minoritários; Rajkomar et al. (2018) e Paulus e Kent (2020) recomendam avaliar explicitamente a equidade, em vez de supor que incluir raça melhora o modelo; o TRIPOD+AI (Collins et al., 2024) pede que o desempenho seja reportado por subgrupo. Por isso a raça/cor fica fora das features e volta na auditoria (seção 5).
5. **É dado sensível pela LGPD.** A Lei nº 13.709/2018 classifica a origem racial ou étnica como dado pessoal sensível (art. 5º, II), com tratamento restrito (art. 11). Excluí-la das features e usá-la apenas para auditoria segue o princípio da necessidade.

---

## 3. Arquitetura RB → RN

### 3.1 Pré-processamento (`02_preprocessamento.py`)

- **População:** casos confirmados de dengue com ficha clínica preenchida e internação conhecida, de 2015 a 2020. São **1.535.376 casos**, com 3,64% de internação.
- **Divisão temporal antes de qualquer ajuste:**

| Conjunto | Período | Registros | Internação |
|---|---|---|---|
| Treino | 2015–2019 | 994.398 | 3,82% |
| Validação | 2015–2019, 15% estratificado | 175.482 | 3,82% |
| Teste | 2020 | 365.496 | 3,06% |

- **28 features, todas discretas e com cortes fixos** (nada é ajustado aos dados):
  - sexo, gestação (sim, não, não se aplica, ignorado);
  - faixa etária (<2, 2–9, 10–19, 20–39, 40–59, 60–79, 80+, ignorado);
  - escolaridade (grupos), região, trimestre;
  - dias entre sintoma e notificação (0–1, 2–3, 4–6, 7+, ignorado);
  - 14 sintomas e 7 comorbidades.
- **"Ignorado" é categoria própria;** nada é imputado.
- **Fora das features:**
  - raça/cor, guardada numa coluna separada e usada só na etapa 5;
  - exames, evolução, encerramento, dados de investigação, classificação final, identificadores e ano, por vazamento ou por serem posteriores à notificação.

### 3.2 Rede Bayesiana (`03_rede_bayesiana.py`)

- **Estrutura:** `HillClimbSearch` com BIC no treino inteiro.
  - **Restrições de conhecimento:** nenhuma aresta aponta para sexo ou faixa etária; as arestas sexo → gestação e gestação → internação são obrigatórias.
  - **Número máximo de pais:** foi escolhido na validação. Com 3, a AUC foi 0,672; com 5, 0,712; com 7, 0,711. Ficou em 5.
- **Parâmetros:** `BayesianEstimator` com priori BDeu (tamanho amostral equivalente = 10).
- **Probabilidades:**
  - calculadas pelo cobertor de Markov da internação; o desfecho nunca entra como evidência;
  - no treino, fora da amostra (*out-of-fold*), com 5 folds;
  - na validação e no teste, com a rede ajustada no treino inteiro.
- **Resultado:** 124 arestas.
  - Pais da internação: **leucopenia, vômito, dias até a notificação, gestação e região**.
  - Filho: **doença renal**, que traz ao cobertor ácido-péptica, hepatopatia e dor nas costas.
  - Sozinha, a rede tem AUC de 0,712 na validação e 0,665 no teste.

![Cobertor de Markov](figuras/03_grafo_cobertor.png)

O grafo completo está em [figuras/03_grafo_rb.png](figuras/03_grafo_rb.png).

### 3.3 Rede Neural (`04_rede_neural.py`)

- **Arquitetura:** MLP com camadas ocultas de 64 e 32 neurônios e ativação ReLU.
- **Entradas:**
  - as 28 features em *one-hot*;
  - a probabilidade da RB e o seu logit, este padronizado no treino.
- **Desbalanceamento:** tratado com pesos de classe balanceados via `sample_weight`. Não foi usada *focal loss*, que não existe no scikit-learn.
- **Early stopping:** pela perda logarítmica ponderada na validação, com paciência de 4 épocas. Parou com 14 épocas (RN + RB) e 18 (RN sem RB).
- **Limiar de decisão:** escolhido na validação pelo índice de Youden e aplicado sem alteração ao teste.

![Early stopping](figuras/04_early_stopping.png)

---

## 4. Resultados no teste (2020) vs linhas de base

Prevalência de internação no teste: 3,06%. Brier de referência (prever sempre a prevalência): 0,0297.

| Modelo | AUC-ROC (IC 95%) | AUC-PR | Sensib. | Especif. | VPP | Brier bruto | Brier recalibrado |
|---|---|---|---|---|---|---|---|
| RB sozinha | 0,665 (0,660–0,671) | 0,067 | 0,554 | 0,691 | 0,054 | 0,0299 | 0,0297 |
| Regressão logística | **0,703** (0,698–0,709) | 0,087 | 0,685 | 0,613 | 0,053 | 0,2238 | **0,0291** |
| RN sem RB | 0,701 (0,695–0,706) | **0,088** | 0,613 | 0,689 | 0,059 | 0,2120 | 0,0293 |
| **RN + RB** (proposta) | 0,702 (0,697–0,708) | 0,088 | 0,646 | 0,657 | 0,056 | 0,2304 | 0,0294 |

![ROC e PR](figuras/04_roc_pr.png)

- **A arquitetura RB → RN não superou as linhas de base.** RN + RB, RN sem RB e regressão logística empatam em AUC-ROC (cerca de 0,70, com intervalos sobrepostos). A RB sozinha é pior (0,665). A probabilidade da RB não acrescentou informação que a RN não extraísse das próprias features.
- **A discriminação é modesta**, e o VPP fica em torno de 5–6%: com a prevalência de 3%, de cada 100 casos sinalizados, cerca de 6 internam. O modelo serve para ordenar risco, não para decidir internação.
- **Calibração:**
  - Os pesos de classe inflam as probabilidades brutas, o que explica o Brier de cerca de 0,22.
  - Após recalibração isotônica na validação, o Brier fica próximo da referência (0,029).
  - Mesmo recalibrada, a curva superestima o risco em 2020: a prevalência caiu de 3,8% (2015–2019) para 3,1% (2020). É a mudança temporal que a divisão por ano revela.
- **A queda da validação para o teste** (RB: 0,712 → 0,665) mostra que a validação aleatória dentro do mesmo período é otimista.

![Calibração](figuras/04_calibracao.png)

---

## 5. Auditoria de equidade (`05_avaliacao_equidade.py`)

Modelo RN + RB, limiar 0,509 (escolhido na validação). A calibração usa a probabilidade recalibrada. Razão O/E = taxa observada dividida pela média prevista: abaixo de 1, o modelo superestima o risco do grupo; acima de 1, subestima.

![Equidade por raça/cor](figuras/05_equidade_raca.png)

| Raça/cor | n | Intern. | AUC (IC 95%) | Sensib. | Taxa de falso negativo | VPP | O/E | Alerta |
|---|---|---|---|---|---|---|---|---|
| Branca | 181.972 | 5.290 | 0,691 (0,683–0,699) | 0,600 | **0,400** | 0,055 | 0,73 | |
| Preta | 14.929 | 383 | 0,683 (0,653–0,713) | 0,601 | **0,399** | 0,044 | **0,60** | |
| Parda | 118.791 | 4.243 | 0,702 (0,693–0,711) | 0,709 | 0,291 | 0,060 | 0,73 | |
| Amarela | 3.039 | 104 | 0,770 (0,716–0,824) | 0,769 | 0,231 | 0,068 | 0,74 | n pequeno, IC largo |
| Indígena | 900 | 68 | 0,715 (0,645–0,786) | 0,735 | 0,265 | 0,116 | **1,37** | n pequeno, IC largo |
| Ignorado | 45.865 | 1.101 | 0,724 (0,707–0,742) | 0,622 | 0,378 | 0,051 | 0,63 | |
| Todos | 365.496 | 11.189 | 0,702 (0,697–0,708) | 0,646 | 0,354 | 0,056 | 0,72 | |

| Sexo | n | AUC (IC 95%) | Sensib. | Taxa de falso negativo | VPP | O/E |
|---|---|---|---|---|---|---|
| Feminino | 202.053 | 0,693 (0,686–0,701) | 0,647 | 0,353 | 0,054 | 0,70 |
| Masculino | 163.117 | 0,713 (0,705–0,721) | 0,646 | 0,354 | 0,059 | 0,73 |
| Ignorado | 326 | 0,680 (0,441–0,919) | 0,333 | 0,667 | 0,032 | 0,62 |

![Calibração por grupo](figuras/05_calibracao_grupos.png)

- **A discriminação é parecida entre os grupos grandes** (AUC de 0,68 a 0,72, com intervalos sobrepostos entre branca, preta e parda).
- **A taxa de falso negativo difere:** 40% para brancos e pretos, contra 29% para pardos. No mesmo limiar, o modelo deixa passar mais internações de pessoas brancas e pretas.
- **A calibração difere:**
  - **Indígenas:** o modelo subestima o risco (observado 7,6%, previsto 5,5%; O/E 1,37).
  - **Pretos:** o modelo superestima (O/E 0,60).
  - Para indígenas, o grupo com maior taxa observada, é o erro mais preocupante. Mas o n é pequeno (900 casos, 68 internações) e os intervalos são largos.
- **Amarela, indígena e sexo ignorado têm n pequeno.** As diferenças nesses grupos não devem ser interpretadas sem mais dados.
- **Entre os sexos, o desempenho é equivalente.**
- **A regressão logística tem AUCs por grupo praticamente iguais** (ver `resultados/05_equidade_raca.csv`). As diferenças vêm dos dados, não da arquitetura.

---

## 6. Limitações

1. **O desfecho é a internação, não a dengue grave.** A base não traz sinais de alarme, a classificação de gravidade nem plaquetas. A internação depende também de acesso a leito e de critérios locais, o que afeta tanto o modelo quanto a auditoria de equidade.
2. **A internação está ignorada em 27% das fichas preenchidas**, e esses casos saíram da modelagem. Como o "ignorado" varia por raça/cor (31,5% em brancos, 48,4% em indígenas), há viés de seleção diferencial.
3. **A estrutura da RB foi aprendida uma vez no treino** e reaproveitada nos 5 folds. Só os parâmetros foram reajustados por fold, o que deixa as probabilidades *out-of-fold* levemente otimistas.
4. **Há mudança temporal:** o teste de 2020 tem prevalência menor e pior desempenho que a validação. A recalibração feita em 2015–2019 não corrige essa mudança.
5. **Não houve ajuste por município nem por indicadores socioeconômicos de território** (IDH, saneamento). Usaram-se UF, ano e escolaridade. Integrar dados do IBGE por código de município é o próximo passo natural para o item 2c.
6. **A escolaridade entrou como feature.** Ela também é marcador socioeconômico e tem 41–89% de "ignorado". Os mesmos argumentos usados para raça/cor podem se aplicar a ela, e o grupo pode querer revisar essa escolha.
7. **Grupos pequenos** (amarela, indígena, sexo ignorado) e óbitos (565) não permitem conclusões firmes.
8. **Uma única semente aleatória** e uma arquitetura de RN sem busca de hiperparâmetros.

## Referências

- BRASIL. Lei nº 13.709, de 14 de agosto de 2018. Lei Geral de Proteção de Dados Pessoais (LGPD).
- BRASIL. Ministério da Saúde. Portaria nº 344, de 1º de fevereiro de 2017. Dispõe sobre o preenchimento do quesito raça/cor nos formulários dos sistemas de informação em saúde.
- COLLINS, G. S. et al. TRIPOD+AI statement: updated guidance for reporting clinical prediction models that use regression or machine learning methods. *BMJ*, v. 385, e078378, 2024.
- HANLEY, J. A.; MCNEIL, B. J. The meaning and use of the area under a receiver operating characteristic (ROC) curve. *Radiology*, v. 143, n. 1, p. 29–36, 1982.
- OBERMEYER, Z. et al. Dissecting racial bias in an algorithm used to manage the health of populations. *Science*, v. 366, n. 6464, p. 447–453, 2019.
- PAULUS, J. K.; KENT, D. M. Predictably unequal: understanding and addressing concerns that algorithmic clinical prediction may increase health disparities. *npj Digital Medicine*, v. 3, 99, 2020.
- RAJKOMAR, A. et al. Ensuring fairness in machine learning to advance health equity. *Annals of Internal Medicine*, v. 169, n. 12, p. 866–872, 2018.
- SAMPAIO, V. et al. Arbovirus clinical data, Brazil, 2013–2020. Mendeley Data, v. 4, 2022. DOI: 10.17632/2d3kr8zynf.4.
- VYAS, D. A.; EISENSTEIN, L. G.; JONES, D. S. Hidden in plain sight: reconsidering the use of race correction in clinical algorithms. *New England Journal of Medicine*, v. 383, n. 9, p. 874–882, 2020.
