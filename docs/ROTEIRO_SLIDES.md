# Roteiro dos slides — EDA e Pré-processamento

Todos os números vêm de `reports/eda_summary.txt`, `reports/escala_cobertura.txt`,
`data/processed/*/resumo.json` e `docs/DECISOES.md`.
Campos entre colchetes são para você preencher.

---

## PARTE 1 — CONTEXTO

### Slide 1 — Capa
**Conteúdo**
- Título: Arbovírus no Brasil
- Subtítulo: Análise exploratória e pré-processamento de 6,7 milhões de notificações de Dengue e Chikungunya (SINAN, 2013–2020)
- [Nome] · [Disciplina] · [Data]

**Fala**
> "Vou apresentar a etapa de dados do nosso projeto: por que escolhemos essa base, o que a análise exploratória revelou e como os dados foram preparados para os algoritmos que o grupo vai treinar: Random Forest, Rede Neural e Fuzzy."

---

### Slide 2 — O problema
**Conteúdo** (3 blocos)
- **Sintomas parecidos:** febre, dor muscular e dor de cabeça aparecem na Dengue, na Chikungunya e em outras doenças.
- **Exame é exceção:** nesta base, 98,6% dos registros não têm sorologia e 97,6% não têm NS1 registrados.
- **Muitos dados:** a notificação é compulsória. Todo caso suspeito entra no SINAN.

**Visual:** três cartões lado a lado, com um ícone cada.

**Fala**
> "O diagnóstico clínico de arboviroses é difícil porque os sintomas se sobrepõem. A confirmação laboratorial existe, mas é pouco registrada: na nossa base, quase todos os exames aparecem como 'não realizado'. Ao mesmo tempo, como a notificação é obrigatória, o SINAN acumula milhões de registros. Pouca informação laboratorial e muitos dados clínicos formam um cenário típico para aprendizado de máquina."

---

### Slide 3 — A ideia
**Conteúdo**
- Estimar o diagnóstico a partir do que já se sabe **no momento da notificação**, sem esperar o exame.
- Entrada: sintomas, comorbidades, idade, sexo, gestação, escolaridade, região, mês (raça/cor fica fora do modelo)
- Modelo: Random Forest · Rede Neural · Fuzzy
- Saída: **Dengue** ou **Descartado**

**Visual:** fluxo Entrada → Modelo → Saída, com setas.

**Fala**
> "A proposta é um problema de classificação supervisionada. As informações da ficha de notificação entram, e o modelo estima se o caso será confirmado como Dengue ou descartado. Meu papel foi preparar os dados para que os três algoritmos sejam treinados e comparados nas mesmas condições."

---

### Slide 4 — Onde previsões ajudam
**Conteúdo** (4 blocos)
- **Triagem:** priorizar o acompanhamento dos casos com maior probabilidade de Dengue.
- **Uso dos exames:** direcionar os testes aos casos em que o modelo está mais incerto.
- **Vigilância:** sinalizar cedo regiões e meses com aumento de casos prováveis.
- **Planejamento:** apoiar decisões sobre leitos, insumos e controle do mosquito.

**Visual:** grade 2×2.

**Fala**
> "Estes são usos potenciais, não resultados que medimos. O modelo não substitui o exame, mas pode ajudar a decidir onde o exame e a atenção clínica são mais necessários. Agregado por região e mês, ele também pode funcionar como um sinal de vigilância epidemiológica."

---

### Slide 5 — A base de dados
**Conteúdo** (números grandes)
- **6,73 milhões** de notificações
- **56** atributos
- **2013–2020**, 27 UFs
- **3 classes:** Dengue, Chikungunya, Descartado/Inconclusivo
- Fonte: Sampaio et al. (2022), *Arbovirus clinical data, Brazil, 2013–2020*, Mendeley Data, doi:10.17632/2d3kr8zynf.4. Licença CC BY 4.0. Dados originais: SINAN/DATASUS.

**Fala**
> "A base foi publicada por pesquisadores da Universidade de Pernambuco a partir dos dados do SINAN. Os autores já fizeram um primeiro tratamento: unificaram os estados, mantiveram só casos com critério laboratorial e codificaram as categorias em números. Usamos o arquivo já pré-processado, com 6,7 milhões de linhas e 56 colunas. Um detalhe: a descrição fala em 7,6 milhões de registros, mas o arquivo tem 6,73 milhões."

---

## PARTE 2 — ANÁLISE EXPLORATÓRIA

### Slide 6 — Como o dataset está organizado
**Conteúdo** (tabela)

| Grupo | Exemplos | Qtd. |
|---|---|---|
| Tempo | data de notificação, data dos sintomas, ano, semana | 9 |
| Local | UF, município, regional, unidade de saúde | 9 |
| Paciente | idade, sexo, gestante, raça, escolaridade | 6 |
| Sintomas | febre, mialgia, cefaleia, exantema, dor retro-orbital… | 14 |
| Comorbidades | diabetes, hipertensão, doença renal… | 7 |
| Exames | sorologia, NS1, PCR, isolamento viral… | 6 |
| Desfecho | hospitalização, evolução, data de encerramento | 3+ |
| **Alvo** | `CLASSI_FIN` | 1 |

**Fala**
> "As 56 colunas se dividem em grupos. Para o modelo, os mais importantes são sintomas, comorbidades e dados do paciente. Os grupos de exames e desfecho exigem cuidado, como vou mostrar adiante. A coluna-alvo é a classificação final do caso."

*(As quantidades da coluna "Qtd." são aproximadas. Confira com a lista de colunas se quiser números exatos.)*

---

### Slide 7 — Distribuição das classes
**Conteúdo** (gráfico de barras)
- Dengue: 4.307.513 (64,0%)
- Descartado/Inconclusivo: 2.100.029 (31,2%)
- Chikungunya: 325.000 (4,8%)

**Visual:** `reports/figures/alvo.png` ou um gráfico de barras novo.

**Fala**
> "O alvo é desbalanceado. Dengue é quase dois terços da base e Chikungunya menos de 5%. Por isso, acurácia simples engana: um modelo que sempre diz 'Dengue' acerta 64%. Vamos avaliar com acurácia balanceada, F1-macro e AUC."

---

### Slide 8 — Dados faltantes disfarçados
**Conteúdo**
- Praticamente **nenhum NaN**: o faltante vem como código.
  - 9 = ignorado · 4 = exame não realizado · 6 = não se aplica
- Proporção de informação útil por coluna:
  - Exames (6 colunas): **0,05% a 2,4%**
  - Escolaridade: **35,5%**
  - Hospitalização: **56%**
  - Raça: **66%**
  - Sintomas: **47,6%**
  - Idade, sexo, UF, datas: **≈100%**

**Visual:** barras horizontais com o percentual de informação útil.

**Fala**
> "Uma consulta ingênua por valores nulos diria que a base está completa. Mas o faltante está codificado: 9 significa 'ignorado', 4 'não realizado'. Quando contamos esses códigos, a cobertura cai muito. Os exames praticamente não existem, e escolaridade só tem informação em um terço dos casos. Isso define o que dá para usar no modelo."

---

### Slide 9 — O bloco clínico é "tudo ou nada"
**Conteúdo**
- As 21 colunas de sintomas e comorbidades estão **todas preenchidas ou todas vazias**: nunca parcialmente.
- % de registros **sem ficha clínica** por ano:

| 2013 | 2014 | 2015 | 2016 | 2017 | 2018 | 2019 | 2020 |
|---|---|---|---|---|---|---|---|
| 100 | 100 | 96,8 | 44,0 | 36,7 | 20,9 | 7,0 | 4,3 |

- **100% dos casos de Chikungunya** estão sem ficha clínica.

**Visual:** gráfico de barras por ano.

**Fala**
> "Este foi o achado mais importante. As 21 colunas clínicas são todas vazias ou todas preenchidas, e o vazio depende do ano: até 2015 quase nenhum registro tem sintomas. Isso indica uma mudança no formulário de notificação. E nenhum caso de Chikungunya tem sintoma registrado. Isso tem uma consequência séria: se deixarmos esse vazio no modelo, ele aprende que 'ficha vazia é Chikungunya', o que é um artefato da coleta e não conhecimento clínico."

---

### Slide 10 — Outliers e erros
**Conteúdo**
- **Idade** até 999 anos (8 registros acima de 110: 999, 907, 820, 815…)
- **Datas impossíveis:** primeiro sintoma entre os anos 0201 e 2106
- **Datas fora de ordem:** 270 notificações antes do início dos sintomas
- **8.751 linhas duplicadas** (0,13%)
- **6 linhas de cabeçalho** repetidas no meio do arquivo
- **439 registros de 2012 e 2021**, fora do período do dataset

**Fala**
> "Além do faltante, encontramos erros de digitação e de integração: idades de 999 anos, datas no ano 201 ou 2106, notificações antes dos sintomas. Também há duplicatas exatas, linhas de cabeçalho repetidas no meio do arquivo, provavelmente da junção dos arquivos estaduais, e registros fora do período informado. São poucos casos, mas precisam ser tratados."

---

### Slide 11 — Grandezas muito diferentes
**Conteúdo**

| Coluna | Valor máximo |
|---|---|
| ID da unidade de saúde | 9.999.999 |
| ID do município | ≈ 600.000 |
| Semana epidemiológica | ≈ 202.000 |
| Idade | 999 |
| Sintomas | 9 |
| Flags | 1 |

- A razão entre o maior e o menor desvio-padrão é de **~10⁸**.

**Fala**
> "Outro problema é a escala. Algumas colunas chegam a milhões, outras vão de 0 a 1. Em modelos baseados em distância ou gradiente, como redes neurais, a coluna de valor grande domina o treinamento. E várias dessas colunas grandes nem são quantidades: são códigos. O ID 9.999.999 não é maior que o ID 1 em nenhum sentido."

---

### Slide 12 — Vazamento de informação e confusão
**Conteúdo**
- **Vazamento:** algumas colunas só existem *depois* do diagnóstico.
  - Exames laboratoriais, que *definem* a classificação
  - Evolução do caso, data de encerramento, dados da investigação
- **Confusão:** a proporção de Dengue varia de **20% a 86%** entre UFs, e muda por ano.
  - Chikungunya só aparece a partir de 2015.

**Fala**
> "Vazamento é quando o modelo tem acesso a uma informação que não existiria no momento da previsão. O resultado do exame é justamente o que define se o caso é Dengue: usá-lo seria trapacear. O mesmo vale para a evolução e o encerramento do caso. Já o estado e o ano influenciam muito a classe. O modelo poderia aprender 'em tal estado e ano é Dengue', e isso não generaliza para um surto futuro."

---

### Slide 13 — Sintomas diferenciam pouco
**Conteúdo** (% de presença, Dengue vs Descartado)

| Sintoma | Dengue | Descartado |
|---|---|---|
| Febre | 39,8% | 37,8% |
| Mialgia | 37,0% | 33,0% |
| Dor retro-orbital | 17,0% | 11,0% |
| Exantema | 10,8% | 7,3% |
| Leucopenia | 2,5% | 1,3% |
| Prova do laço | 2,3% | 1,1% |

*(Percentuais sobre todos os registros da classe, inclusive os sem ficha.)*

**Visual:** `reports/figures/sintomas_heatmap.png`

**Fala**
> "Comparando as classes, os sintomas diferem pouco. Febre aparece quase na mesma proporção nos dois grupos. Dor retro-orbital, exantema, leucopenia e prova do laço diferenciam um pouco mais, como esperado clinicamente. A mensagem é que esse é um problema difícil: não devemos esperar acurácias de 95%. Se aparecerem, é sinal de vazamento."

---

## PARTE 3 — PRÉ-PROCESSAMENTO

### Slide 14 — Visão geral do pipeline
**Conteúdo** (fluxo)
CSV 2 GB → Parquet → Limpeza → Escolha do cenário → Engenharia de variáveis → Divisão treino/val/teste → Imputação e escala → 3 versões dos dados

- Python, pandas, NumPy e scikit-learn
- Notebooks e scripts equivalentes, no GitHub: [link do repositório]

**Fala**
> "O pipeline tem estas etapas, e todas estão no repositório, tanto em notebook quanto em script. Qualquer pessoa que baixar o CSV consegue reproduzir. O primeiro passo foi converter o CSV de 2 GB para Parquet, que ficou com 137 MB e carrega muito mais rápido."

---

### Slide 15 — Limpeza: de 6,73 milhões a 3,2 milhões
**Conteúdo** (funil)

| Etapa | Linhas |
|---|---|
| Arquivo original | 6.732.548 |
| − cabeçalhos repetidos e anos fora de 2013–2020 | 6.732.103 |
| − duplicatas exatas | 6.723.358 |
| − registros sem ficha clínica e Chikungunya (cenário binário) | **3.202.815** |

**Fala**
> "A limpeza tirou poucas linhas até a remoção de duplicatas. As duplicatas foram removidas antes da divisão para não ter o mesmo registro no treino e no teste. O grande corte vem da decisão de cenário: no cenário principal ficamos só com registros que têm ficha clínica, o que exclui a Chikungunya, porque ela não tem nenhum dado clínico. Ficaram 3,2 milhões de registros."

---

### Slide 16 — Os dois cenários
**Conteúdo**

| | **Binário (recomendado)** | **Multiclasse** |
|---|---|---|
| Classes | Dengue × Descartado | Dengue × Descartado × Chikungunya |
| Registros | 3,2 milhões (só com ficha clínica) | 6,7 milhões |
| Proporção | 66% × 34% | 64% × 31% × 5% |
| Risco | Seleção: dados de 2015–2020 | O faltante revela a classe |

**Fala**
> "Geramos dois cenários. O binário é o recomendado: só registros com sintomas, comparando Dengue com descartado. O multiclasse inclui as três classes, mas o modelo descobre a Chikungunya pela ausência de dados, e não pelos sintomas. Deixamos esse cenário disponível, mas, se usado, a limitação precisa ser reportada."

---

### Slide 17 — Tratamento dos faltantes
**Conteúdo**

| Situação | Decisão | Por quê |
|---|---|---|
| Ficha clínica toda vazia | Filtrar no cenário binário | Imputar 21 sintomas seria inventar dados |
| Exames (98–99,9% vazios) | Remover | Vazamento, e quase sem dado |
| "Ignorado" em escolaridade, hospitalização | Manter como categoria própria | O próprio não-preenchimento carrega sinal |
| Raça/cor (34% ignorado) | Fora do modelo; só na análise exploratória | Marcador social, registro desigual, dado sensível (LGPD) |
| Idade ou intervalo de datas inválido | Mediana do treino + indicador `n_imputados` | Poucos casos; preserva a informação |
| Códigos raros de sexo (2 e 9) | Juntar em `sexo_ign` | Evitar colunas quase vazias sem perder dados |

**Fala**
> "Não existe uma regra única para faltantes: a decisão depende de por que o dado falta. Quando a ficha inteira está vazia, imputar seria inventar. Quando é 'ignorado' numa categoria, mantemos como uma categoria a mais, porque registros mal preenchidos se comportam de forma diferente. Por exemplo, quem tem hospitalização ignorada tem 60% de Dengue, contra 68% dos demais. Nos numéricos, imputamos pela mediana calculada só no treino e criamos uma coluna indicando que houve imputação."

---

### Slide 18 — Variáveis removidas e criadas
**Conteúdo**

**Removidas**
- Exames, evolução, encerramento, investigação: vazamento
- IDs de município, unidade e regional: códigos com milhares de valores
- Ano e semana: não generalizam para anos futuros
- Colunas constantes: agravo, país

**Criadas**
- `dias_sintoma_notif`: dias entre o primeiro sintoma e a notificação
- `mes_sin`, `mes_cos`: mês em forma cíclica (dezembro fica perto de janeiro)
- `reg_N/NE/SE/S/CO`: macrorregião, no lugar de 27 UFs
- `n_imputados`: indicador de qualidade do registro

**Fala**
> "Removemos o que vaza informação, o que é código sem significado numérico e o que não generaliza, como o ano. Criamos variáveis com significado: o atraso entre sintoma e notificação, a sazonalidade e a região. O mês foi codificado com seno e cosseno para que dezembro e janeiro fiquem próximos, como de fato são. No teste com Random Forest, a sazonalidade foi a variável mais importante."

---

### Slide 19 — Codificação e escala
**Conteúdo**
- **Sintomas:** 1 = sim, 2 = não → **1 / 0**. Senão, "ignorado = 9" valeria nove vezes um sintoma.
- **Categorias** (sexo, gestação, escolaridade, região) → **one-hot**. "Escolaridade 6" não é maior que "escolaridade 1".
- **Contínuas** (idade 0–99, dias 0–30) → escaladas:

| Versão | Escala | Algoritmo |
|---|---|---|
| `_tree` | nenhuma | Random Forest |
| `_std` | média 0, desvio 1 | Rede Neural |
| `_minmax` | 0 a 1 | Fuzzy |

- Resultado: **52 variáveis**, quase todas 0/1.

**Fala**
> "Aqui está a resposta ao problema das grandezas. Primeiro, tiramos as colunas que eram códigos. Depois, recodificamos sintomas e categorias para 0 e 1. Sobraram só idade e intervalo de dias como contínuas, e elas são escaladas. Geramos três versões: sem escala para o Random Forest, padronizada para a Rede Neural e de 0 a 1 para o Fuzzy, que trabalha com funções de pertinência nesse intervalo."

---

### Slide 20 — O que ajuda árvores de decisão e Random Forest
**Conteúdo**
- **Escala não importa:** árvores dividem por limiares, então usamos a versão `_tree`.
- **Sem IDs de alta cardinalidade:** evita que a árvore decore município ou unidade.
- **"Ignorado" como categoria:** a árvore pode separar esses casos num ramo próprio.
- **One-hot em vez de códigos:** evita divisões sem sentido como "escolaridade < 3".
- **Sem vazamento:** as árvores achariam a coluna de exame e parariam ali.
- **Desbalanceamento:** usar `class_weight="balanced"`.
- **Sem duplicatas** entre treino e teste.

**Fala**
> "Para árvores e Random Forest em particular, a escala é irrelevante, porque a árvore só pergunta 'x é maior que tal limiar'. O que importa é outra coisa. Códigos de município com milhares de valores fazem a árvore decorar locais. Códigos numéricos de categoria geram divisões sem sentido. E, se houvesse uma coluna de vazamento, a árvore a acharia na primeira divisão e não aprenderia mais nada. Cada um desses pontos foi tratado."

---

### Slide 21 — Divisão sem vazamento
**Conteúdo**
- Treino **70%** (2,24 milhões) · Validação **15%** (480 mil) · Teste **15%** (480 mil)
- **Estratificada:** 65,8% Dengue em todos os conjuntos
- Medianas e escalas calculadas **só no treino** e aplicadas aos outros
- Semente fixa (42): o resultado é reproduzível

**Fala**
> "Dividimos em treino, validação e teste, mantendo a mesma proporção de classes. Um detalhe importante: a mediana usada na imputação e os parâmetros de escala foram calculados só no treino. Se usássemos a base inteira, o teste 'vazaria' para o treino, e o desempenho medido seria otimista."

---

### Slide 22 — Verificação: baseline
**Conteúdo** (amostra de 300 mil para treino e 100 mil para teste)

| Cenário | Modelo | Acurácia balanceada | F1-macro | AUC |
|---|---|---|---|---|
| Binário | Regressão logística | 0,63 | 0,62 | 0,68 |
| Binário | Random Forest | 0,67 | 0,65 | 0,73 |
| Multiclasse | Random Forest | 0,67 | 0,50 | 0,76 |

**Fala**
> "Para validar o pipeline, treinamos modelos simples. O Random Forest chega a AUC 0,73 no binário. É um resultado modesto, e isso é bom sinal: confirma que não há vazamento. Se tivesse dado 0,99, algo estaria errado. Esse número serve de piso para os modelos que o grupo vai treinar."

---

### Slide 23 — Limitações e próximos passos
**Conteúdo**

**Limitações**
- "Descartado/Inconclusivo" mistura casos negativos com casos sem conclusão.
- O cenário binário cobre basicamente 2016–2020, por causa da mudança na ficha.
- Diferenças de critério entre estados.
- A codificação de sexo não pôde ser confirmada (sem dicionário).

**Próximos passos**
- Treinar Random Forest, Rede Neural e Fuzzy sobre os dados preparados.
- Testar uma divisão temporal (treino até 2018, teste em 2019–2020).
- Avaliar *target encoding* de município.

**Fala**
> "Algumas limitações vêm da própria base e devem constar no relatório. Os próximos passos são o treinamento dos três modelos pelo grupo e dois testes adicionais que sugerimos: uma divisão por tempo, que simula prever um ano novo, e uma forma de aproveitar o município sem fazer o modelo decorar locais. Obrigado."
