# Dengue por localidade: onde a doença é mais frequente (2013–2020)

Script: `localidade/01_eda_localidade.py`. Tabelas completas em `localidade/resultados/`.

**Fontes**
- **Casos:** SINAN, neste dataset (Sampaio et al., 2022), já limpo pelo pipeline do repositório. São 4.302.834 casos confirmados de dengue, contados pelo **município de residência**.
- **População:** estimativas do IBGE por município, 2013–2020 (SIDRA, tabela 6579).
- **Mapas:** malhas do IBGE (API de malhas v3).

> **Atenção:** os autores do dataset mantiveram só os casos encerrados por **critério laboratorial**. As taxas abaixo **não são a incidência oficial**, que inclui casos confirmados por critério clínico-epidemiológico. Elas servem para comparar lugares, com a ressalva da seção 4.

## 1. Incidência por região e UF

Indicador: casos confirmados por 100 mil habitantes por ano, em média de 2013 a 2020. A média nacional é **260**.

| Região | Incidência média anual |
|---|---|
| Centro-Oeste | **557** |
| Sudeste | 357 |
| Nordeste | 156 |
| Sul | 117 |
| Norte | 96 |

![Mapas de incidência](figuras/01_mapas_incidencia.png)

- **UFs com maior incidência:** Goiás (827), Mato Grosso do Sul (698), Acre (657), Minas Gerais (629) e Espírito Santo (608).
- **UFs com menor incidência:** Rio Grande do Sul (2), Santa Catarina (16), Pará (35), Amazonas (55) e Maranhão (60).

![Incidência por UF](figuras/03_incidencia_uf_barras.png)

**As epidemias não acontecem no mesmo ano em todo lugar.** O ano de pico varia por UF:
- 2013: RJ, ES, MT e várias do Norte;
- 2015 e 2016: SP e boa parte do Nordeste e de MG;
- 2019: GO, MS e DF;
- 2020: as três UFs do Sul.

O mapa de calor abaixo mostra que cada UF alterna anos epidêmicos e anos de baixa transmissão.

![Incidência por UF e ano](figuras/02_incidencia_uf_ano.png)

## 2. Municípios

- **1.071 dos 5.570 municípios** não tiveram nenhum caso confirmado nesta base em 8 anos. 70% deles ficam no Sul (414 no RS e 249 em SC); o restante se divide entre Sudeste (140), Nordeste (123), Norte (53) e Centro-Oeste (7).
- **A distribuição é muito desigual:** mediana de 31 casos por 100 mil por ano, mas 547 no percentil 90 e 1.709 no percentil 99.
- **Os casos são concentrados:** **1% dos municípios (55) somam 50% dos casos**, e 10% dos municípios somam 87% dos casos, com 51% da população.
- **Mapa municipal:** usa a incidência suavizada por Bayes empírico (Marshall, 1991). Em municípios pequenos, poucos casos produzem taxas extremas por acaso, e a suavização puxa essas taxas para a média nacional.

**Maiores incidências entre municípios com 100 mil habitantes ou mais** (casos por 100 mil por ano):

| Município | Incidência | Município | Incidência |
|---|---|---|---|
| Betim (MG) | 2.802 | Cachoeiro de Itapemirim (ES) | 1.832 |
| Aparecida de Goiânia (GO) | 2.429 | Itaperuna (RJ) | 1.741 |
| Itabuna (BA) | 2.352 | Birigui (SP) | 1.695 |
| Coronel Fabriciano (MG) | 2.133 | Catanduva (SP) | 1.630 |
| Sete Lagoas (MG) | 1.936 | Vitória (ES) | 1.490 |

Belo Horizonte (1.399) e Campinas (1.406) aparecem entre as 15 maiores mesmo sendo grandes capitais e polos regionais.

**Entre 20 mil e 100 mil habitantes**, o maior valor é o de **Cruzeiro do Sul (AC), com 4.494**, seguido por Potim (SP), Andradina (SP), Corinto (MG) e Goianira (GO). A lista completa está em `resultados/top_municipios_20000.csv`.

## 3. Sazonalidade e curvas epidêmicas

![Sazonalidade e curvas](figuras/05_sazonalidade_curvas.png)

**Mês de pico, pelo início dos sintomas:**

| Região | Pico | Casos de fevereiro a maio |
|---|---|---|
| Norte | fevereiro | 47% |
| Centro-Oeste | março | 66% |
| Sul | março | 84% |
| Nordeste | abril | 59% |
| Sudeste | abril | 83% |

- **No Sul e no Sudeste a estação é concentrada**, com mais de 80% dos casos em quatro meses.
- **No Norte a transmissão é mais espalhada pelo ano**, com casos também de setembro a dezembro.
- **As curvas semanais** mostram os grandes picos do Sudeste (2013, 2015, 2016, 2019) e o pico atípico do Sul em 2020.

Isso explica por que o mês de notificação apareceu entre as variáveis mais importantes nos modelos.

## 4. Positividade: quanto das notificações de dengue é confirmado

Entre as notificações de dengue (agravo A90), **67,9%** foram confirmadas nesta base.

![Positividade](figuras/04_positividade.png)

- **Por UF, a variação é grande:** de **89% no DF** e 81% no PI e no ES até **25% em RR** e 37% no TO.
- **A positividade quase não acompanha a incidência** (correlação de Spearman de 0,28 entre UFs).
- **No gráfico de funil**, 35% dos municípios ficam acima e 46% abaixo dos limites esperados só por acaso. Se a diferença fosse aleatória, seriam cerca de 0,1% de cada lado.
- **Interpretação:** a positividade reflete muito a **prática local de testagem e notificação**, como quem é notificado, quanto se testa e como se encerra o caso, e não só a circulação do vírus.
- **A mesma ressalva vale para a incidência:** parte das diferenças entre lugares pode vir da capacidade laboratorial e da vigilância, não do risco real de infecção.

## 5. Onde as pessoas se infectam e onde são notificadas

![Infecção e notificação](figuras/06_infeccao_notificacao.png)

- **Local de infecção:**
  - 74,9% dos casos estão registrados como **autóctones** (infecção no próprio município) e 1,5% como importados.
  - 18,7% estão como ignorado.
  - Entre os casos com essa informação, os importados são mais comuns em **AL (12%)**, **RJ (10%)** e **RN (7%)**.
- **Município de infecção:** quando informado, só 0,4% difere do município de residência. O número provavelmente está **subestimado**, porque esse campo costuma ser preenchido automaticamente com o município de residência quando o caso é marcado como autóctone. Não deve ser lido como mobilidade real.
- **Notificação fora do município de residência:** 3,8% dos casos no Brasil, chegando a **16% em Sergipe** e 8% em Alagoas. Isso sugere busca de atendimento em municípios vizinhos, um indicador de acesso.

## 6. Dengue e Chikungunya ocupam lugares diferentes

![Dengue vs Chikungunya](figuras/07_dengue_vs_chik.png)

- **A Chikungunya se concentra no Nordeste e no RJ:** o Ceará lidera com 135 casos por 100 mil por ano, seguido por RJ (62), MT (52), RR (50) e AL (39).
- **Na dengue, o Centro-Oeste e o Sudeste lideram.**
- O mesmo vetor (*Aedes aegypti*) produz padrões geográficos diferentes para os dois vírus no período.

## 7. Limitações

1. **A base só tem casos encerrados por critério laboratorial**, então as taxas ficam abaixo da incidência oficial. A diferença entre lugares mistura risco real e capacidade de testagem (seção 4).
2. **A população vem de estimativas anuais do IBGE.** 24 casos tinham município de residência sem população correspondente e ficaram de fora.
3. **O campo de município de infecção parece preenchido por padrão**, e a autoctonia tem 19% de "ignorado".
4. **A suavização por Bayes empírico é global**, puxando para a média nacional. Uma suavização local, por vizinhança, seria o próximo passo para mapas mais finos, assim como testes de aglomerados espaciais (Moran, Kulldorff).
