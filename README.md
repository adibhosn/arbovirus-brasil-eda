# Pré-processamento — Dengue/Chikungunya (SINAN 2013–2020)

## Pré-requisitos (vale para as duas opções)
* Python ≥ 3.11 e ~16 GB de RAM.
* Baixar `data set.csv` do [Mendeley Data](https://doi.org/10.17632/2d3kr8zynf.4) e colocá-lo na **raiz** do repositório (o nome deve ser exatamente esse; ele é ignorado pelo Git).
* Instalar o ambiente:
```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt     # Windows: .venv\Scripts\pip
```

Ordem de execução: **00 → 01 → 02 → 03 → 04**. O 02 gera um cenário por vez (`binario` ou `multiclasse`); rode-o duas vezes para ter os dois. O 03 e o 04 usam o que existir.

## Opção A — Notebooks (`notebooks/`)
```bash
.venv/bin/jupyter lab        # abrir notebooks/ e executar na ordem
```
No notebook 02, escolha o cenário na variável `CENARIO` (`"binario"` ou `"multiclasse"`) ou via ambiente: `CENARIO=multiclasse jupyter nbconvert --to notebook --execute --inplace notebooks/02_preprocessamento.ipynb`. Os notebooks já estão no repositório com as saídas e figuras da execução original.

## Opção B — Scripts (`src/`)
```bash
cd src
../.venv/bin/python 00_to_parquet.py
../.venv/bin/python 01_eda.py
../.venv/bin/python 02_preprocess.py --cenario binario        # padrão
../.venv/bin/python 02_preprocess.py --cenario multiclasse
../.venv/bin/python 03_sanity_baseline.py binario
../.venv/bin/python 04_check_escala_cobertura.py
```

| Etapa | Notebook | Script |
|---|---|---|
| CSV 2 GB → `data/raw.parquet` | `00_conversao_parquet.ipynb` | `00_to_parquet.py` |
| Análise exploratória (`reports/`) | `01_eda.ipynb` | `01_eda.py` |
| Limpeza, features, split, escala → `data/processed/<cenario>/` | `02_preprocessamento.ipynb` | `02_preprocess.py` |
| Baselines de sanidade | `03_baseline_sanidade.ipynb` | `03_sanity_baseline.py` |
| Cobertura e grandezas | `04_escala_e_cobertura.ipynb` | `04_check_escala_cobertura.py` |

Os dois caminhos fazem o mesmo processamento e geram os mesmos arquivos. Se alterar a lógica de um, replique no outro.

Para os colegas (modelagem):
```python
import pandas as pd
tr = pd.read_parquet("data/processed/binario/train_std.parquet")   # _tree | _std | _minmax
X, y = tr.drop(columns="y"), tr["y"]
```
| Algoritmo | Arquivo |
|---|---|
| Random Forest | `*_tree.parquet` |
| Rede Neural | `*_std.parquet` |
| Fuzzy | `*_minmax.parquet` |

Decisões e justificativas: [docs/DECISOES.md](docs/DECISOES.md). Resumo numérico: `data/processed/<cenario>/resumo.json`.

## Gravidade da dengue: Rede Bayesiana → Rede Neural (`gravidade/`)

Modelo de risco de internação entre casos confirmados de dengue, com raça/cor fora das features e auditoria de equidade. Depois de gerar `data/raw.parquet` (passo 00 acima):

```bash
cd gravidade
../.venv/bin/python 01_eda.py                 # EDA de sexo, gestação e raça/cor
../.venv/bin/python 02_preprocessamento.py    # divisão temporal (teste = 2020) e discretização
../.venv/bin/python 03_rede_bayesiana.py      # estrutura (HillClimb + BIC) e probabilidades OOF
../.venv/bin/python 04_rede_neural.py         # RN + RB e linhas de base
../.venv/bin/python 05_avaliacao_equidade.py  # métricas por raça/cor e sexo
```

Resultados e justificativas: [gravidade/relatorio.md](gravidade/relatorio.md).

## Dengue por localidade (`localidade/`)

Incidência por UF e município (com a população estimada do IBGE), positividade, sazonalidade, curvas epidêmicas e local de infecção. Requer `data/raw.parquet` e os arquivos do IBGE em `data/externo/ibge/` (população: SIDRA, tabela 6579; malhas: API de malhas v3), que ficam fora do Git:

```bash
mkdir -p data/externo/ibge && cd data/externo/ibge
curl -o pop_municipios.json "https://apisidra.ibge.gov.br/values/t/6579/n6/all/v/9324/p/2013,2014,2015,2016,2017,2018,2019,2020"
curl -o malha_municipios.geojson "https://servicodados.ibge.gov.br/api/v3/malhas/paises/BR?formato=application/vnd.geo%2Bjson&qualidade=minima&intrarregiao=municipio"
curl -o malha_uf.geojson "https://servicodados.ibge.gov.br/api/v3/malhas/paises/BR?formato=application/vnd.geo%2Bjson&qualidade=minima&intrarregiao=UF"
cd ../../../localidade && ../.venv/bin/python 01_eda_localidade.py
```

Resultados: [localidade/relatorio_localidade.md](localidade/relatorio_localidade.md).

> Raça/cor não é variável de nenhum modelo; aparece só nas análises exploratórias (ver `docs/DECISOES.md`, D13).
