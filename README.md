# Previsão de Hs com ERA5

Rafael Paes Leme e Roberta da Silva Moreno

Avaliação 2 — EQM2118, PUC-Rio. Comparação de persistência, LASSO, Random Forest, SVR e MLP em 12 e 24 horas.

## Abrir no Google Colab

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/windoceans/avaliacao-2-previsao-ondas-era5/blob/main/Avaliacao_2_Hs_ERA5.ipynb)

1. Clique no botão **Open in Colab** acima.
2. [Baixe o ZIP deste repositório](https://github.com/windoceans/avaliacao-2-previsao-ondas-era5/archive/refs/heads/main.zip).
3. Execute as células na ordem e envie esse ZIP quando o notebook solicitar os dados.
4. A opção **REEXECUTAR_MODELOS = False** abre os resultados originais do pacote. Para refazer todos os ajustes, altere para **True**. Se enviar apenas a planilha, os modelos serão executados.

O notebook contém o mesmo código de forecast_itaguai.py e exibe métricas, hiperparâmetros, resultados anuais, análise do evento de julho de 1994 e figuras.

## Uso de inteligência artificial

ChatGPT (OpenAI) auxiliou a implementação e execução dos modelos, a preparação das figuras e a redação do artigo. Gemini (Google) auxiliou a revisão de um rascunho.

## Reproduction instructions

The archive accompanies Assessment 2 of PUC-Rio course EQM2118. The input workbook is the original 1985–1994 ERA5 series used in the preceding assessment. The raw records are unchanged. The workbook does not report a grid-cell coordinate. The parent dataset is available from the [Copernicus Climate Data Store](https://doi.org/10.24381/cds.adbb2d47).

With Python 3.12, install the listed packages, then run the experiment from the archive root.

```sh
python -m pip install -r requirements.txt
python forecast_itaguai.py data/saida_completa_ecmwf_itaguai_1985-1994.xlsx --output reproduced --jobs 4
```

The run fits the models for both forecast horizons, including the wave-only comparisons, and generates all outputs in the specified directory.

- `analysis.json` records the original workbook checksum, feature names, validation scores, selected settings, test metrics, paired bootstrap intervals and performance by year.
- `predictions_12h.csv` and `predictions_24h.csv` are indexed by **verification time**. Subtract the corresponding lead to recover the issue time. All forecasts and ERA5 targets are in metres.
- `monthly_wave_height.png` and `largest_test_wave_event.png` are the manuscript figures.

In the forecast files, positive error means overprediction. The reported high-wave MAE and bias are conditional on the reference exceeding the training 95th-percentile threshold. Detection is a fraction of reference exceedances. The false-alarm ratio is a fraction of forecast exceedances.
