# Workflow 🛠️

From lab notebooks to production-ready machine learning projects.

A pip-installable Python package with practical utilities built while working
on real projects: dataframe partial joins, time series forecasting with neural
networks, covariate-augmented forecasting with Timestral, fraud detection with
self-organizing maps, GRASP heuristics for territory optimization, machine
translation (Spanish → English), and Streamlit demo apps.

## Requirements

- Python 3.10 or 3.11
- Core dependencies (installed automatically from `requirements.txt`):
  - **TensorFlow** (`tensorflow>=2.15.0`) and **PyTorch** (`torch`, `torchaudio`, `torchvision`)
    for the neural forecasting and translation models
  - **pandas**, **numpy**, **scipy**, **scikit-learn**, **matplotlib**, **plotly**
    for data handling, preprocessing and visualization
  - **streamlit** for the demo apps
  - **deep-translator**, **transformers** for machine translation
  - **likelihood**, **minisom**, **numba**, **tqdm**, **nbformat** for the
    forecasting data generation, self-organizing maps, accelerated kernels and
    notebook utilities

## Installation

Install directly from GitHub:

```bash
pip install git+https://github.com/jzsmoreno/Workflow
```

Or for development (editable install with test dependencies):

```bash
git clone https://github.com/jzsmoreno/Workflow.git
cd Workflow
pip install -e ".[dev]"
```

## What's inside

| Module | Description |
|---|---|
| `workflow.dataframe_partial_join` | Memory-efficient progressive merges for large dataframes (`partial_merge`, `make_match`) |
| `workflow.forecasting` | Time series preprocessing, train/test splitting and multi-step neural forecasting |
| `workflow.covariate_forecasting` | Covariate-augmented forecasting: a secondary model (FourierRegression or per-covariate SimpleNetGRU) projects the covariates into the future and Timestral forecasts the target, with per-group walk-forward backtesting |
| `workflow.fraud_detection` | Anomaly/fraud detection with self-organizing maps (MinSom) |
| `workflow.heuristic` | GRASP metaheuristic for territory optimization and file utilities |
| `workflow.translator` | Spanish → English translation helpers (Google, MyMemory, and a local opus-mt transformer) |

## Quick examples

### Partial join

Merge two large dataframes progressively, key by key, without loading all
intermediate matches into memory:

```python
from workflow.dataframe_partial_join.main import partial_merge

merged = partial_merge(df1, df2, keys_to=[["customer_id"], ["customer_id", "product_id"]])
```

### Forecasting

```python
from workflow.forecasting.series import create_train_test_set
from workflow.forecasting.figure import plot_series

(x_train, y_train), (x_test, y_test) = create_train_test_set(data, p_train=0.7, steps=4)
```

### Covariate forecasting

Project covariates with a secondary model and forecast the target with
Timestral, one fit per group (e.g. store):

```python
from workflow.covariate_forecasting import CovariateForecastPipeline, build_covariates

table = build_covariates(
    table, "MONTO_TOTAL", names=["IS_WEEKEND", "MEAN_7D", "DERIVATIVE"], group_by="TIENDA_KEY"
)

pipeline = CovariateForecastPipeline(
    target="MONTO_TOTAL",
    date_col="FECHA",
    group_by="TIENDA_KEY",
    horizon=42,
    cache_dir="hub_cache",
)

result = pipeline.forecast(table)
bt = pipeline.backtest(table)
fig = pipeline.plot_evaluation(table, result, bt=bt, group="tienda_0")
```

### Fraud detection

```python
from workflow.fraud_detection.Soms_FraudDetection import somTrained

som_model = somTrained(features, x=10, y=10, sigma=0.5, learning_rate=0.01)
```

### Translation

```python
from workflow.translator.base_translator import Helsinki

translator = Helsinki()
print(translator.translate_text("Hola, mundo"))
```

## Running the Streamlit apps

The demo apps live in `example/`:

```bash
streamlit run example/app.py
```

This launches an interactive Iris species predictor: explore the dataset,
tune flower measurements with sidebar sliders, and get a prediction with
class probabilities from a decision tree.

## Testing

```bash
pip install -e ".[dev]"
pytest tests
```

## License

MIT — see [LICENSE](LICENSE).