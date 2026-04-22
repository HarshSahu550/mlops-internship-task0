# MLOps Task 0 — Signal Pipeline

A minimal MLOps-style batch job that loads OHLCV data, computes a rolling mean
on `close`, generates a binary signal, and writes structured metrics + logs.

---

## Local Run

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Run

```bash
python run.py \
  --input data.csv \
  --config config.yaml \
  --output metrics.json \
  --log-file run.log
```

All paths are passed via CLI — nothing is hardcoded.

---

## Docker

### Build

```bash
docker build -t mlops-task .
```

### Run

```bash
docker run --rm mlops-task
```

The container includes `data.csv` and `config.yaml`, runs the pipeline, writes
`metrics.json` and `run.log` inside the container, and prints the final metrics
JSON to stdout.

- **Exit code 0** — success  
- **Exit code non-zero** — failure (error metrics still written)

---

## Configuration (`config.yaml`)

| Key | Type | Description |
|---------|--------|-------------------------------|
| `seed` | int | NumPy random seed for reproducibility |
| `window` | int | Rolling mean window size |
| `version`| string | Pipeline version tag |

---

## Signal Logic

1. **Rolling mean** — computed with strict `min_periods=window`.  
   The first `window-1` rows produce `NaN` and are **excluded** from signal
   computation and `rows_processed`. This keeps results deterministic and
   unambiguous.

2. **Signal** — `1` if `close > rolling_mean`, else `0`.

---

## Example `metrics.json`

```json
{
  "version": "v1",
  "rows_processed": 9996,
  "metric": "signal_rate",
  "value": 0.4991,
  "latency_ms": 38,
  "seed": 42,
  "status": "success"
}
```

> `rows_processed` is 9996 (not 10000) because the first 4 rows (window-1)
> are excluded as rolling-mean warm-up rows.

---

## Error output format

```json
{
  "version": "v1",
  "status": "error",
  "error_message": "Description of what went wrong"
}
```

Metrics are written in **both** success and error cases.

---

## Repo structure

```
.
├── run.py            # Main pipeline script
├── config.yaml       # Seed, window, version config
├── data.csv          # 10,000-row OHLCV dataset
├── requirements.txt  # Python dependencies
├── Dockerfile        # Container definition
├── metrics.json      # Sample success output
├── run.log           # Sample log output
└── README.md         # This file
```