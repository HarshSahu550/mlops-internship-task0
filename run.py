import argparse
import json
import logging
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml


def setup_logging(log_file: str) -> logging.Logger:
    """Configure logging to both file and console."""
    logger = logging.getLogger("mlops_task")
    logger.setLevel(logging.INFO)

    formatter = logging.Formatter(
        "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
    )

    # File handler
    fh = logging.FileHandler(log_file, mode="w")
    fh.setFormatter(formatter)
    logger.addHandler(fh)

    # Console handler
    ch = logging.StreamHandler(sys.stdout)
    ch.setFormatter(formatter)
    logger.addHandler(ch)

    return logger


def load_config(config_path: str, logger: logging.Logger) -> dict:
    """Load and validate config.yaml."""
    try:
        with open(config_path, "r") as f:
            config = yaml.safe_load(f)
    except FileNotFoundError:
        logger.error(f"Config file not found: {config_path}")
        raise
    except yaml.YAMLError as e:
        logger.error(f"Invalid YAML in config: {e}")
        raise

    required = {"seed", "window", "version"}
    missing = required - set(config.keys())
    if missing:
        raise ValueError(f"Missing required config keys: {missing}")

    if not isinstance(config["seed"], int):
        raise ValueError("config.seed must be an integer")
    if not isinstance(config["window"], int) or config["window"] <= 0:
        raise ValueError("config.window must be a positive integer")
    if not isinstance(config["version"], str):
        raise ValueError("config.version must be a string")

    logger.info(
        f"Config loaded: seed={config['seed']}, window={config['window']}, version={config['version']}"
    )
    return config


def load_data(input_path: str, logger: logging.Logger) -> pd.DataFrame:
    """Load and validate data.csv."""
    if not Path(input_path).exists():
        logger.error(f"Input file not found: {input_path}")
        raise FileNotFoundError(f"Input file not found: {input_path}")

    try:
        df = pd.read_csv(input_path)
    except Exception as e:
        logger.error(f"Failed to read CSV: {e}")
        raise

    if df.empty:
        logger.error("Input file is empty")
        raise ValueError("Input file is empty")

    # Case-insensitive check for 'close' column
    cols_lower = {c.lower(): c for c in df.columns}
    if "close" not in cols_lower:
        logger.error("Missing required column: 'close'")
        raise ValueError("Missing required column: 'close'")

    # Normalise column name to lowercase 'close'
    if cols_lower["close"] != "close":
        df.rename(columns={cols_lower["close"]: "close"}, inplace=True)

    logger.info(f"Data loaded: {len(df)} rows, columns: {list(df.columns)}")
    return df


def compute_rolling_mean_and_signal(df: pd.DataFrame, window: int):
    """
    Compute rolling mean of 'close' and generate binary signal.

    Strategy for first (window-1) rows:
      - Rolling mean is computed with the strict window (min_periods=window),
        so the first window-1 rows produce NaN for rolling_mean.
      - Those rows are EXCLUDED from signal computation and rows_processed.
      - This ensures signal_rate is calculated only on fully-windowed rows,
        making results deterministic and unambiguous.
    """
    df = df.copy()
    df["rolling_mean"] = df["close"].rolling(window=window, min_periods=window).mean()
    df["signal"] = (df["close"] > df["rolling_mean"]).astype(int)

    # Boolean mask: only rows where rolling_mean is valid
    valid_mask = df["rolling_mean"].notna()
    return df, valid_mask


def write_metrics(
    metrics_path: str,
    version: str,
    seed: int,
    rows_processed: int,
    signal_rate: float,
    latency_ms: float,
    status: str,
    error_message: str = None,
) -> None:
    """Write metrics.json in success or error format."""
    if status == "success":
        # Key order matches spec exactly
        metrics = {
            "version": version,
            "rows_processed": rows_processed,
            "metric": "signal_rate",
            "value": round(signal_rate, 4),
            "latency_ms": int(round(latency_ms)),
            "seed": seed,
            "status": status,
        }
    else:
        metrics = {
            "version": version,
            "status": status,
            "error_message": error_message,
        }

    with open(metrics_path, "w") as f:
        json.dump(metrics, f, indent=2)


def main():
    parser = argparse.ArgumentParser(description="MLOps Task 0 batch job")
    parser.add_argument("--input",    required=True, help="Path to input CSV file")
    parser.add_argument("--config",   required=True, help="Path to config YAML file")
    parser.add_argument("--output",   required=True, help="Path to output metrics JSON")
    parser.add_argument("--log-file", required=True, help="Path to log file")
    args = parser.parse_args()

    logger = setup_logging(args.log_file)
    start_time = time.time()
    logger.info("Job started")

    config_version = "unknown"
    config_seed = None

    try:
        # 1. Load + validate config
        config = load_config(args.config, logger)
        config_version = config["version"]
        config_seed = config["seed"]
        np.random.seed(config_seed)
        logger.info(f"Random seed set: {config_seed}")

        # 2. Load + validate dataset
        df = load_data(args.input, logger)

        # 3. Rolling mean (strict window — first window-1 rows excluded)
        logger.info(
            f"Computing rolling mean with window={config['window']} "
            f"(first {config['window'] - 1} rows excluded from signal)"
        )
        df, valid_mask = compute_rolling_mean_and_signal(df, config["window"])
        logger.info("Rolling mean complete")

        # 4. Signal generation
        rows_processed = int(valid_mask.sum())
        signal_rate = float(df.loc[valid_mask, "signal"].mean())
        logger.info(
            f"Signal generation complete: {rows_processed} rows used "
            f"({len(df) - rows_processed} excluded as warm-up)"
        )

        # 5. Metrics + timing
        latency_ms = (time.time() - start_time) * 1000
        logger.info(
            f"Metrics: rows_processed={rows_processed}, "
            f"signal_rate={signal_rate:.4f}, latency={int(round(latency_ms))}ms"
        )

        # 6. Write metrics.json
        write_metrics(
            metrics_path=args.output,
            version=config_version,
            seed=config_seed,
            rows_processed=rows_processed,
            signal_rate=signal_rate,
            latency_ms=latency_ms,
            status="success",
        )

        logger.info("Job completed successfully")

        # Print final metrics to stdout (Docker requirement)
        with open(args.output, "r") as f:
            print(f.read())

        sys.exit(0)

    except Exception as e:
        error_msg = str(e)
        logger.exception(f"Job failed: {error_msg}")
        latency_ms = (time.time() - start_time) * 1000

        write_metrics(
            metrics_path=args.output,
            version=config_version,
            seed=config_seed if config_seed is not None else 0,
            rows_processed=0,
            signal_rate=0.0,
            latency_ms=latency_ms,
            status="error",
            error_message=error_msg,
        )

        # Print error metrics to stdout
        with open(args.output, "r") as f:
            print(f.read())

        sys.exit(1)


if __name__ == "__main__":
    main()