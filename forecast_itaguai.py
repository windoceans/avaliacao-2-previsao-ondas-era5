"""Reproduce the 12 h and 24 h ERA5 wave-height benchmarks.

AI assistance disclosure:
ChatGPT (OpenAI) assisted with code development and review, the analysis, and manuscript drafting. Gemini (Google) assisted with reviewing the manuscript.
"""

import argparse
import hashlib
import json
import warnings
from pathlib import Path

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
from joblib import Parallel, delayed
from sklearn.ensemble import RandomForestRegressor
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import Lasso
from sklearn.metrics import r2_score
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR
from threadpoolctl import threadpool_limits


SEED = 42
MODELS = ("LASSO", "Random Forest", "SVR", "MLP")
GRIDS = {
    "LASSO": [{"alpha": v} for v in (0.0001, 0.0005, 0.001, 0.003, 0.01, 0.03)],
    "Random Forest": [
        {"min_samples_leaf": leaf, "max_features": fraction}
        for leaf in (4, 12, 30) for fraction in (0.65, 1.0)
    ],
    "SVR": [{"C": c, "gamma": g} for c in (0.5, 2.0, 8.0) for g in (0.01, 0.04)],
    "MLP": [
        {"hidden_layer_sizes": (width,), "max_iter": epochs}
        for width in (16, 32) for epochs in (80, 160)
    ],
}


def read_features(path):
    raw = pd.read_excel(path)
    raw["Data"] = pd.to_datetime(raw["Data"], format="%d/%m/%Y %H:%M:%S")
    raw = raw.set_index("Data").sort_index()
    expected = pd.date_range("1985-01-01", "1994-12-31 18:00", freq="6h")
    if not raw.index.equals(expected) or not np.isfinite(raw.to_numpy()).all():
        raise ValueError("Expected a complete 1985–1994 record at 6 h intervals")
    speed = np.hypot(raw.u10, raw.v10)
    wind_dir = (270 - np.degrees(np.arctan2(raw.v10, raw.u10))) % 360
    assert np.max(abs(speed - raw.Velocidade_vento)) < 0.001
    assert np.max(abs((wind_dir - raw.Direcao_vento + 180) % 360 - 180)) < 0.01
    wave = pd.DataFrame({"Hs": raw.Hs, "Tp": raw.Tp})
    wind = pd.DataFrame({"u10": raw.u10, "v10": raw.v10, "speed": speed})
    for frame, direction, prefix in [(wave, raw.Dir, "wave"), (wind, wind_dir, "wind")]:
        frame[f"{prefix}_sin"] = np.sin(np.radians(direction))
        frame[f"{prefix}_cos"] = np.cos(np.radians(direction))
    for frame, columns, rolling in [(wave, ["Hs", "Tp"], "Hs"), (wind, ["speed"], "speed")]:
        for column in columns:
            for steps in (1, 2, 4):
                frame[f"{column}_lag{steps * 6}h"] = frame[column].shift(steps)
        frame[f"{rolling}_mean4"] = frame[rolling].rolling(4).mean()
        frame[f"{rolling}_max4"] = frame[rolling].rolling(4).max()
    return raw, wave, wind


def fit_model(name, params, x, y):
    if name == "Random Forest":
        estimator = RandomForestRegressor(n_estimators=160, random_state=SEED, n_jobs=1, **params)
    elif name == "LASSO":
        estimator = make_pipeline(StandardScaler(), Lasso(max_iter=20000, **params))
    elif name == "SVR":
        estimator = make_pipeline(StandardScaler(), SVR(kernel="rbf", epsilon=0.08, **params))
    else:
        mlp = MLPRegressor(
            alpha=0.001, random_state=SEED, batch_size=128, learning_rate_init=0.001,
            early_stopping=False, tol=0.0, n_iter_no_change=161, **params
        )
        estimator = make_pipeline(StandardScaler(), mlp)
    with threadpool_limits(1), warnings.catch_warnings():
        if name == "MLP":
            warnings.filterwarnings("ignore", category=ConvergenceWarning, message="Stochastic Optimizer:")
        return estimator.fit(x, y)


def score_candidate(name, params, x, y, splits):
    fold_rmse = []
    for train, valid in splits:
        prediction = fit_model(name, params, x[train], y[train]).predict(x[valid])
        fold_rmse.append(float(np.sqrt(np.mean((prediction - y[valid]) ** 2))))
    return {"params": params, "fold_rmse": fold_rmse, "mean_rmse": float(np.mean(fold_rmse))}


def select_model(name, x, y, splits, jobs):
    candidates = Parallel(n_jobs=jobs)(
        delayed(score_candidate)(name, params, x, y, splits) for params in GRIDS[name]
    )
    selected = min(candidates, key=lambda candidate: candidate["mean_rmse"])
    return selected, candidates


def measure(y, prediction, threshold):
    error = prediction - y
    high = y >= threshold
    exceeded = prediction >= threshold
    return {
        "mae": float(np.mean(abs(error))),
        "rmse": float(np.sqrt(np.mean(error ** 2))),
        "r2": float(r2_score(y, prediction)),
        "bias": float(np.mean(error)),
        "high_mae": float(np.mean(abs(error[high]))),
        "high_bias": float(np.mean(error[high])),
        "high_detection": float(np.sum(high & exceeded) / np.sum(high)),
        "high_false_alarm_ratio": float(np.sum(~high & exceeded) / np.sum(exceeded)) if np.any(exceeded) else None,
    }


def bootstrap_indices(n, block=28, replicates=2000):
    rng = np.random.default_rng(SEED)
    starts = rng.integers(0, n - block + 1, size=(replicates, int(np.ceil(n / block))))
    return (starts[:, :, None] + np.arange(block)).reshape(replicates, -1)[:, :n]


def compare_rmse(y, candidate, reference, sample):
    c = np.sqrt(np.mean(((candidate - y) ** 2)[sample], axis=1))
    r = np.sqrt(np.mean(((reference - y) ** 2)[sample], axis=1))
    return np.quantile(c - r, [0.025, 0.975]).tolist()


def make_figures(raw, predictions, report, output):
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
    fig, ax = plt.subplots(figsize=(6.6, 2.75), layout="constrained")
    months = [x.Hs.to_numpy() for _, x in raw.groupby(raw.index.month)]
    ax.boxplot(months, showfliers=False, widths=0.58, whis=(5, 95), tick_labels=[
        "Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"
    ], medianprops={"color": "#9b4328", "linewidth": 1.4})
    ax.set(ylabel="ERA5 significant wave height (m)", xlabel="Calendar month")
    ax.grid(axis="y", color="0.9", linewidth=0.7)
    fig.savefig(output / "monthly_wave_height.png", dpi=350)
    plt.close(fig)

    colors = {"ERA5": "black", "Persistence": "#757575", "LASSO": "#b04a31", "nonlinear": "#145480"}
    t24 = predictions[24]
    peak = t24["ERA5"].idxmax()
    period = slice(peak - pd.Timedelta(days=4), peak + pd.Timedelta(days=4))
    fig, axes = plt.subplots(2, 1, figsize=(6.6, 4.7), sharex=True, sharey=True, layout="constrained")
    for panel, h, ax in zip(("a", "b"), (12, 24), axes):
        series = predictions[h].loc[period]
        best = report["horizons"][str(h)]["selected_nonlinear"]
        for name, style in [("ERA5", "-"), ("Persistence", ":"), ("LASSO", "--"), (best, "-.")]:
            ax.plot(series.index, series[name], linestyle=style, label=name,
                    color=colors.get(name, colors["nonlinear"]), linewidth=(1.55 if name == "ERA5" else 1.2))
        ax.axhline(report["horizons"][str(h)]["threshold"], color="0.75", linewidth=0.8)
        ax.text(0.015, 0.93, f"({panel}) {h} h", transform=ax.transAxes, va="top")
        ax.set_ylabel("Significant wave height (m)")
        ax.grid(axis="y", color="0.92", linewidth=0.6)
        ax.legend(loc="upper right", fontsize=7, frameon=False, ncol=2)
    axes[-1].xaxis.set_major_formatter(mdates.DateFormatter("%d %b"))
    axes[-1].xaxis.set_major_locator(mdates.DayLocator(interval=1))
    axes[-1].set_xlabel(f"Verification date in {peak.year}")
    fig.savefig(output / "largest_test_wave_event.png", dpi=350)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("workbook", type=Path)
    parser.add_argument("--output", type=Path, default=Path("results"))
    parser.add_argument("--jobs", type=int, default=6)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    raw, wave, wind = read_features(args.workbook)
    features = wave.join(wind)
    report = {
        "workbook_sha256": hashlib.sha256(args.workbook.read_bytes()).hexdigest(),
        "python_sklearn": sklearn.__version__,
        "n_raw": len(raw),
        "hs_statistics": raw.Hs.describe(percentiles=[0.95]).to_dict(),
        "months": raw.Hs.groupby(raw.index.month).agg(["mean", "median"]).to_dict(),
        "features": list(features.columns), "wave_features": list(wave.columns), "horizons": {},
    }
    predictions = {}
    for h in (12, 24):
        print(f"Fitting and validating {h} h models", flush=True)
        # Index rows by verification time. Predictors come from the earlier issue time.
        offset = pd.Timedelta(hours=h)
        supervised = features.shift(h // 6).assign(target=raw.Hs).dropna()
        vtime = supervised.index
        issue = vtime - offset
        cut = pd.Timestamp("1993-01-01")
        train = vtime < cut
        test = vtime >= cut + pd.Timedelta(hours=24)
        assert issue[test].min() >= cut and vtime[train].max() < issue[test].min()
        splits = []
        for year in (1990, 1991, 1992):
            start = pd.Timestamp(year=year, month=1, day=1)
            end = pd.Timestamp(year=year + 1, month=1, day=1)
            earlier = vtime < start
            valid = (vtime >= start + pd.Timedelta(hours=24)) & (vtime < end)
            assert issue[valid].min() > vtime[earlier].max()
            splits.append((earlier, valid))
        y = supervised.target.to_numpy()
        x = supervised[features.columns].to_numpy()
        x_wave = supervised[wave.columns].to_numpy()
        selected = {}
        trials = {}
        for name in MODELS:
            selected[name], trials[name] = select_model(name, x, y, splits, args.jobs)
            print(h, name, selected[name], flush=True)
        nonlinear = min(MODELS[1:], key=lambda name: selected[name]["mean_rmse"])
        wave_selected = {
            name: select_model(name, x_wave, y, splits, args.jobs)[0]
            for name in ("LASSO", nonlinear)
        }
        preds = pd.DataFrame({"ERA5": y[test], "Persistence": supervised.Hs.to_numpy()[test]}, index=vtime[test])
        for name, config in selected.items():
            preds[name] = fit_model(name, config["params"], x[train], y[train]).predict(x[test])
        for name, config in wave_selected.items():
            preds[f"{name} wave only"] = fit_model(name, config["params"], x_wave[train], y[train]).predict(x_wave[test])
        threshold = float(np.quantile(y[train], 0.95))
        sample = bootstrap_indices(test.sum())
        metrics = {name: measure(y[test], preds[name].to_numpy(), threshold) for name in preds.columns[1:]}
        for m in metrics.values():
            m["rmse_gain_pct"] = 100 * (1 - m["rmse"] / metrics["Persistence"]["rmse"])
        keep = ("Persistence", *MODELS)
        report["horizons"][str(h)] = {
            "threshold": threshold, "n_high": int(np.sum(y[test] >= threshold)),
            "n_train": int(train.sum()), "n_test": int(test.sum()),
            "start_test": str(vtime[test].min()), "end_test": str(vtime[test].max()),
            "start_issue": str(issue[test].min()),
            "selected_nonlinear": nonlinear, "selected": selected,
            "wave_only_selected": wave_selected, "trials": trials, "metrics": metrics,
            "cv_sample_sizes": [[int(t.sum()), int(v.sum())] for t, v in splits],
            "ci_against_lasso": compare_rmse(y[test], preds[nonlinear].to_numpy(), preds["LASSO"].to_numpy(), sample),
            "ci_model_against_persistence": {
                name: compare_rmse(y[test], preds[name].to_numpy(), preds["Persistence"].to_numpy(), sample)
                for name in MODELS
            },
            "ci_against_wave_only": {
                name: compare_rmse(y[test], preds[name].to_numpy(), preds[f"{name} wave only"].to_numpy(), sample)
                for name in ("LASSO", nonlinear)
            },
            "yearly_rmse": {
                int(year): {name: float(np.sqrt(np.mean((g[name] - g["ERA5"]) ** 2))) for name in keep}
                for year, g in preds.groupby(preds.index.year)
            },
        }
        preds.index.name = "verification_time"
        preds.to_csv(args.output / f"predictions_{h}h.csv", float_format="%.9f")
        predictions[h] = preds

    assert predictions[12].index.equals(predictions[24].index)
    assert np.array_equal(predictions[12].ERA5, predictions[24].ERA5)
    assert np.isfinite(np.concatenate([x.to_numpy().ravel() for x in predictions.values()])).all()
    (args.output / "analysis.json").write_text(json.dumps(report, indent=2) + "\n")
    make_figures(raw, predictions, report, args.output)


if __name__ == "__main__":
    main()
