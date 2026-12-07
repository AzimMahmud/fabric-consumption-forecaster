"""Forecasting engine of the Fabric Consumption Forecaster.

It loads the model selected in the thesis and turns garment orders into fabric forecasts.
The model is a linear regression that predicts the ratio of actual consumption to the
buffer-free BOM estimate; the forecast in yards is that ratio times the BOM estimate.
This file never trains anything. It has no user interface, so it can also be used from a
script:

    from forecaster import Forecaster

    fc = Forecaster("models")
    answer = fc.forecast_order(order_quantity=5000, garment_type="Shirt",
                               pattern_complexity="Medium", fabric_type="Cotton",
                               fabric_width_cm=160.02, marker_efficiency=82,
                               defect_rate=3, operator_experience=8, season="Summer")
    print(answer.method, round(answer.forecast_yd), round(answer.buy_yd))

The 90% ranges and the accuracy figures come from `model_card.json`, which the study's
notebook writes next to the model files (its Section 17).
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
import time
from dataclasses import dataclass, field
from importlib import metadata
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

log = logging.getLogger("fabric_forecaster")

CONVENTIONAL = "Conventional BOM"
RECALIBRATED = "Recalibrated BOM"
RATIO_MODEL = "Linear regression (ratio)"
METHODS = [CONVENTIONAL, RECALIBRATED, RATIO_MODEL]
# the models of the preliminary experiment (they predict yards), kept for comparison only;
# never used for the forecast
COMPARISON_DIR = "comparison"
COMPARISON_NAMES = {"LSTM": "LSTM (yards)", "XGBoost": "XGBoost (yards)",
                    "Random forest": "Random forest (yards)",
                    "Linear regression": "Linear regression (yards)", "Ensemble": "Ensemble (yards)"}
FAR_ABOVE = 10                          # times the largest trained size: ranges less reliable
MAX_ROWS = 20_000                       # largest file accepted in one go

LABELS = {                              # how each input is named in messages
    "order_quantity": "Order quantity",
    "garment_type": "Garment type",
    "fabric_type": "Fabric type",
    "fabric_width_cm": "Fabric width",
    "pattern_complexity": "Pattern complexity",
    "marker_efficiency": "Marker efficiency",
    "defect_rate": "Defect rate",
    "operator_experience": "Operator experience",
    "season": "Season",
}
UNITS = {"fabric_width_cm": " cm", "marker_efficiency": "%", "defect_rate": "%",
         "operator_experience": " years", "order_quantity": " pieces"}


class OrderError(ValueError):
    """An order the forecaster cannot answer for. The message says what to fix."""


class ModelFilesError(RuntimeError):
    """A model file is missing, or does not match the checksum recorded for it."""


@dataclass
class OrderForecast:
    """The answer for one order. All quantities are total yards for the whole order."""

    order: dict
    method: str                    # the model, or the recalibrated BOM as a fallback
    forecast_yd: float             # best estimate of the fabric the order will use
    low_yd: float | None           # bottom of the 90% range
    buy_yd: float                  # the order-to-cover quantity: top of the 90% range
    band: str | None               # the order-size band, e.g. "1,001-2,500"
    reason: str                    # one sentence on why this method was used
    methods: pd.DataFrame          # every method side by side
    conventional_yd: float         # what the conventional BOM (+5%) would order
    notes: list[str] = field(default_factory=list)

    @property
    def quantity(self) -> int:
        return int(self.order["order_quantity"])

    @property
    def per_piece_yd(self) -> float:
        return self.forecast_yd / self.quantity

    @property
    def saving_yd(self) -> float:
        """Fabric saved against the conventional BOM (negative = this buys more)."""
        return self.conventional_yd - self.buy_yd


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _rows(mask: pd.Series, limit: int = 5) -> str:
    """'rows 2, 5 and 9' - counting the first order in the file as row 1."""
    idx = [str(i + 1) for i in np.flatnonzero(mask.to_numpy())]
    more = len(idx) - limit
    idx = idx[:limit]
    text = idx[0] if len(idx) == 1 else ", ".join(idx[:-1]) + " and " + idx[-1]
    word = "row" if len(idx) == 1 and more <= 0 else "rows"
    return f"{word} {text}" + (f" (and {more} more)" if more > 0 else "")


class Forecaster:
    """Loads the trained models once, then forecasts orders on demand."""

    def __init__(self, model_dir: str | os.PathLike = "models", verify: bool = True):
        self.model_dir = Path(model_dir)
        started = time.perf_counter()
        card_path = self.model_dir / "model_card.json"
        if not card_path.is_file():
            raise ModelFilesError(f"No model_card.json in {self.model_dir.resolve()}. "
                                  "Point the app at the folder holding the trained models.")
        self.card = json.loads(card_path.read_text(encoding="utf-8"))
        self.verified = self._verify_files() if verify else False
        self.version_notes = self._check_versions()

        # joblib files are pickles, and loading a pickle can run code. These are the app's
        # own model files, and _verify_files() has just checked each one against the SHA-256
        # recorded when they were saved, so only those exact files are loaded.
        files = self.card["files"]
        self.encoder = joblib.load(self.model_dir / files["encoder"])
        self.model = joblib.load(self.model_dir / files["model"])
        self.deployed = self.card["model"]["name"]

        inputs = self.card["inputs"]
        self.numeric, self.categorical = inputs["numeric"], inputs["categorical"]
        self.columns = self.numeric + self.categorical
        self.target = inputs["target"]
        self.categories = inputs["categories"]
        self.trained_range = {k: tuple(v) for k, v in inputs["trained_range"].items()}
        self.fabric_widths_cm = inputs["fabric_widths_cm"]

        bom = self.card["bom"]
        self.garment_base_m = bom["garment_base_m"]
        self.complexity_mult = bom["complexity_mult"]
        self.width_ref_cm = bom["width_ref_cm"]
        self.meters_to_yards = bom["meters_to_yards"]
        self.beta_conventional = bom["beta_conventional"]
        self.beta_recalibrated = bom["beta_recalibrated"]

        self.ratios = {k: (tuple(v) if v else None) for k, v in self.card["interval_ratios"].items()}
        self.bands = [tuple(b) for b in self.card["bands"]]
        self.results = self.card["results"]
        self.band_mape = dict(self.results["test"]["band_mape"])
        self.comparison = self._load_comparison(verify)
        self.comparison_names = list(COMPARISON_NAMES.values()) if self.comparison else []
        self.all_methods = [*METHODS, *self.comparison_names]
        self.comparison_metrics = {}
        if self.comparison:
            old = self.comparison["card"]
            for key, name in COMPARISON_NAMES.items():
                self.band_mape[name] = old["band_mape"][key]
                self.comparison_metrics[name] = old["test_metrics"][key]
        self.load_seconds = time.perf_counter() - started
        log.info("loaded the model from %s in %.1f s (checksums %s)", self.model_dir.resolve(),
                 self.load_seconds, "verified" if self.verified else "not checked")

    # ---- loading -------------------------------------------------------------------------
    def _verify_files(self, folder: Path | None = None) -> bool:
        """Compare every model file with the SHA-256 recorded when it was saved."""
        folder = folder or self.model_dir
        sums = folder / "SHA256SUMS"
        if not sums.is_file():
            raise ModelFilesError(f"No SHA256SUMS file in {folder.resolve()}, so the "
                                  "model files cannot be checked.")
        problems = []
        for line in sums.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            expected, name = line.split(maxsplit=1)
            path = folder / name.strip().lstrip("*")
            if not path.is_file():
                problems.append(f"{path.name} is missing")
            elif _sha256(path) != expected:
                problems.append(f"{path.name} has changed since it was saved")
        if problems:
            raise ModelFilesError("The model files do not match the trained models: "
                                  + "; ".join(problems) + ".")
        return True

    def _check_versions(self) -> list[str]:
        """Library versions that differ from the ones the models were saved with."""
        notes = []
        for package, saved in self.card.get("software", {}).items():
            if package == "python":
                continue
            try:
                installed = metadata.version(package)
            except metadata.PackageNotFoundError:
                continue
            if installed != saved:
                notes.append(f"{package} {installed} is installed; the models were saved "
                              f"with {saved}")
        for note in notes:
            log.warning(note)
        return notes

    def _load_comparison(self, verify: bool):
        """The comparison models (they predict yards). None if they are not present."""
        folder = self.model_dir / COMPARISON_DIR
        if not (folder / "model_card.json").is_file():
            return None
        card = json.loads((folder / "model_card.json").read_text(encoding="utf-8"))
        if verify:
            self._verify_files(folder)
        files = card["files"]
        return {"card": card,
                "encoder": joblib.load(folder / files["encoder"]),
                "models": {n: joblib.load(folder / files[n])
                           for n in ("Linear regression", "Random forest", "XGBoost")},
                "scaler": joblib.load(folder / files["LSTM scaler"]),
                "lstm": self._load_lstm(folder / files["LSTM"]),
                "weights": card["ensemble_weights"]}

    @staticmethod
    def _load_lstm(path: Path):
        os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")      # keep TensorFlow quiet
        from tensorflow import keras                             # slow import, so done here
        return keras.models.load_model(path)

    def _predict_comparison(self, frame: pd.DataFrame) -> dict:
        """The comparison models' forecasts in yards, under their display names."""
        c = self.comparison
        A = c["encoder"].transform(frame[self.columns])
        out = {n: m.predict(A) for n, m in c["models"].items()}
        out["LSTM"] = c["lstm"].predict(
            c["scaler"].transform(A).reshape(-1, 1, A.shape[1]), verbose=0).ravel()
        out["Ensemble"] = sum(c["weights"][n] * out[n] for n in c["weights"])
        return {COMPARISON_NAMES[k]: v for k, v in out.items()}

    # ---- checking orders -------------------------------------------------------------------
    def clean(self, frame: pd.DataFrame) -> pd.DataFrame:
        """Check a table of orders and tidy it up, or raise OrderError saying what to fix.

        Column names are matched ignoring case and spaces, category values ignoring case.
        Any extra columns (an order number, a style code) are kept as they are.
        """
        if len(frame) == 0:
            raise OrderError("The file has no orders in it.")
        if len(frame) > MAX_ROWS:
            raise OrderError(f"The file has {len(frame):,} orders; the limit is {MAX_ROWS:,} "
                             "at a time. Split it into smaller files.")
        frame = frame.copy()
        frame.columns = [str(c).strip() for c in frame.columns]
        lookup = {c.lower().replace(" ", "_"): c for c in frame.columns}
        frame = frame.rename(columns={lookup[c]: c for c in [*self.columns, self.target]
                                      if c in lookup and lookup[c] != c})

        missing = [c for c in self.columns if c not in frame.columns]
        if missing:
            raise OrderError(f"The file has no {', '.join(missing)} "
                             f"column{'s' if len(missing) > 1 else ''}. Every order needs: "
                             f"{', '.join(self.columns)}.")

        for col, allowed in self.categories.items():
            raw = frame[col].astype(str).str.strip()
            blank = frame[col].isna() | (raw == "")
            if blank.any():
                raise OrderError(f"{LABELS[col]} is empty in {_rows(blank)}. Use one of: "
                                 f"{', '.join(allowed)}.")
            mapped = raw.str.lower().map({a.lower(): a for a in allowed})
            bad = mapped.isna()
            if bad.any():
                example = raw[bad].iloc[0]
                raise OrderError(f"{LABELS[col]} '{example}' in {_rows(bad)} is not one the "
                                 f"models were trained on. Use one of: {', '.join(allowed)}.")
            frame[col] = mapped

        for col in self.numeric:
            values = pd.to_numeric(frame[col], errors="coerce")
            bad = values.isna() | ~np.isfinite(values.fillna(0))
            if bad.any():
                raise OrderError(f"{LABELS[col]} must be a number; check {_rows(bad)}.")
            frame[col] = values

        qty = frame["order_quantity"]
        bad = (qty <= 0) | (qty % 1 != 0)
        if bad.any():
            raise OrderError(f"Order quantity must be a whole number of pieces above zero; "
                             f"check {_rows(bad)}.")
        frame["order_quantity"] = qty.astype("int64")
        limits = {   # values that make no physical sense, as opposed to merely unusual ones
            "fabric_width_cm": (frame["fabric_width_cm"] <= 0, "above 0 cm"),
            "marker_efficiency": ((frame["marker_efficiency"] <= 0)
                                  | (frame["marker_efficiency"] > 100), "above 0% and at most 100%"),
            "defect_rate": ((frame["defect_rate"] < 0) | (frame["defect_rate"] >= 100),
                            "at least 0% and below 100%"),
            "operator_experience": (frame["operator_experience"] < 0, "zero or more years"),
        }
        for col, (bad, text) in limits.items():
            if bad.any():
                raise OrderError(f"{LABELS[col]} must be {text}; check {_rows(bad)}.")

        if self.target in frame.columns:
            actual = pd.to_numeric(frame[self.target], errors="coerce")
            if actual.isna().any() or (actual <= 0).any():
                log.info("ignoring the %s column: it is incomplete or not positive", self.target)
                frame = frame.drop(columns=[self.target])
            else:
                frame[self.target] = actual
        return frame

    def range_notes(self, frame: pd.DataFrame) -> list[str]:
        """Plain-language notes on inputs outside what the models were trained on."""
        one = len(frame) == 1

        def subject(n, verb_one, verb_many):
            return f"This order {verb_one}" if one else (
                f"{n:,} order{'s' if n > 1 else ''} {verb_many if n > 1 else verb_one}")

        notes = []
        qty = frame["order_quantity"]
        smallest, largest = self.trained_range["order_quantity"]
        n = int(((qty > largest) | (qty < smallest)).sum())
        if n:
            notes.append(f"{subject(n, 'has', 'have')} an order quantity outside the sizes the "
                         f"model was trained on ({smallest:,.0f} to {largest:,.0f} pieces). On "
                         "simulated data the forecast scales with quantity, but this has not been "
                         "checked on real orders; compare it with the recalibrated BOM.")
        n = int((qty > FAR_ABOVE * largest).sum())
        if n:
            notes.append(f"{subject(n, 'is', 'are')} above {FAR_ABOVE * largest:,.0f} pieces. At "
                         "such sizes the 90% range was less reliable even on simulated orders.")
        for col in ["fabric_width_cm", "marker_efficiency", "defect_rate", "operator_experience"]:
            lo, hi = self.trained_range[col]
            n = int(((frame[col] < lo) | (frame[col] > hi)).sum())
            if n:
                notes.append(f"{subject(n, 'has', 'have')} a {LABELS[col].lower()} outside the "
                             f"range the models were trained on ({lo:g} to {hi:g}{UNITS[col]}), "
                             "so the model forecasts there are extrapolations.")
        return notes

    # ---- forecasting -----------------------------------------------------------------------
    def bom_base_yards(self, frame: pd.DataFrame) -> np.ndarray:
        """The buffer-free BOM estimate (Eq. 2.1 with beta = 1), in yards."""
        base = frame["garment_type"].map(self.garment_base_m).to_numpy()
        comp = frame["pattern_complexity"].map(self.complexity_mult).to_numpy()
        return (frame["order_quantity"].to_numpy() * base
                * (self.width_ref_cm / frame["fabric_width_cm"].to_numpy())
                * comp * self.meters_to_yards)

    def predict_all(self, frame: pd.DataFrame) -> pd.DataFrame:
        """Every method's forecast, in total yards, for a checked table of orders."""
        struct = self.bom_base_yards(frame)
        out = pd.DataFrame(index=frame.index)
        out[CONVENTIONAL] = struct * self.beta_conventional
        out[RECALIBRATED] = struct * self.beta_recalibrated
        out[self.deployed] = struct * self.model.predict(self.encoder.transform(frame[self.columns]))
        if self.comparison:
            for name, values in self._predict_comparison(frame).items():
                out[name] = values
        return out

    def recommend(self, preds: pd.DataFrame):
        """The method used for each order, its forecast and its 90% range.

        The model is used for every order. A linear model can give zero or less for inputs
        far outside its training data; such an order falls back to the recalibrated BOM.
        """
        use_model = preds[self.deployed].to_numpy() > 0
        method = np.where(use_model, self.deployed, RECALIBRATED)
        value = np.where(use_model, preds[self.deployed], preds[RECALIBRATED]).astype(float)
        low = np.full(len(value), np.nan)
        high = np.full(len(value), np.nan)
        for name, mask in [(self.deployed, use_model), (RECALIBRATED, ~use_model)]:
            ratio = self.ratios[name]
            low[mask], high[mask] = value[mask] * ratio[0], value[mask] * ratio[1]
        return method, value, low, high

    def band_of(self, quantity: int) -> str | None:
        for lo, hi in self.bands:
            if lo <= quantity <= hi:
                return f"{lo:,}-{hi:,}"
        return None

    def _reason(self, method: str, band: str | None) -> str:
        if method == RECALIBRATED:
            return ("The model gave zero or less for these inputs, which cannot be right, so "
                    "the forecast comes from the recalibrated BOM. Check the inputs.")
        text = ("It starts from the BOM estimate and corrects it for marker efficiency, defect "
                "rate and operator experience.")
        if band is None:
            return text
        recal, dep = self.band_mape[RECALIBRATED][band], self.band_mape[self.deployed][band]
        return (f"{text} For test orders of {band.replace('-', '–')} pieces its average error was {dep:.1f}%, "
                f"against {recal:.1f}% for the recalibrated BOM (synthetic data).")

    def forecast_order(self, **order) -> OrderForecast:
        """Forecast one order given as keyword arguments (the nine input columns)."""
        frame = self.clean(pd.DataFrame([order]))
        preds = self.predict_all(frame)
        method, value, low, high = self.recommend(preds)
        quantity = int(frame["order_quantity"].iloc[0])
        band = self.band_of(quantity)

        rows = []
        for name in self.all_methods:
            p = float(preds[name].iloc[0])
            ratio = self.ratios.get(name)
            # no range for the conventional BOM: it is the factory's current rule, and its
            # range (the same as the recalibrated BOM's) would sit below its own forecast
            usable = ratio is not None and p > 0 and name != CONVENTIONAL
            rows.append({
                "Method": name,
                "Forecast (yd)": p,
                "Range low (yd)": p * ratio[0] if usable else np.nan,
                "Range high (yd)": p * ratio[1] if usable else np.nan,
                "Average error at this size (%)": (self.band_mape.get(name, {}).get(band, np.nan)
                                                   if band else np.nan),
                "Used": name == method[0],
            })
        forecast = float(value[0])
        buy = float(high[0])
        notes = self.range_notes(frame)
        return OrderForecast(
            order=frame.iloc[0][self.columns].to_dict(),
            method=str(method[0]), forecast_yd=forecast,
            low_yd=float(low[0]), buy_yd=buy,
            band=band, reason=self._reason(str(method[0]), band),
            methods=pd.DataFrame(rows), conventional_yd=float(preds[CONVENTIONAL].iloc[0]),
            notes=notes)

    def forecast_table(self, frame: pd.DataFrame):
        """Forecast every order in a table.

        Returns (results, scores, notes). `results` keeps the input columns and adds the
        recommended forecast and of every method. `scores` compares the methods with
        the actual consumption when the file has a fabric_consumption_yards column, else None.
        """
        clean = self.clean(frame)
        preds = self.predict_all(clean)
        method, value, low, high = self.recommend(preds)

        results = clean.reset_index(drop=True).copy()
        results["method_used"] = method
        results["forecast_yd"] = value
        results["yd_per_piece"] = value / results["order_quantity"].to_numpy()
        results["range_low_yd"] = low
        results["buy_yd"] = high
        results["conventional_bom_yd"] = preds[CONVENTIONAL].to_numpy()
        results["saving_vs_conventional_yd"] = results["conventional_bom_yd"] - results["buy_yd"]
        for name in self.all_methods:
            results[f"{name} (yd)"] = preds[name].to_numpy()

        scores = None
        if self.target in clean.columns:
            truth = clean[self.target].to_numpy()
            rows = [_metrics(truth, preds[name].to_numpy(), name) for name in self.all_methods]
            scores = pd.DataFrame(rows).set_index("Method").sort_values("RMSE (yd)")
            results["inside_range"] = (truth >= low) & (truth <= high)
        return results, scores, self.range_notes(clean)


def _metrics(y_true, y_pred, name):
    """RMSE, MAE, R2 and MAPE, computed the same way as in the thesis notebook."""
    err = y_true - y_pred
    return {"Method": name,
            "RMSE (yd)": float(np.sqrt(np.mean(err ** 2))),
            "MAE (yd)": float(np.mean(np.abs(err))),
            "R2": float(1 - np.sum(err ** 2) / np.sum((y_true - np.mean(y_true)) ** 2)),
            "MAPE (%)": float(np.mean(np.abs(err / y_true)) * 100)}
