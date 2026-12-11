"""Orders saved from the Fabric Consumption Forecaster, kept to check and refit the model later.

Every saved order is one row of a CSV file: the nine inputs, named and ordered as in the
training data of the thesis notebook, the forecast the app gave, and a
fabric_consumption_yards column for the fabric the order actually used. That column stays
empty until the order has been cut; it is then filled in on the app's Saved orders page (or
in the file itself). The rows that have it are real orders with the columns of the training
data, so they can be uploaded on the File of orders page to check the model, and used later
to refit it. The app itself never refits the model.

The file is saved_orders/saved_orders.csv in the app folder, or the path given by the
FF_SAVED_ORDERS environment variable.
"""
from __future__ import annotations

import os
import threading
import uuid
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
INPUTS = ["order_quantity", "garment_type", "fabric_type", "fabric_width_cm",
          "pattern_complexity", "marker_efficiency", "defect_rate", "operator_experience",
          "season"]                                   # as in the training data
ACTUAL = "fabric_consumption_yards"                   # the training target, filled in later
FORECAST = ["method_used", "forecast_yd", "range_low_yd", "buy_yd", "conventional_bom_yd"]
COLUMNS = ["record_id", "saved_at", "order_id", *INPUTS, ACTUAL, *FORECAST,
           "model_saved_on", "source"]
TEXT = ["record_id", "saved_at", "order_id", "garment_type", "fabric_type",
        "pattern_complexity", "season", "method_used", "model_saved_on", "source"]
ID_COLUMNS = ("order_id", "order", "order_no", "po", "style")   # an order number in a file
EDITABLE = ["order_id", ACTUAL]
_LOCK = threading.Lock()          # the app's sessions share one process: one writer at a time


def path() -> Path:
    """The CSV file of saved orders (it need not exist yet)."""
    return Path(os.environ.get("FF_SAVED_ORDERS", HERE / "saved_orders" / "saved_orders.csv"))


def version() -> str:
    """Changes whenever the file changes, so the page can tell that its table is out of date."""
    try:
        stat = path().stat()
    except FileNotFoundError:
        return "none"
    return f"{stat.st_mtime_ns}-{stat.st_size}"


def _ordered(frame: pd.DataFrame) -> pd.DataFrame:
    """The known columns in their order, then any column added to the file by hand."""
    for col in COLUMNS:
        if col not in frame.columns:
            frame[col] = np.nan
    return frame[COLUMNS + [c for c in frame.columns if c not in COLUMNS]]


def load() -> pd.DataFrame:
    """All saved orders, oldest first; an empty table if none has been saved yet."""
    empty = pd.DataFrame({c: pd.Series(dtype=str if c in TEXT else float) for c in COLUMNS})
    if not path().is_file() or path().stat().st_size == 0:
        return empty
    frame = pd.read_csv(path(), dtype={c: str for c in TEXT})
    return _ordered(frame)


def _write(frame: pd.DataFrame) -> None:
    """Replace the file in one step, so that a crash cannot leave half a file behind."""
    target = path()
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(target.name + ".tmp")
    _ordered(frame).to_csv(temporary, index=False)
    os.replace(temporary, target)


def append(rows: pd.DataFrame) -> int:
    """Save new orders: a table with the INPUTS and FORECAST columns, and optionally
    order_id, ACTUAL, model_saved_on and source. Returns the number of orders saved."""
    new = rows.reindex(columns=COLUMNS).reset_index(drop=True)
    new["record_id"] = [uuid.uuid4().hex[:12] for _ in range(len(new))]
    new["saved_at"] = datetime.now().isoformat(sep=" ", timespec="seconds")
    for col in ["forecast_yd", "range_low_yd", "buy_yd", "conventional_bom_yd"]:
        new[col] = pd.to_numeric(new[col], errors="coerce").round(2)
    with _LOCK:
        old = load()
        _write(pd.concat([old, new], ignore_index=True) if len(old) else new)
    return len(new)


def _clean_ids(values: pd.Series) -> pd.Series:
    text = values.astype("object").where(values.notna(), None)
    text = text.map(lambda s: None if s is None or str(s).strip() == "" else str(s).strip())
    return text


def apply_edits(shown_ids, edited: pd.DataFrame) -> tuple[int, int]:
    """Write the changes made on the Saved orders page.

    `edited` is the table as the user left it, indexed by record_id; rows that were shown
    (`shown_ids`) but are no longer in it were deleted. Only the order number and the
    actual consumption can change. Orders saved meanwhile from another page or browser are
    kept. Returns (orders changed, orders deleted).
    """
    actual = pd.to_numeric(edited[ACTUAL], errors="coerce")
    if (actual <= 0).any():
        raise ValueError("The actual use must be above zero yards.")
    order_ids = _clean_ids(edited["order_id"])
    with _LOCK:
        frame = load().set_index("record_id")
        deleted = [i for i in set(shown_ids) - set(edited.index) if i in frame.index]
        frame = frame.drop(index=deleted)
        rows = edited.index.intersection(frame.index)
        before = frame.loc[rows, EDITABLE].astype("object")
        frame.loc[rows, "order_id"] = order_ids.loc[rows].to_numpy()
        frame.loc[rows, ACTUAL] = actual.loc[rows].to_numpy()
        after = frame.loc[rows, EDITABLE].astype("object")
        same = (before == after) | (before.isna() & after.isna())
        changed = int((~same).any(axis=1).sum())
        if changed or deleted:
            _write(frame.reset_index())
    return changed, len(deleted)


def from_order(forecast, fc, order_id: str | None = None) -> pd.DataFrame:
    """The row to save for an order forecast on the One order page."""
    return pd.DataFrame([{
        **forecast.order,
        "order_id": (order_id or "").strip() or None,
        "method_used": forecast.method, "forecast_yd": forecast.forecast_yd,
        "range_low_yd": forecast.low_yd, "buy_yd": forecast.buy_yd,
        "conventional_bom_yd": forecast.conventional_yd,
        "model_saved_on": fc.card["trained_on"], "source": "One order"}])


def from_file(results: pd.DataFrame, fc, name: str) -> pd.DataFrame:
    """The rows to save for a file forecast on the File of orders page. An order-number
    column and an actual-consumption column are kept when the file has them."""
    rows = results.copy()
    id_col = next((c for c in results.columns if c.lower() in ID_COLUMNS), None)
    rows["order_id"] = _clean_ids(results[id_col]) if id_col else None
    rows["model_saved_on"] = fc.card["trained_on"]
    rows["source"] = f"File {name}"
    return rows


def with_actual_use(frame: pd.DataFrame) -> pd.DataFrame:
    """The orders whose actual consumption is known, with the columns of the training data
    (and the order number first). The File of orders page accepts this file as it is."""
    known = frame[pd.to_numeric(frame[ACTUAL], errors="coerce").notna()]
    return known[["order_id", *INPUTS, ACTUAL]].reset_index(drop=True)
