"""Checks that the Streamlit version shows the same answers as the Gradio app and the thesis,
forecasts only when asked to, and saves orders correctly.

    .venv/bin/python tests/test_streamlit_app.py
"""
from __future__ import annotations

import functools
import os
import sys
import tempfile
from pathlib import Path

import pandas as pd
from streamlit.testing.v1 import AppTest

HERE = Path(__file__).resolve().parent.parent
APP = str(HERE / "streamlit_app.py")
GRADIO_APP = HERE.parent / "fabric-forecast-app"     # where the bundled copies come from
# every check saves into a temporary file, never into the app's own saved_orders folder
STORE = Path(tempfile.mkdtemp(prefix="ff-saved-")) / "saved_orders.csv"
os.environ["FF_SAVED_ORDERS"] = str(STORE)
sys.path.insert(0, str(HERE))

import saved_orders as saved                         # noqa: E402
from forecaster import Forecaster                    # noqa: E402

STALE = "The inputs have changed"


def _run() -> AppTest:
    at = AppTest.from_file(APP, default_timeout=180)
    at.run()
    assert not at.exception, at.exception
    return at


def _html(at: AppTest) -> str:
    """The app's HTML blocks, which streamlit_app.show() draws with st.markdown."""
    return "\n".join(m.value for m in at.markdown)


def _button(at: AppTest, label: str):
    return next(b for b in at.button if b.label == label)


def _empty_store() -> None:
    STORE.unlink(missing_ok=True)


@functools.lru_cache(maxsize=1)
def _forecaster() -> Forecaster:
    return Forecaster(HERE / "models")


def test_page_loads_with_verified_model():
    at = _run()
    page = _html(at)
    assert "Model ready" in page and "files verified" in page
    assert "<svg" in page                      # the charts are drawn, not stripped
    assert "&#36;" in page and "US$" not in page   # "$" cannot start a formula
    assert [t.label for t in at.tabs] == ["One order", "File of orders", "Saved orders",
                                          "Accuracy", "How to use it"]


def test_5000_shirts():
    page = _html(_run())                       # the default order is the 5000-shirt example
    for text in ("8,600", "8,384 yd", "1.677 yd per piece", "11,883"):
        assert text in page, text


def test_300_tshirts_example():
    at = _run()
    _button(at, "300 T-shirts").click().run()  # an example is forecast at once
    page = _html(at)
    assert "Fabric to buy for 300 T-shirts" in page and ">278<" in page
    assert STALE not in page


def test_50000_tshirts_are_flagged():
    at = _run()
    _button(at, "50,000 T-shirts (beyond training)").click().run()
    page = _html(at)
    assert "46,747" in page and "ff-note" in page


def test_answer_waits_for_the_button():
    at = _run()
    at.number_input(key="qty").set_value(1000).run()
    page = _html(at)
    assert "Fabric to buy for 5,000 shirts" in page and STALE in page   # old answer, marked
    assert _button(at, "Save this order").disabled
    _button(at, "Forecast this order").click().run()
    page = _html(at)
    assert "Fabric to buy for 1,000 shirts" in page and STALE not in page


def test_unit_switch_keeps_the_answer():
    at = _run()
    at.selectbox(key="unit").set_value("cm").run()
    assert abs(at.number_input(key="width").value - 160.02) < 0.01
    page = _html(at)
    assert "8,600" in page and STALE not in page   # the same width, so the answer stands


def test_unusual_width_is_answered():
    at = _run()
    at.number_input(key="width").set_value(30.0).run()      # far below the trained widths
    _button(at, "Forecast this order").click().run()
    assert not at.exception, at.exception
    page = _html(at)
    assert "ff-buy-num" in page and "outside the range the models were trained on" in page


def test_save_this_order():
    _empty_store()
    at = _run()
    at.text_input(key="order_id").set_value("PO-7").run()
    _button(at, "Save this order").click().run()
    rows = saved.load()
    assert len(rows) == 1, rows
    row = rows.iloc[0]
    assert row["order_id"] == "PO-7" and row["order_quantity"] == 5000
    assert row["garment_type"] == "Shirt" and abs(row["fabric_width_cm"] - 160.02) < 1e-9
    assert abs(row["buy_yd"] - 8600.12) < 0.01 and pd.isna(row[saved.ACTUAL])
    assert row["source"] == "One order" and row["model_saved_on"] == _forecaster().card["trained_on"]
    page = _html(at)
    assert "Saved as <b>PO-7</b>" in page and "<b>1</b> saved order;" in page
    assert _button(at, "Save this order").disabled            # saved once only
    assert at.text_input(key="order_id").value == ""          # ready for the next order


def test_sample_file_cannot_be_saved():
    at = _run()
    _button(at, "Use the sample file").click().run()
    assert _button(at, "Save these orders").disabled
    assert "synthetic test orders, so it cannot be saved" in _html(at)


def test_saved_orders_can_be_completed_and_corrected():
    _empty_store()
    fc = _forecaster()
    r = fc.forecast_order(order_quantity=300, garment_type="T-Shirt",
                          pattern_complexity="Simple", fabric_type="Cotton",
                          fabric_width_cm=160.02, marker_efficiency=85, defect_rate=2,
                          operator_experience=10, season="Summer")
    saved.append(saved.from_order(r, fc, "A-1"))
    saved.append(saved.from_order(r, fc, "A-2"))
    shown = saved.load().set_index("record_id")              # what the page shows
    saved.append(saved.from_order(r, fc, "A-3"))             # saved meanwhile elsewhere
    first, second = shown.index[:2]
    edited = shown.drop(index=second)                        # A-2 deleted on the page
    edited.loc[first, saved.ACTUAL] = 265.5
    edited.loc[first, "order_id"] = " A-1b "
    assert saved.apply_edits(shown.index, edited) == (1, 1)
    after = saved.load()
    assert list(after["order_id"]) == ["A-1b", "A-3"], after["order_id"]
    assert after.loc[0, saved.ACTUAL] == 265.5 and pd.isna(after.loc[1, saved.ACTUAL])
    edited.loc[first, saved.ACTUAL] = -1.0
    try:
        saved.apply_edits(shown.index, edited)
    except ValueError:
        pass
    else:
        raise AssertionError("a negative actual use was accepted")
    training = saved.with_actual_use(saved.load())
    assert list(training.columns) == ["order_id", *saved.INPUTS, saved.ACTUAL]
    assert len(training) == 1


def test_saved_file_orders_reproduce_table_4_14():
    """A file saved with its actual use comes back with the columns of the training data,
    and File of orders accepts it as it is."""
    _empty_store()
    fc = _forecaster()
    sample = pd.read_csv(HERE / "sample_data" / "sample_orders.csv")
    res, _, _ = fc.forecast_table(sample)
    assert saved.append(saved.from_file(res, fc, "orders.csv")) == 25
    training = saved.with_actual_use(saved.load())
    cols = [*saved.INPUTS, saved.ACTUAL]
    pd.testing.assert_frame_equal(training[cols], sample[cols], check_dtype=False)
    _, scores, _ = fc.forecast_table(training)
    assert round(scores.loc["Linear regression (ratio)", "MAPE (%)"], 2) == 1.01   # Table 4.14


def test_sample_file_reproduces_table_4_14():
    at = _run()
    _button(at, "Use the sample file").click().run()
    assert not at.exception, at.exception
    page = _html(at)
    assert "Fabric to buy for the whole file" in page and "25" in page
    scores = at.dataframe[-1].value
    row = scores[scores["Method"] == "Linear regression (ratio)"].iloc[0]
    assert row["Average error"] == "1.0%", row       # MAPE 1.01% in Table 4.14
    assert row["Typical miss (MAE, yd)"] == "48", row
    assert row["RMSE (yd)"] == "90", row               # 89.76


def test_accuracy_tab():
    page = _html(_run())
    assert "How accurate is it?" in page and "Recalibrated multiplier" in page


def test_bundled_copies_match_the_gradio_app():
    """forecaster.py, charts.py, the models, styles and sample files are copies; they must
    stay identical to the Gradio app's. Skipped where that folder is absent (on a server)."""
    if not GRADIO_APP.is_dir():
        print("        (skipped: ../fabric-forecast-app not found)")
        return
    paths = ["forecaster.py", "charts.py"]
    for folder in ("models", "assets", "sample_data"):
        paths += [str(f.relative_to(GRADIO_APP)) for f in sorted((GRADIO_APP / folder).rglob("*"))
                  if f.is_file() and "__pycache__" not in f.parts]
    differ = [p for p in paths
              if not (HERE / p).is_file() or (HERE / p).read_bytes() != (GRADIO_APP / p).read_bytes()]
    assert not differ, f"copy these again from ../fabric-forecast-app: {differ}"


if __name__ == "__main__":
    tests = [(n, f) for n, f in sorted(globals().items()) if n.startswith("test_")]
    failed = 0
    for name, test in tests:
        try:
            test()
            print(f"passed  {name}")
        except Exception as exc:                  # noqa: BLE001 - report and go on
            failed += 1
            print(f"FAILED  {name}: {exc!r}")
    _empty_store()
    print(f"\n{len(tests) - failed} of {len(tests)} checks passed")
    sys.exit(1 if failed else 0)
