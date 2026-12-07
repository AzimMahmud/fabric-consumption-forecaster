"""Checks that the Streamlit version shows the same answers as the Gradio app and the thesis.

    .venv/bin/python tests/test_streamlit_app.py
"""
from __future__ import annotations

import sys
from pathlib import Path

from streamlit.testing.v1 import AppTest

HERE = Path(__file__).resolve().parent.parent
APP = str(HERE / "streamlit_app.py")
GRADIO_APP = HERE.parent / "fabric-forecast-app"     # where the bundled copies come from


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


def test_page_loads_with_verified_model():
    at = _run()
    page = _html(at)
    assert "Model ready" in page and "files verified" in page
    assert "<svg" in page                      # the charts are drawn, not stripped
    assert "&#36;" in page and "US$" not in page   # "$" cannot start a formula
    assert [t.label for t in at.tabs] == ["One order", "File of orders", "Accuracy",
                                          "How to use it"]


def test_5000_shirts():
    page = _html(_run())                       # the default order is the 5000-shirt example
    for text in ("8,600", "8,384 yd", "1.677 yd per piece", "11,883"):
        assert text in page, text


def test_300_tshirts_example():
    at = _run()
    _button(at, "300 T-shirts").click().run()
    page = _html(at)
    assert "Fabric to buy for 300 T-shirts" in page and ">278<" in page


def test_50000_tshirts_are_flagged():
    at = _run()
    _button(at, "50,000 T-shirts (beyond training)").click().run()
    page = _html(at)
    assert "46,747" in page and "ff-note" in page


def test_unit_switch_keeps_the_answer():
    at = _run()
    at.selectbox(key="unit").set_value("cm").run()
    assert abs(at.number_input(key="width").value - 160.02) < 0.01
    assert "8,600" in _html(at)


def test_unusual_width_is_answered():
    at = _run()
    at.number_input(key="width").set_value(30.0).run()      # far below the trained widths
    assert not at.exception, at.exception
    assert "ff-buy-num" in _html(at)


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
    print(f"\n{len(tests) - failed} of {len(tests)} checks passed")
    sys.exit(1 if failed else 0)
