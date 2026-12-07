"""Fabric Consumption Forecaster, Streamlit version.

    ./run_streamlit.sh                    # Linux or macOS, with uv
    uv run --with-requirements requirements.txt streamlit run streamlit_app.py

The Gradio app in ../fabric-forecast-app is the version described in the thesis. This page
offers the same four tabs with the same engine, model files and wording (views.py); only
the page framework differs. The forecast updates as soon as an input changes.
"""
from __future__ import annotations

import io
import logging
from html import escape

import pandas as pd
import streamlit as st

import views as v
from views import Forecaster, OrderError

log = logging.getLogger("fabric_forecaster.streamlit")

DEFAULTS = {"garment": "Shirt", "qty": 5000, "complexity": "Medium", "fabric": "Cotton",
            "width": 63.0, "unit": "in", "efficiency": 82.0, "defect": 3.0, "experience": 8,
            "season": "Summer", "price": v.DEFAULT_PRICE}
EXAMPLES = {  # the examples of the Gradio app and of Section 4 of the thesis
    "5,000 shirts": dict(qty=5000, garment="Shirt", complexity="Medium", fabric="Cotton",
                         width=63.0, unit="in", efficiency=82.0, defect=3.0, experience=8,
                         season="Summer"),
    "300 T-shirts": dict(qty=300, garment="T-Shirt", complexity="Simple", fabric="Cotton",
                         width=63.0, unit="in", efficiency=85.0, defect=2.0, experience=10,
                         season="Summer"),
    "4,200 jackets": dict(qty=4200, garment="Jacket", complexity="Complex", fabric="Denim",
                          width=55.0, unit="in", efficiency=72.0, defect=8.0, experience=2,
                          season="Fall"),
    "50,000 T-shirts (beyond training)": dict(
        qty=50000, garment="T-Shirt", complexity="Simple", fabric="Cotton", width=63.0,
        unit="in", efficiency=85.0, defect=2.0, experience=10, season="Summer"),
}
EMPTY_FILE = ('<div class="ff-empty"><b>No file yet.</b> Upload a CSV file of orders, or '
              'choose <b>Use the sample file</b> to forecast 25 test orders whose actual '
              'consumption is known.</div>')
# Streamlit-specific layout rules, added to the Gradio app's own style sheet.
EXTRA_CSS = """
/* compact layout: less space between and around elements */
header[data-testid="stHeader"] { display: none; }
.block-container { max-width: 1240px; padding: 0.9rem 1.2rem 0.6rem; }
.stApp { font-family: "Fira Sans", "Segoe UI", system-ui, sans-serif; }
[data-testid="stVerticalBlock"] { gap: 0.35rem; }
[data-testid="stMarkdownContainer"] { margin-bottom: 0 !important; }  /* Streamlit uses -14px */
[data-testid="stHorizontalBlock"] { gap: 0.7rem; }
[data-testid="stWidgetLabel"] { min-height: 0; margin-bottom: 0.1rem; }
[data-testid="stSlider"] { padding-bottom: 0; margin-bottom: -0.4rem; }
[data-baseweb="tab-panel"] { padding-top: 0.5rem; }
[data-testid="stExpander"] summary { padding-top: 0.3rem; padding-bottom: 0.3rem; }
[data-testid="stExpanderDetails"] { padding-top: 0.2rem; padding-bottom: 0.4rem; }
.stButton button, .stDownloadButton button { min-height: 2rem; padding: 0.15rem 0.7rem; }
.ff-header { padding: 0 2px 6px; margin-bottom: 0; gap: 12px; }
.ff-mark { width: 36px; height: 36px; }
.ff-header h1 { font-size: 1.4rem; padding: 0; }
.ff-header p { margin: 1px 0 0; font-size: 0.88rem; }
.ff-form h3 { font-size: 0.95rem; margin: 6px 0 0; padding: 0; }
.ff-hint { margin: -2px 0 0; font-size: 0.8rem; line-height: 1.35; color: var(--ff-ink-2); }
.ff-result { padding: 0; }
.ff-result .ff-scroll svg, .stExpander .ff-scroll svg { max-width: 600px; }
.ff-buy-num { font-size: 2.8rem; }
.ff-buy-unit { font-size: 1.15rem; }
.ff-sub, .ff-why, .ff-compare { margin: 4px 0 0 !important; line-height: 1.4; }
.ff-note { margin: 6px 0 0 !important; padding: 6px 10px; }
.ff-figures { margin: 6px 0 2px; }
.ff-figures .v { font-size: 1.25rem; }
.ff-empty { padding: 12px 4px; }
.ff-section h2 { font-size: 1.15rem; margin: 10px 0 2px; padding: 0; }
.ff-section p { margin: 2px 0 6px; line-height: 1.45; }
.ff-footer { margin-top: 10px; padding-top: 6px; font-size: 0.75rem; }
"""


@st.cache_resource(show_spinner="Loading the model and checking its files...")
def load_forecaster() -> Forecaster:
    logging.basicConfig(level="INFO", datefmt="%H:%M:%S",
                        format="%(asctime)s %(levelname)-7s %(message)s")
    for noisy in ("absl", "urllib3", "watchdog"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    return Forecaster(v.MODELS_DIR)


@st.cache_data
def page_css(extra: str) -> str:
    """The app's style sheet with the bundled fonts; cached per version of the extra rules."""
    css = (v.ASSETS / "style.css").read_text(encoding="utf-8")
    return f"<style>{v._font_faces()}\n{css}\n{extra}</style>"


def show(html: str, where=st) -> None:
    """Draw a block of the app's HTML. st.html removes SVG (the charts), so st.markdown is
    used; newlines are removed so no line is read as Markdown, and "$" is escaped so that
    "US$6,895 ... US$2.10" is not read as a formula."""
    where.markdown(html.replace("\n", " ").replace("$", "&#36;"), unsafe_allow_html=True)


def read_upload(data: bytes) -> pd.DataFrame:
    """The uploaded CSV file as a table; like the Gradio app, it accepts UTF-8 or Latin-1."""
    for encoding in ("utf-8-sig", "latin-1"):
        try:
            text = data.decode(encoding)
        except UnicodeDecodeError:
            continue
        return pd.read_csv(io.StringIO(text), sep=None, engine="python")
    raise OrderError("The file could not be read as text. Save it as a CSV file.")


# ---- callbacks (they run before the page is drawn again) --------------------------------------
def use_example(name: str) -> None:
    st.session_state.update(EXAMPLES[name])


def switch_unit() -> None:
    """Keep the same physical width when the user switches between in and cm."""
    width = st.session_state.get("width")
    if width is not None:
        st.session_state.width = (round(width * 2.54, 2) if st.session_state.unit == "cm"
                                  else round(width / 2.54, 2))


def use_sample() -> None:
    st.session_state.file_source = "sample"


def new_upload() -> None:
    st.session_state.file_source = "upload"


# ---- the tabs -----------------------------------------------------------------------------------
def one_order_tab(fc: Forecaster) -> None:
    cats, rng = fc.categories, fc.trained_range
    trained_in = ", ".join(f"{w / 2.54:.0f}" for w in fc.fabric_widths_cm[:-1])
    trained_in += f" and {fc.fabric_widths_cm[-1] / 2.54:.0f} in"
    left, right = st.columns([5, 7], gap="large")

    with left:
        show('<div class="ff-form"><h3>The order</h3></div>')
        c1, c2 = st.columns(2)
        garment = c1.selectbox("Garment type", cats["garment_type"], key="garment")
        qty = c2.number_input("Order quantity (pieces)", min_value=1, step=1, key="qty")
        complexity = st.radio("Pattern complexity", cats["pattern_complexity"],
                              horizontal=True, key="complexity")
        show('<div class="ff-form"><h3>The fabric</h3></div>')
        c1, c2, c3 = st.columns([3, 2, 1.3])
        fabric = c1.selectbox("Fabric type", cats["fabric_type"], key="fabric")
        width = c2.number_input("Fabric width", min_value=0.1, step=1.0, format="%.2f",
                                key="width")
        unit = c3.selectbox("Unit", ["in", "cm"], key="unit", on_change=switch_unit)
        show(f'<p class="ff-hint">Any width can be entered. The model was trained on '
             f'{trained_in}; width enters the forecast through the BOM formula.</p>')
        show('<div class="ff-form"><h3>The cutting room</h3></div>')
        c1, c2 = st.columns(2)
        efficiency = c1.slider("Marker efficiency (%)", float(rng["marker_efficiency"][0]),
                               float(rng["marker_efficiency"][1]), step=0.1, key="efficiency")
        defect = c2.slider("Defect rate (%)", float(rng["defect_rate"][0]),
                           float(rng["defect_rate"][1]), step=0.1, key="defect")
        c1, c2 = st.columns(2)
        experience = c1.slider("Operator experience (years)", int(rng["operator_experience"][0]),
                               int(rng["operator_experience"][1]), step=1, key="experience")
        season = c2.selectbox("Season", cats["season"], key="season")
        price = st.number_input("Fabric price per yard (US$), for the saving", min_value=0.0,
                                step=0.05, key="price")
        show('<div class="ff-form"><h3>Examples</h3></div>')
        cols = st.columns(2)
        for i, name in enumerate(EXAMPLES):
            cols[i % 2].button(name, on_click=use_example, args=(name,), width="stretch")

    with right:
        try:
            r = fc.forecast_order(order_quantity=qty, garment_type=garment,
                                  pattern_complexity=complexity, fabric_type=fabric,
                                  fabric_width_cm=v.width_to_cm(width, unit),
                                  marker_efficiency=efficiency, defect_rate=defect,
                                  operator_experience=experience, season=season)
        except OrderError as exc:
            message = str(exc).replace(" in row 1", "").replace("; check row 1", "")
            show(v._error_html(message))
            return
        except Exception:
            log.exception("forecast failed")
            show(v._error_html("Something went wrong while forecasting this order. The "
                                  "details are in the app's log window."))
            return
        log.info("order of %s pieces: %s, buy %.0f yd", f"{r.quantity:,}", r.method, r.buy_yd)
        show(v._order_answer(fc, r, price))
        with st.expander("Every method for this order", expanded=True):
            show(v._order_bars(fc, r))
        with st.expander("The same as a table"):
            st.dataframe(v._order_table(r), hide_index=True, width="stretch")


def file_tab(fc: Forecaster) -> None:
    left, right = st.columns([4, 8], gap="large")
    with left:
        st.markdown("Upload a CSV file with one order per row and the columns "
                    "`order_quantity`, `garment_type`, `fabric_type`, `fabric_width_cm`, "
                    "`pattern_complexity`, `marker_efficiency`, `defect_rate`, "
                    "`operator_experience` and `season`. Other columns, such as an "
                    "order number, are kept.")
        upload = st.file_uploader("Order file (CSV)", type=["csv"], key="upload",
                                  on_change=new_upload)
        st.button("Use the sample file", on_click=use_sample)
        st.download_button("Download the template", v.TEMPLATE_FILE.read_bytes(),
                           file_name=v.TEMPLATE_FILE.name, mime="text/csv")
        with st.expander("Fabric price"):
            price = st.number_input("Price per yard (US$), for the saving", min_value=0.0,
                                    value=v.DEFAULT_PRICE, step=0.05, key="file_price")

    with right:
        source = st.session_state.get("file_source")
        if source == "upload" and upload is not None:
            data, name = upload.getvalue(), upload.name
        elif source == "sample":
            data, name = v.SAMPLE_FILE.read_bytes(), v.SAMPLE_FILE.name
        else:
            show(EMPTY_FILE)
            return
        try:
            res, scores, notes = fc.forecast_table(read_upload(data))
        except OrderError as exc:
            show(v._error_html(str(exc)))
            return
        except Exception:
            log.exception("file forecast failed")
            show(v._error_html("This file could not be read. Save it as a CSV file with a "
                                  "header row and one order per row, like the template."))
            return
        log.info("file %s of %d orders forecast", name, len(res))
        show(v._file_summary(fc, res, scores, notes, price))
        st.caption("Answer for every order")
        st.dataframe(v._file_table(fc, res), hide_index=True, width="stretch",
                     height=320)
        chart_a, chart_b = v._file_charts(fc, res)
        c1, c2 = st.columns(2)
        show(chart_a, c1)
        show(chart_b, c2)
        if scores is not None:
            st.caption("How each method did on this file")
            st.dataframe(v._scores_table(scores), hide_index=True, width="stretch")
        st.download_button("Download the results (CSV)",
                           res.round(3).to_csv(index=False).encode("utf-8"),
                           file_name=f"fabric_forecast_{name}", mime="text/csv")


def main() -> None:
    st.set_page_config(page_title="Fabric Consumption Forecaster",
                       page_icon=str(v.ASSETS / "favicon.png"), layout="wide")
    st.html(page_css(EXTRA_CSS))
    for key, value in DEFAULTS.items():
        st.session_state.setdefault(key, value)

    fc = load_forecaster()
    status = (f'<div class="ff-status"><span class="ok"></span><b>Model ready</b><br>'
              f'saved {escape(fc.card["trained_on"])}'
              f'{", files verified" if fc.verified else ""}</div>')
    show(f'<header class="ff-header">{v.MARK}<div><h1>Fabric Consumption Forecaster</h1>'
            '<p>How much fabric to buy for a garment order, with a 90% range.</p></div>'
            f'{status}</header>')
    if fc.version_notes:
        st.warning(". ".join(fc.version_notes) + ". Forecasts may differ slightly from the thesis.")

    order, file, accuracy, help_ = st.tabs(["One order", "File of orders", "Accuracy",
                                            "How to use it"])
    with order:
        one_order_tab(fc)
    with file:
        file_tab(fc)
    with accuracy:
        # st.markdown drops colspan, so the one "not run" cell is written as two cells
        show(v._accuracy_html(fc).replace('<td class="n" colspan="2">not run</td>',
                                          '<td class="n">not run</td>' * 2))
    with help_:
        st.markdown(v.HELP.replace(
            "Fill in the order on the left and choose **Forecast this order**.",
            "Fill in the order on the left; the answer updates as soon as an input changes."))

    show(f'<footer class="ff-footer">Fabric Consumption Forecaster. Model '
            f'saved on {escape(fc.card["trained_on"])} for the PMIT thesis "Fabric '
            'Consumption Forecasting in Apparel Manufacturing Using Machine Learning", '
            'Institute of Information Technology, Jahangirnagar University. The answers '
            'support planning; check them before buying fabric.</footer>')


main()
