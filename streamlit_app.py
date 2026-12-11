"""Fabric Consumption Forecaster, Streamlit version.

    ./run_streamlit.sh                    # Linux or macOS, with uv
    uv run --with-requirements requirements.txt streamlit run streamlit_app.py

This is the prediction application described in the thesis. It began as a port of an
earlier Gradio version and keeps that version's engine, model files and wording (views.py).
As in that version, an order is forecast when the user chooses "Forecast this order" or one
of the examples, not whenever an input changes. Orders can also be saved with their
forecast, so that the fabric they actually used can be added later, to check and refit the
model on real orders (saved_orders.py).
"""
from __future__ import annotations

import hashlib
import io
import logging
from html import escape

import pandas as pd
import streamlit as st

import saved_orders as saved
import views as v
from views import Forecaster, OrderError

log = logging.getLogger("fabric_forecaster.streamlit")

DEFAULTS = {"garment": "Shirt", "qty": 5000, "complexity": "Medium", "fabric": "Cotton",
            "width": 63.0, "unit": "in", "efficiency": 82.0, "defect": 3.0, "experience": 8,
            "season": "Summer", "price": v.DEFAULT_PRICE, "order_id": ""}
EXAMPLES = {  # the examples of the Gradio app and of Section 4.13.3 of the thesis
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
EMPTY_SAVED = ('<div class="ff-empty"><b>No saved orders yet.</b> Forecast an order on '
               '<b>One order</b> and choose <b>Save this order</b>, or upload a file on '
               '<b>File of orders</b> and choose <b>Save these orders</b>.</div>')
STALE = ('<p class="ff-note ff-stale">The inputs have changed since this answer was worked out. '
         'Choose <b>Forecast this order</b> to update it.</p>')
DIM_ANSWER = "<style>.st-key-answer { opacity: 0.45; }</style>"
SAVE_HELP = """
## Save orders to check and refit the model
After a forecast, choose **Save this order** to keep the order and its forecast, with an order
number if you enter one. On **File of orders**, **Save these orders** keeps every order of an
uploaded file. **Saved orders** lists them all. Once an order has been cut, enter the fabric it
actually used under **Actual use (yd)** and choose **Save changes**. The orders whose actual use
is known can be downloaded as a CSV file with the columns of the model's training data: upload
it on **File of orders** to check the model on real orders, and keep it to refit the model
later. The app itself never refits the model.
"""
SAVED_COLUMNS = {
    "saved_at": st.column_config.TextColumn("Saved"),
    "order_id": st.column_config.TextColumn("Order number", max_chars=60),
    saved.ACTUAL: st.column_config.NumberColumn(
        "Actual use (yd)", min_value=0.01, format="%.2f",
        help="The fabric the order actually used, in yards, once it has been cut."),
    "order_quantity": st.column_config.NumberColumn("Pieces", format="%d"),
    "garment_type": st.column_config.TextColumn("Garment"),
    "pattern_complexity": st.column_config.TextColumn("Complexity"),
    "fabric_type": st.column_config.TextColumn("Fabric"),
    "fabric_width_cm": st.column_config.NumberColumn("Width (cm)", format="%.2f"),
    "marker_efficiency": st.column_config.NumberColumn("Marker efficiency (%)", format="%.1f"),
    "defect_rate": st.column_config.NumberColumn("Defect rate (%)", format="%.1f"),
    "operator_experience": st.column_config.NumberColumn("Experience (years)", format="%d"),
    "season": st.column_config.TextColumn("Season"),
    "forecast_yd": st.column_config.NumberColumn("Expected use (yd)", format="%.0f"),
    "buy_yd": st.column_config.NumberColumn("To buy (yd)", format="%.0f"),
    "source": st.column_config.TextColumn("Saved from"),
}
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
/* one height for every button and input box, so that controls side by side line up */
:root { --ff-control-h: 40px; }
.stButton button, .stDownloadButton button, [data-testid="stFileUploaderDropzone"] button {
  min-height: var(--ff-control-h); padding: 0.2rem 0.9rem; }
[data-testid="stNumberInputContainer"], [data-testid="stTextInputRootElement"],
[data-baseweb="select"] > div, .stSelectbox div:has(> input), .stSelectbox div:has(> div > input) {
  min-height: var(--ff-control-h); height: var(--ff-control-h); }
.stSelectbox input { height: 100%; }
[data-testid="stNumberInputContainer"] input, [data-testid="stTextInputRootElement"] input {
  height: 100%; }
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
.ff-note.ff-stale { margin: 0 0 6px !important; }
.ff-saved { margin: 2px 0 0; font-size: 0.82rem; line-height: 1.4; color: var(--ff-ink-2); }
.ff-saved b { color: var(--ff-ink); font-weight: 600; }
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


@st.cache_data(max_entries=16, show_spinner="Forecasting the orders...")
def forecast_file(_fc: Forecaster, data: bytes):
    """The forecast for a file of orders, worked out once for each file content, so that
    nothing is forecast again when another input on the page changes."""
    result = _fc.forecast_table(read_upload(data))
    log.info("file of %d orders forecast", len(result[0]))
    return result


# ---- one order: the answer is worked out only on request -------------------------------------
def order_on_form() -> tuple[dict, float]:
    """The order on the form as the forecaster takes it (width in cm), and the price."""
    s = st.session_state
    try:
        width_cm = v.width_to_cm(s.width, s.unit)
    except (OrderError, TypeError, ValueError):
        width_cm = None
    order = dict(order_quantity=s.qty, garment_type=s.garment, pattern_complexity=s.complexity,
                 fabric_type=s.fabric, fabric_width_cm=width_cm, marker_efficiency=s.efficiency,
                 defect_rate=s.defect, operator_experience=s.experience, season=s.season)
    return order, s.price


def same_order(a: dict, b: dict) -> bool:
    """True if two orders are the same, allowing for the rounding of a unit switch."""
    for key, value in a.items():
        other = b.get(key)
        if key == "fabric_width_cm" and value is not None and other is not None:
            if abs(value - other) > 0.01:
                return False
        elif value != other:
            return False
    return True


def forecast_form(fc: Forecaster) -> None:
    """Forecast the order on the form. The answer stays until the next forecast."""
    order, price = order_on_form()
    answer = {"order": order, "price": price, "saved": None}
    try:
        if order["fabric_width_cm"] is None:
            raise OrderError("Enter the fabric width.")
        r = fc.forecast_order(**order)
        answer["forecast"] = r
        log.info("order of %s pieces: %s, buy %.0f yd", f"{r.quantity:,}", r.method, r.buy_yd)
    except OrderError as exc:
        answer["error"] = str(exc).replace(" in row 1", "").replace("; check row 1", "")
    except Exception:
        log.exception("forecast failed")
        answer["error"] = ("Something went wrong while forecasting this order. The details "
                           "are in the app's log window.")
    st.session_state.answer = answer


def save_order(fc: Forecaster) -> None:
    """Save the order that was forecast, with its order number, for checking later."""
    answer = st.session_state.get("answer") or {}
    order, _ = order_on_form()
    if "forecast" not in answer or answer["saved"] is not None or not same_order(order, answer["order"]):
        return                                     # the button is disabled in these cases
    order_id = st.session_state.get("order_id", "").strip()
    try:
        saved.append(saved.from_order(answer["forecast"], fc, order_id))
    except OSError as exc:
        log.exception("saving the order failed")
        answer["save_error"] = f"The order could not be saved: {exc.strerror or exc}."
        return
    log.info("order %s saved to %s", order_id or "(no number)", saved.path())
    answer["saved"] = order_id
    answer.pop("save_error", None)
    st.session_state.order_id = ""                 # ready for the next order


# ---- callbacks (they run before the page is drawn again) --------------------------------------
def use_example(name: str, fc: Forecaster) -> None:
    st.session_state.update(EXAMPLES[name])
    forecast_form(fc)                              # an example is forecast at once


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


def save_file(fc: Forecaster, res: pd.DataFrame, name: str, file_key: str) -> None:
    """Save every order of an uploaded file, with its forecast."""
    try:
        n = saved.append(saved.from_file(res, fc, name))
    except OSError as exc:
        log.exception("saving the file's orders failed")
        st.session_state.file_save_error = (file_key, "The orders could not be saved: "
                                            f"{exc.strerror or exc}.")
        return
    log.info("%d orders of %s saved to %s", n, name, saved.path())
    st.session_state.saved_files[file_key] = n
    st.session_state.pop("file_save_error", None)


# ---- the tabs -----------------------------------------------------------------------------------
def one_order_tab(fc: Forecaster) -> None:
    cats, rng = fc.categories, fc.trained_range
    trained_in = ", ".join(f"{w / 2.54:.0f}" for w in fc.fabric_widths_cm[:-1])
    trained_in += f" and {fc.fabric_widths_cm[-1] / 2.54:.0f} in"
    if "answer" not in st.session_state:           # first visit: forecast the default order
        forecast_form(fc)
    answer = st.session_state.answer
    order, price = order_on_form()
    order_changed = not same_order(order, answer["order"])
    stale = order_changed or price != answer["price"]
    left, right = st.columns([5, 7], gap="large")

    with left:
        show('<div class="ff-form"><h3>The order</h3></div>')
        c1, c2 = st.columns(2)
        c1.selectbox("Garment type", cats["garment_type"], key="garment")
        c2.number_input("Order quantity (pieces)", min_value=1, step=1, key="qty")
        st.radio("Pattern complexity", cats["pattern_complexity"], horizontal=True,
                 key="complexity")
        show('<div class="ff-form"><h3>The fabric</h3></div>')
        c1, c2, c3 = st.columns([3, 2, 1.3])
        c1.selectbox("Fabric type", cats["fabric_type"], key="fabric")
        c2.number_input("Fabric width", min_value=0.1, step=1.0, format="%.2f", key="width")
        c3.selectbox("Unit", ["in", "cm"], key="unit", on_change=switch_unit)
        show(f'<p class="ff-hint">Any width can be entered. The model was trained on '
             f'{trained_in}; width enters the forecast through the BOM formula.</p>')
        show('<div class="ff-form"><h3>The cutting room</h3></div>')
        c1, c2 = st.columns(2)
        c1.slider("Marker efficiency (%)", float(rng["marker_efficiency"][0]),
                  float(rng["marker_efficiency"][1]), step=0.1, key="efficiency")
        c2.slider("Defect rate (%)", float(rng["defect_rate"][0]),
                  float(rng["defect_rate"][1]), step=0.1, key="defect")
        c1, c2 = st.columns(2)
        c1.slider("Operator experience (years)", int(rng["operator_experience"][0]),
                  int(rng["operator_experience"][1]), step=1, key="experience")
        c2.selectbox("Season", cats["season"], key="season")
        st.number_input("Fabric price per yard (US$), for the saving", min_value=0.0,
                        step=0.05, key="price")
        st.button("Forecast this order", type="primary", width="stretch",
                  on_click=forecast_form, args=(fc,))
        c1, c2 = st.columns([3, 2])
        c1.text_input("Order number", key="order_id", max_chars=60,
                      placeholder="Order number (optional)", label_visibility="collapsed",
                      help="Kept with the order when you save it, to find it again later.")
        can_save = "forecast" in answer and answer["saved"] is None and not order_changed
        c2.button("Save this order", width="stretch", disabled=not can_save,
                  on_click=save_order, args=(fc,),
                  help="Keeps this order and its forecast on Saved orders, where the fabric "
                       "it actually used can be added once it has been cut.")
        if "save_error" in answer:
            show(v._error_html(answer["save_error"]))
        elif answer["saved"] is not None:
            number = f' as <b>{escape(answer["saved"])}</b>' if answer["saved"] else ""
            show(f'<p class="ff-saved">Saved{number} on <b>Saved orders</b>. Add the fabric '
                 'it actually used there once the order has been cut.</p>')
        show('<div class="ff-form"><h3>Examples</h3></div>')
        cols = st.columns(2)
        for i, name in enumerate(EXAMPLES):
            cols[i % 2].button(name, on_click=use_example, args=(name, fc), width="stretch")

    with right:
        if stale:
            show(STALE)
            st.html(DIM_ANSWER)
        with st.container(key="answer"):
            if "error" in answer:
                show(v._error_html(answer["error"]))
                return
            r = answer["forecast"]
            show(v._order_answer(fc, r, answer["price"]))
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
            res, scores, notes = forecast_file(fc, data)
        except OrderError as exc:
            show(v._error_html(str(exc)))
            return
        except Exception:
            log.exception("file forecast failed")
            show(v._error_html("This file could not be read. Save it as a CSV file with a "
                                  "header row and one order per row, like the template."))
            return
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
        c1, c2, _ = st.columns([1, 1, 1])
        c1.download_button("Download the results (CSV)",
                           res.round(3).to_csv(index=False).encode("utf-8"),
                           file_name=f"fabric_forecast_{name}", mime="text/csv",
                           width="stretch")
        file_key = hashlib.sha256(data).hexdigest()
        done = st.session_state.setdefault("saved_files", {}).get(file_key)
        is_sample = source == "sample"
        c2.button("Save these orders", width="stretch", disabled=is_sample or bool(done),
                  on_click=save_file, args=(fc, res, name, file_key),
                  help="Keeps every order of this file and its forecast on Saved orders.")
        failed = st.session_state.get("file_save_error")
        if failed and failed[0] == file_key:
            show(v._error_html(failed[1]))
        elif done:
            show(f'<p class="ff-saved">The {done:,} orders of this file are saved on '
                 '<b>Saved orders</b>.</p>')
        elif is_sample:
            show('<p class="ff-saved">The sample file holds synthetic test orders, so it '
                 'cannot be saved.</p>')


def saved_orders_tab() -> None:
    message = st.session_state.pop("saved_message", None)
    if message:
        show(f'<p class="ff-saved">{message}</p>')
    where = (f'<p class="ff-small">The saved orders are kept in '
             f'<code>{escape(str(saved.path()))}</code> on the computer that runs this app. '
             'Everyone who uses this copy of the app sees the same list. On a hosted service '
             'such as Streamlit Community Cloud the file is deleted whenever the app restarts, '
             'so download it to keep it.</p>')
    try:
        frame = saved.load()
    except Exception as exc:                       # e.g. a file broken by hand
        log.exception("reading the saved orders failed")
        show(v._error_html(f"The saved orders could not be read ({exc}). Repair or move "
                           f"the file {saved.path()}."))
        return
    if frame.empty:
        show(EMPTY_SAVED)
        show(where)
        return
    known = int(pd.to_numeric(frame[saved.ACTUAL], errors="coerce").notna().sum())
    show(f'<div class="ff-section"><p><b>{len(frame):,}</b> saved order'
         f'{"s" if len(frame) != 1 else ""}; the fabric actually used is known for '
         f'<b>{known:,}</b>. Once an order has been cut, enter the fabric it used, in yards, '
         'under <b>Actual use (yd)</b>, then choose <b>Save changes</b>. An order saved by '
         'mistake can be deleted: select its row and press Delete. The orders whose actual '
         'use is known can be downloaded with the columns of the training data, to check '
         'the model on <b>File of orders</b> and to refit it later.</p></div>')
    shown = frame.set_index("record_id")
    key = f"saved_editor_{saved.version()}"        # a new table whenever the file changes
    edited = st.data_editor(
        shown, key=key, hide_index=True, num_rows="delete", width="stretch",
        height=min(440, 40 + 35 * len(shown)), column_order=list(SAVED_COLUMNS),
        column_config=SAVED_COLUMNS, placeholder="",   # an empty cell, not "None"
        disabled=[c for c in shown.columns if c not in saved.EDITABLE])
    edits = st.session_state.get(key) or {}
    pending = bool(edits.get("edited_rows") or edits.get("deleted_rows"))
    c1, c2, c3 = st.columns(3)
    if c1.button("Save changes", type="primary", width="stretch", disabled=not pending):
        try:
            changed, deleted = saved.apply_edits(shown.index, edited)
        except (ValueError, OSError) as exc:
            show(v._error_html(str(exc)))
        else:
            log.info("saved orders: %d changed, %d deleted", changed, deleted)
            parts = [f"{n:,} order{'s' if n != 1 else ''} {what}"
                     for n, what in ((changed, "changed"), (deleted, "deleted")) if n]
            st.session_state.saved_message = ("Saved: " + " and ".join(parts) + "."
                                              if parts else "Nothing was changed.")
            st.rerun()
    c2.download_button("Download all saved orders (CSV)",
                       frame.to_csv(index=False).encode("utf-8"),
                       file_name="saved_orders.csv", mime="text/csv", width="stretch")
    c3.download_button("Download orders with actual use (CSV)",
                       saved.with_actual_use(frame).to_csv(index=False).encode("utf-8"),
                       file_name="orders_with_actual_use.csv", mime="text/csv",
                       width="stretch", disabled=known == 0)
    show(where)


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

    order, file, kept, accuracy, help_ = st.tabs(["One order", "File of orders",
                                                  "Saved orders", "Accuracy", "How to use it"])
    with order:
        one_order_tab(fc)
    with file:
        file_tab(fc)
    with kept:
        saved_orders_tab()
    with accuracy:
        # st.markdown drops colspan, so the one "not run" cell is written as two cells
        show(v._accuracy_html(fc).replace('<td class="n" colspan="2">not run</td>',
                                          '<td class="n">not run</td>' * 2))
    with help_:
        st.markdown(v.HELP.replace("## What the inputs mean",
                                   SAVE_HELP.strip() + "\n\n## What the inputs mean"))

    show(f'<footer class="ff-footer">Fabric Consumption Forecaster. Model '
            f'saved on {escape(fc.card["trained_on"])} for the PMIT thesis "Fabric '
            'Consumption Forecasting in Apparel Manufacturing Using Machine Learning", '
            'Institute of Information Technology, Jahangirnagar University. The answers '
            'support planning; check them before buying fabric.</footer>')


main()
