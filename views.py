"""Words, tables and charts for the Streamlit version of the Fabric Consumption Forecaster.

The functions below are copied unchanged from ../fabric-forecast-app/interface.py (the
Gradio app described in the thesis), without the Gradio parts, so both apps phrase every
answer the same way. All forecasting is done by forecaster.Forecaster.
"""
from __future__ import annotations

import base64
import os
import sys
from html import escape
from pathlib import Path

import numpy as np
import pandas as pd

# The forecasting engine (forecaster.py, charts.py), the models, the page styles and the
# sample files are copies of those in ../fabric-forecast-app, bundled here so this folder can
# be deployed on its own (tests/test_streamlit_app.py checks that the copies are identical).
# FF_APP_DIR points the app at another folder with the same layout.
HERE = Path(__file__).resolve().parent
APP_DIR = Path(os.environ.get("FF_APP_DIR", HERE)).resolve()
if not (APP_DIR / "forecaster.py").is_file():
    raise SystemExit(f"forecaster.py was not found in {APP_DIR}.")
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

import charts                                                          # noqa: E402
from forecaster import CONVENTIONAL, RECALIBRATED, Forecaster, OrderError  # noqa: E402

ASSETS = APP_DIR / "assets"
MODELS_DIR = Path(os.environ.get("FF_MODELS", APP_DIR / "models")).resolve()
SAMPLE_FILE = APP_DIR / "sample_data" / "sample_orders.csv"
TEMPLATE_FILE = APP_DIR / "sample_data" / "order_template.csv"
DEFAULT_PRICE = 2.10          # US$ per yard, the illustrative price of Chapter 5

PLURAL = {"T-Shirt": ("T-shirt", "T-shirts"), "Shirt": ("shirt", "shirts"),
          "Pants": ("pair of pants", "pairs of pants"), "Dress": ("dress", "dresses"),
          "Jacket": ("jacket", "jackets")}
MARK = """<svg class="ff-mark" viewBox="0 0 48 48" aria-hidden="true">
<rect x="1" y="1" width="46" height="46" rx="10" fill="var(--ff-denim)"/>
<circle cx="17" cy="19" r="9" fill="none" stroke="#fff" stroke-width="2.6"/>
<circle cx="17" cy="19" r="3.2" fill="#fff"/>
<rect x="17" y="30" width="24" height="9" rx="1.5" fill="var(--ff-tape)"/>
<path d="M17 28 V39 M22 30 V34 M27 30 V35.5 M32 30 V34 M37 30 V35.5" stroke="#2b2410" stroke-width="1.4"/>
</svg>"""


def _font_faces() -> str:
    """The bundled Fira Sans fonts, embedded so the page needs no internet connection."""
    faces = [("Fira Sans", 400, "FiraSans-Regular"), ("Fira Sans", 500, "FiraSans-Medium"),
             ("Fira Sans", 600, "FiraSans-SemiBold"),
             ("Fira Sans Condensed", 500, "FiraSansCondensed-Medium"),
             ("Fira Sans Condensed", 600, "FiraSansCondensed-SemiBold")]
    css = []
    for family, weight, name in faces:
        path = ASSETS / "fonts" / f"{name}.woff2"
        if path.is_file():
            data = base64.b64encode(path.read_bytes()).decode("ascii")
            css.append(f"@font-face{{font-family:'{family}';font-style:normal;font-weight:{weight};"
                       f"font-display:swap;src:url(data:font/woff2;base64,{data}) format('woff2');}}")
    return "\n".join(css)


# ---- small helpers ---------------------------------------------------------------------------
def _yd(v: float) -> str:
    return f"{v:,.0f}"


def _pieces(garment: str, n: int) -> str:
    one, many = PLURAL.get(garment, (garment.lower(), garment.lower()))
    return f"{n:,} {one if n == 1 else many}"


def _method_cls(fc: Forecaster, method: str) -> str:
    return {fc.deployed: "ff-c-model", RECALIBRATED: "ff-c-recal",
            CONVENTIONAL: "ff-c-conv"}.get(method, "ff-c-other")


def _error_html(message: str) -> str:
    return (f'<div class="ff-error"><b>This could not be forecast.</b>{escape(message)}</div>')


def _money(yd: float, price) -> str:
    if not price or price <= 0:
        return ""
    return f", about <b>US${yd * price:,.0f}</b> at US${price:,.2f} per yard"


def width_to_cm(value, unit: str) -> float:
    """The fabric width in centimeters, from a value in inches ("in") or centimeters ("cm").
    Any width can be used: width enters the forecast through the BOM formula (160/width)."""
    if value is None:
        raise OrderError("Enter the fabric width.")
    value = float(value)
    return round(value * 2.54, 4) if unit == "in" else value


def _scroll(svg: str, hint: bool = True) -> str:
    """A chart in a box that scrolls sideways on a narrow screen instead of shrinking.
    With hint, a small 'swipe' note shows under it on phones."""
    return f'<div class="ff-scroll{"" if hint else " ff-nohint"}">{svg}</div>'


# ---- one order -------------------------------------------------------------------------------
def _order_answer(fc: Forecaster, r, price) -> str:
    garment = r.order["garment_type"]
    new = fc.results["new"]["short_pct"]["all"]
    sub = (f"Expected use is <b>{_yd(r.forecast_yd)} yd</b> ({r.per_piece_yd:.3f} yd per "
           "piece). The amount to buy is the top of the 90% range. It aims for about 1 order "
           f"in 20 needing more; on {fc.card['data']['new_orders']:,} new synthetic orders "
           f"{new:.1f}% did.")
    saving = r.saving_yd
    if saving > 0:
        compare = (f"The conventional BOM (+5% buffer) would buy <b>{_yd(r.conventional_yd)} yd"
                   f"</b>. Buying {_yd(r.buy_yd)} yd instead saves <span class=\"gain\">"
                   f"{_yd(saving)} yd</span> ({saving / r.conventional_yd:.1%})"
                   f"{_money(saving, price)}.")
    else:
        compare = (f"The conventional BOM (+5% buffer) would buy <b>{_yd(r.conventional_yd)} yd"
                   f"</b>, {_yd(-saving)} yd less than this answer.")
    notes = "".join(f'<p class="ff-note">{escape(n)}</p>' for n in r.notes)
    return (f'<div class="ff-result">'
            f'<p class="ff-lead">Fabric to buy for {escape(_pieces(garment, r.quantity))}</p>'
            f'<div class="ff-buy"><span class="ff-buy-num">{_yd(r.buy_yd)}</span>'
            f'<span class="ff-buy-unit">yards</span></div>'
            f'<p class="ff-sub">{sub}</p>'
            + _scroll(charts.tape(r.forecast_yd, r.low_yd, r.buy_yd, r.conventional_yd,
                                  _method_cls(fc, r.method)))
            + f'<p class="ff-why"><b>Method: {escape(r.method)}.</b> {escape(r.reason)}</p>'
            f'<p class="ff-compare">{compare}</p>{notes}</div>')


def _order_bars(fc: Forecaster, r) -> str:
    m = r.methods
    rows = [{"method": row["Method"], "forecast": row["Forecast (yd)"],
             "low": None if np.isnan(row["Range low (yd)"]) else row["Range low (yd)"],
             "high": None if np.isnan(row["Range high (yd)"]) else row["Range high (yd)"],
             "error": (None if np.isnan(row["Average error at this size (%)"])
                       else row["Average error at this size (%)"]),
             "cls": _method_cls(fc, row["Method"]), "used": bool(row["Used"])}
            for _, row in m.iterrows()]
    return _scroll(charts.method_bars(rows))


def _order_table(r) -> pd.DataFrame:
    m = r.methods
    return pd.DataFrame({
        "Method": m["Method"],
        "Forecast (yd)": m["Forecast (yd)"].map(_yd),
        "90% range (yd)": [f"{_yd(a)} to {_yd(b)}" if not np.isnan(a) else "not available"
                           for a, b in zip(m["Range low (yd)"], m["Range high (yd)"])],
        "Average error at this size": [f"{e:.1f}%" if not np.isnan(e) else "-"
                                       for e in m["Average error at this size (%)"]],
        "Used": np.where(m["Used"], "Yes", ""),
    })


# ---- a file of orders ------------------------------------------------------------------------
def _read_orders(path: str) -> pd.DataFrame:
    for encoding in ("utf-8-sig", "latin-1"):
        try:
            return pd.read_csv(path, sep=None, engine="python", encoding=encoding)
        except UnicodeDecodeError:
            continue
    raise OrderError("The file could not be read as text. Save it as a CSV file.")


def _file_summary(fc: Forecaster, res: pd.DataFrame, scores, notes, price) -> str:
    n = len(res)
    buy, conv = res["buy_yd"].sum(), res["conventional_bom_yd"].sum()
    expected = res["forecast_yd"].sum()
    figures = [(f"{n:,}", "orders forecast"),
               (f"{_yd(expected)} yd", "expected use"),
               (f"{_yd(buy - expected)} yd", "safety margin on top of expected use")]
    fallback = int((res["method_used"] == RECALIBRATED).sum())
    if fallback:
        figures.append((f"{fallback:,}", "orders that fell back to the recalibrated BOM"))
    lines = []
    if conv > buy:
        lines.append(f"The conventional BOM would buy <b>{_yd(conv)} yd</b> for these orders. "
                     f"Buying the amounts below saves <span class=\"gain\">{_yd(conv - buy)} yd"
                     f"</span> ({(conv - buy) / conv:.1%}){_money(conv - buy, price)}.")
    if scores is not None:
        truth = res[fc.target].to_numpy()
        err = np.abs(res["forecast_yd"].to_numpy() - truth)
        known = res["inside_range"].notna()
        inside = int(res.loc[known, "inside_range"].astype(bool).sum())
        lines.append(f"The file includes the actual consumption, so the answers can be checked: "
                     f"the expected use was off by <b>{err.mean():,.0f} yd</b> per order on "
                     f"average ({np.mean(err / truth):.1%}), and the actual use fell inside the "
                     f"90% range for <b>{inside} of {int(known.sum())}</b> orders.")
    figs = "".join(f'<div><div class="v">{v}</div><div class="l">{escape(l)}</div></div>'
                   for v, l in figures)
    note_html = "".join(f'<p class="ff-note">{escape(t)}</p>' for t in notes)
    return (f'<div class="ff-result"><p class="ff-lead">Fabric to buy for the whole file</p>'
            f'<div class="ff-buy"><span class="ff-buy-num">{_yd(buy)}</span>'
            f'<span class="ff-buy-unit">yards</span></div>'
            f'<div class="ff-figures">{figs}</div>'
            + "".join(f'<p class="ff-compare">{t}</p>' for t in lines) + note_html + "</div>")


def _file_table(fc: Forecaster, res: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame({"#": np.arange(1, len(res) + 1)})
    for col in res.columns:                       # keep an order number if the file has one
        if col.lower() in ("order_id", "order", "order_no", "po", "style"):
            out[col] = res[col].astype(str)
    out["Pieces"] = res["order_quantity"].map("{:,}".format)
    out["Garment"] = res["garment_type"]
    out["Method"] = res["method_used"]
    out["Expected use (yd)"] = res["forecast_yd"].map(_yd)
    out["90% range (yd)"] = [f"{_yd(a)} to {_yd(b)}" if not np.isnan(a) else "-"
                             for a, b in zip(res["range_low_yd"], res["buy_yd"])]
    out["Buy (yd)"] = res["buy_yd"].map(_yd)
    out["BOM +5% (yd)"] = res["conventional_bom_yd"].map(_yd)
    out["Saving (yd)"] = res["saving_vs_conventional_yd"].map(_yd)
    if fc.target in res.columns:
        out["Actual (yd)"] = res[fc.target].map(_yd)
        out["Error"] = ((res["forecast_yd"] - res[fc.target]) / res[fc.target]).map("{:+.1%}".format)
        out["In range"] = res["inside_range"].map({True: "yes", False: "no"}).fillna("-")
    return out


def _file_charts(fc: Forecaster, res: pd.DataFrame) -> tuple[str, str]:
    groups = {fc.deployed: "ff-c-model", RECALIBRATED: "ff-c-recal"}
    if fc.target in res.columns:
        pts1, pts2 = [], []
        for i, r in res.iterrows():
            tip = (f"Order {i + 1}: {r['order_quantity']:,} {r['garment_type']}, expected "
                   f"{_yd(r['forecast_yd'])} yd, actual {_yd(r[fc.target])} yd ({r['method_used']})")
            pts1.append({"x": r[fc.target], "y": r["forecast_yd"], "group": r["method_used"], "tip": tip})
            pts2.append({"x": r["order_quantity"], "y": r["forecast_yd"] - r[fc.target],
                         "group": r["method_used"], "tip": tip})
        return (_scroll(charts.scatter(pts1, groups, "Actual use (yd)", "Expected use (yd)",
                                       diagonal=True, title="Forecast against actual"), hint=False),
                _scroll(charts.scatter(pts2, groups, "Order quantity (pieces)",
                                       "Expected minus actual (yd)", zero_line=True,
                                       title="Error by order size"), hint=False))
    pts1, pts2 = [], []
    for i, r in res.iterrows():
        tip = (f"Order {i + 1}: {r['order_quantity']:,} {r['garment_type']}, buy "
               f"{_yd(r['buy_yd'])} yd ({r['method_used']})")
        pts1.append({"x": r["order_quantity"], "y": r["buy_yd"], "group": r["method_used"], "tip": tip})
        pts2.append({"x": r["order_quantity"], "y": r["yd_per_piece"], "group": r["method_used"],
                     "tip": tip})
    return (_scroll(charts.scatter(pts1, groups, "Order quantity (pieces)", "Fabric to buy (yd)",
                                   title="Fabric to buy by order size"), hint=False),
            _scroll(charts.scatter(pts2, groups, "Order quantity (pieces)",
                                   "Expected yards per piece", title="Yards per piece"), hint=False))


def _scores_table(scores: pd.DataFrame) -> pd.DataFrame:
    t = scores.reset_index()
    return pd.DataFrame({"Method": t["Method"],
                         "Average error": t["MAPE (%)"].map("{:.1f}%".format),
                         "Typical miss (MAE, yd)": t["MAE (yd)"].map(_yd),
                         "RMSE (yd)": t["RMSE (yd)"].map(_yd)})



# ---- the accuracy page -----------------------------------------------------------------------
def _accuracy_html(fc: Forecaster) -> str:
    card = fc.card
    d, res = card["data"], fc.results
    names = [fc.deployed, RECALIBRATED, CONVENTIONAL, *fc.comparison_names]
    rows = []
    for name in names:
        t = res["test"]["metrics"].get(name) or fc.comparison_metrics[name]
        f = res["new"]["metrics"].get(name)
        highlight = ' class="hl"' if name == fc.deployed else ""
        new_cells = (f'<td class="n">{f["MAPE (%)"]:.2f}%</td><td class="n">{f["RMSE (yd)"]:,.2f}</td>'
                     if f else '<td class="n" colspan="2">not run</td>')
        rows.append(f'<tr{highlight}><td>{escape(name)}</td>'
                    f'<td class="n">{t["MAPE (%)"]:.2f}%</td><td class="n">{t["MAE (yd)"]:,.2f}</td>'
                    f'<td class="n">{t["RMSE (yd)"]:,.2f}</td>' + new_cells + '</tr>')
    overall = ('<div class="ff-scroll"><table class="ff-table"><thead><tr><th>Method</th>'
               '<th class="n">Test: average error</th><th class="n">Test: typical miss (yd)</th>'
               '<th class="n">Test: RMSE (yd)</th><th class="n">New orders: average error</th>'
               '<th class="n">New orders: RMSE (yd)</th></tr></thead><tbody>'
               + "".join(rows) + "</tbody></table></div>")

    bands = [f"{lo:,}-{hi:,}" for lo, hi in fc.bands]          # keys of the model card
    head = ("<thead><tr><th>{}</th>"
            + "".join(f'<th class="n">{b.replace("-", "–")} pieces</th>' for b in bands)
            + "</tr></thead>")
    brow = []
    for name in names:
        cells = "".join(f'<td class="n{" pick" if name == fc.deployed else ""}">'
                        f'{fc.band_mape[name][b]:.2f}%</td>' for b in bands)
        brow.append(f"<tr><td>{escape(name)}</td>{cells}</tr>")
    by_size = ('<div class="ff-scroll"><table class="ff-table">'
               + head.format("Average error, test orders")
               + "<tbody>" + "".join(brow) + "</tbody></table></div>")
    rrow = []
    for label, key in [("Actual use inside the 90% range", "coverage_pct"),
                       ("Needed more than the amount to buy", "short_pct")]:
        cells = "".join(f'<td class="n">{res["new"][key][b]:.1f}%</td>' for b in bands)
        rrow.append(f"<tr><td>{label}</td>{cells}</tr>")
    ranges = ('<div class="ff-scroll"><table class="ff-table">' + head.format("New orders")
              + "<tbody>" + "".join(rrow) + "</tbody></table></div>")

    versions = ", ".join(f"{k} {v}" for k, v in card["software"].items())
    checks = ("all model files match their recorded SHA-256 checksums" if fc.verified
              else "model files were not checked")
    warn = "".join(f'<p class="ff-note">{escape(n)}. Forecasts may differ slightly from the '
                   "thesis.</p>" for n in fc.version_notes)
    return f"""<div class="ff-section">
<h2>How accurate is it?</h2>
<p>These figures come from {d['test']:,} test orders and {d['new_orders']:,} newly generated
orders. The model was not fitted to either. All orders are <b>synthetic</b>, made by a formula
that starts from the BOM, which favors this model. On real factory orders the errors are
likely to be larger.</p>
{overall}
<p class="ff-small">The rows marked (yards) are comparison models that predict yards directly; they do not set the forecast. Average error is the mean absolute percentage error (MAPE); the typical miss
is the mean absolute error (MAE) in yards; RMSE weighs large misses more heavily.</p>
<h2>By order size</h2>
{by_size}
<p>How the 90% range and the amount to buy held up on the new orders:</p>
{ranges}
<h2>About the model</h2>
<dl class="ff-kv">
<dt>Method</dt><dd>linear regression predicting the ratio of actual use to the BOM estimate,
the model selected in the thesis</dd>
<dt>Saved</dt><dd>{escape(card['trained_on'])}</dd>
<dt>Data</dt><dd>{d['train']:,} training, {d['validation']:,} validation and {d['test']:,} test
orders (seed {d['seed']}); {d['new_orders']:,} new orders (seed {d['new_seed']})</dd>
<dt>Recalibrated multiplier</dt><dd>{card['bom']['beta_recalibrated']:.4f} instead of
{card['bom']['beta_conventional']:.2f}</dd>
<dt>Software</dt><dd>{escape(versions)}</dd>
<dt>Integrity</dt><dd>{escape(checks)}</dd>
</dl>{warn}
</div>"""


HELP = """
## Forecast one order
Fill in the order on the left and choose **Forecast this order**. The large number is the
fabric to buy, in yards, for the whole order. The tape underneath shows the expected use,
the 90% range and what the conventional BOM would buy.

## Forecast a file of orders
On **File of orders**, upload a CSV file with one order per row, or choose **Use the sample
file** to see how it works. **Download the template** shows the columns the file needs. You
get the same answer for every order, a summary, two charts and a CSV file to download. If the
file also has a `fabric_consumption_yards` column with the actual use, every method is
checked against it.

## What the inputs mean
| Input | Meaning | Values the model was trained on |
|---|---|---|
| Order quantity | Number of pieces in the order | 100 to 5,000 |
| Garment type | T-Shirt, Shirt, Pants, Dress or Jacket | |
| Pattern complexity | Simple, Medium or Complex | |
| Fabric type | Cotton, Polyester, Cotton-Blend, Silk or Denim | |
| Fabric width | Usable width of the fabric roll, in inches or centimeters | 55, 59, 63 and 71 in (139.70 to 180.34 cm). Other widths work as well, because width enters through the BOM formula |
| Marker efficiency | Share of the marker covered by pattern pieces | 70% to 95% |
| Defect rate | Expected share of fabric lost to defects | 0% to 10% |
| Operator experience | Years of experience of the cutting operator | 1 to 20 years |
| Season | Spring, Summer, Fall or Winter | |

## How to read the answer
- **Fabric to buy** is the top of the 90% range. It aims for about 1 order in 20 needing
  more fabric; the **Accuracy** page shows how often that happened on new synthetic orders.
- **Expected use** is the best estimate of the fabric the order will consume.
- **90% range**: built so that the actual use falls inside it for about 9 orders in 10.
- **Method**: the model starts from the BOM estimate and corrects it for the order. It is used
  for every order size. In the rare case that it gives zero or less, for inputs far from
  anything it has seen, the recalibrated BOM is used instead.
- **Other rows** (marked yards) are comparison models (LSTM, XGBoost and others) that predict
  yards directly. They are shown for comparison only and never set the fabric to buy.

## Limits
- The model was trained on synthetic orders made for the thesis, not on a factory's own
  records. The synthetic formula starts from the BOM, which favors this model. Refit and
  check it on real orders before using the answers to buy fabric.
- It relies on the BOM base values for each garment being right.
- Fabric type and season have no effect in the synthetic data, so they barely change the answer.
- Values outside the trained ranges are accepted but flagged, because the model is guessing
  beyond what it has seen.
"""

