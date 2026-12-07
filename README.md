# Fabric Consumption Forecaster

A web app that tells a garment factory how much fabric to buy for an order. It serves the
model selected in the MSc (PMIT) thesis *Fabric Consumption Forecasting in Apparel
Manufacturing Using Machine Learning* (Institute of Information Technology, Jahangirnagar
University): a **linear regression that predicts the ratio of actual fabric consumption to
the bill-of-materials (BOM) estimate**.

**Live app:** *add the Streamlit Community Cloud address here after deploying.*

![One order](docs/one_order.png)

## What it does

For one order it gives:

- **Fabric to buy**: the top of a 90% range for the fabric the order will use. It aims for
  about 1 order in 20 needing more fabric; on 5,000 new synthetic orders, 4.8% did.
- **Expected use** and the **90% range**, drawn on a tape measure.
- **How the forecast was made**: the BOM estimate, corrected for marker efficiency, defect
  rate and operator experience.
- What the **conventional BOM (+5% buffer)** would buy, and the yards and money saved
  against it.
- The forecasts of the comparison models of the thesis (LSTM, XGBoost, random forest, linear
  regression on yards, and their ensemble), for comparison only.

It also forecasts a whole CSV file of orders, and shows how accurate each method was.

![File of orders](docs/file_of_orders.png)

## How accurate it is

Average error (mean absolute percentage error) on synthetic orders the model was not fitted
to, from `models/model_card.json`:

| Method | 1,000 test orders | 5,000 new orders |
|---|---:|---:|
| **Linear regression (ratio)**, used by the app | **1.24%** | **1.23%** |
| Recalibrated BOM (multiplier 0.7479) | 11.70% | 11.00% |
| Conventional BOM (+5%) | 43.42% | 42.34% |

On the new orders, the actual use fell inside the 90% range for 90.9% of the orders. The
*Accuracy* tab of the app gives these figures by order size and for every comparison model.

## Use it

- **One order:** fill in the order; the answer updates as soon as an input changes. Four
  examples from the thesis are buttons under the form.
- **File of orders:** upload a CSV file with one order per row, or choose *Use the sample
  file* (25 test orders whose actual consumption is known). *Download the template* gives
  the columns: `order_quantity`, `garment_type`, `fabric_type`, `fabric_width_cm`,
  `pattern_complexity`, `marker_efficiency`, `defect_rate`, `operator_experience`, `season`.
- **Accuracy** and **How to use it** explain the figures and every input.

## Run it on your computer

Install [uv](https://docs.astral.sh/uv/getting-started/installation/), then:

- **Linux or macOS:** `./run_streamlit.sh`
- **Windows:** double-click `run_streamlit.bat`

The first start creates a Python 3.12 environment in `.venv` and installs the packages in
`requirements.txt`, which takes a few minutes. Then open <http://127.0.0.1:8501>. Started
this way, the app listens only on your computer and sends no usage statistics.

Or, in any Python 3.12 environment: `pip install -r requirements.txt`, then
`streamlit run streamlit_app.py`.

## Deploy it on Streamlit Community Cloud

1. Push this repository to GitHub.
2. At <https://share.streamlit.io>, choose **Create app**, then **Deploy a public app from
   GitHub**. Select this repository, branch `main`, main file `streamlit_app.py`.
3. Under **Advanced settings**, choose **Python 3.12**.
4. Choose **Deploy**. The first build installs TensorFlow and takes several minutes.

## Check it

```
.venv/bin/python tests/test_streamlit_app.py
```

The checks run the app in Streamlit's test harness and confirm the numbers of the thesis:
8,600 yd to buy for the 5,000-shirt example (expected use 8,384 yd, conventional BOM
11,883 yd), 278 yd for 300 T-shirts, 46,747 yd for 50,000 T-shirts, and Table 4.14 on the
sample file.

## How it stays correct

- At start-up, every model file is compared with the SHA-256 checksum recorded when it was
  saved (`models/SHA256SUMS`). If any file is missing or different, the app refuses to
  start. Model files are Python pickles, which can run code, so load only files you trust.
- The package versions in `requirements.txt` are the ones the models were saved with.
- Inputs are checked: unknown garment types, impossible values and missing columns are
  refused with a message saying what to fix. Unusual but possible values, outside the
  ranges the model was trained on, are accepted and flagged.

## Files

| Path | What it is |
|---|---|
| `streamlit_app.py` | The pages |
| `views.py` | Words, tables and charts |
| `forecaster.py` | The forecasting engine: loads and checks the model, validates orders, makes the forecast and its range |
| `charts.py` | The tape measure and the charts, drawn as SVG |
| `models/` | The selected model, its input encoder, `model_card.json` (BOM constants, 90% ranges, accuracy figures) and checksums; `models/comparison/` holds the comparison models |
| `assets/` | Page styles, icon, and the Fira Sans fonts (SIL Open Font License, `assets/fonts/OFL.txt`) |
| `sample_data/` | `sample_orders.csv` (Table 4.14 of the thesis) and `order_template.csv` |
| `.streamlit/config.toml` | Theme, upload limit, no usage statistics |
| `run_streamlit.sh`, `run_streamlit.bat` | Start the app with uv |
| `tests/test_streamlit_app.py` | The checks |

The thesis also has a Gradio version of this app. The model files, `forecaster.py`,
`charts.py`, `assets/` and `sample_data/` here are copies of that version's files. When the
Gradio app's folder sits next to this one, the tests check that the copies are still
identical.

## Limits

The model was trained on 3,200 synthetic orders generated for the thesis, not on a
factory's records. The formula that generated them starts from the BOM, which favors this
model, so on real orders the errors are likely to be larger. The model also relies on the
BOM base value of each garment being right. Refit and check it on a factory's real orders
before using the answers to buy fabric.
