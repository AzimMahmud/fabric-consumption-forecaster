#!/usr/bin/env sh
# Starts the Streamlit version of the Fabric Consumption Forecaster, using uv
# (https://docs.astral.sh/uv/). The first run builds a private Python 3.12 environment in
# .venv; uv fetches Python 3.12 by itself if the computer does not have it.
# It needs the Gradio app's folder, ../fabric-forecast-app, for the model and its files.
cd "$(dirname "$0")" || exit 1

if ! command -v uv >/dev/null 2>&1; then
    echo "uv was not found. Install it first: https://docs.astral.sh/uv/getting-started/installation/"
    exit 1
fi

if [ ! -x .venv/bin/python ] || ! .venv/bin/python -c "import joblib, streamlit, sklearn, xgboost, tensorflow" 2>/dev/null; then
    echo "Setting up for the first time. This downloads the packages and may take a few minutes."
    rm -rf .venv
    uv venv --python 3.12 .venv || exit 1
    uv pip install --python .venv/bin/python -r requirements.txt || { rm -rf .venv; echo "Setup failed; run again."; exit 1; }
fi
echo "Starting. When it says the app is ready, open http://127.0.0.1:8501 in your browser."
exec .venv/bin/python -m streamlit run streamlit_app.py --server.address 127.0.0.1 "$@"
