# Football Predictor — Streamlit deployment

This package wraps your existing `form_predictor.py` script in a simple web dashboard.

## Features
- Generate upcoming fixture predictions by date and league.
- Choose the goal model (`rating`, `decay`, or `form`).
- Choose the statistics model (`rating` or `form`).
- View and download predictions as CSV.
- Run a historical backtest for one league.

## Deploy free with Streamlit Community Cloud

1. Extract this ZIP file.
2. Create/sign in to a GitHub account: https://github.com/
3. Create a **public** repository, for example `football-predictor`.
4. Upload these files to the repository root:
   - `app.py`
   - `form_predictor.py`
   - `requirements.txt`
   - `.gitignore`
5. Open https://share.streamlit.io/ and sign in with GitHub.
6. Choose **Create app**, select your repository and branch.
7. Set **Main file path** to `app.py`.
8. Deploy. Streamlit will install `requirements.txt` and provide a public URL.

## Run locally first (optional)

```bash
py -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

## Important notes
- The predictor downloads football-data.co.uk CSV files, so the hosted app needs outbound internet access.
- The app's local cache is temporary on many free hosting platforms. It may need to download data again after a restart.
- The free hosting service can sleep or have resource limits.
- The script's configured season list and available league data may need updating as seasons change.
- Do not commit private API keys, passwords, or personal data. This project currently uses public football-data.co.uk CSV URLs.
- This dashboard displays model estimates; it does not guarantee match outcomes or profitable betting.
