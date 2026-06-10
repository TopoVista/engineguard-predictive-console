# EngineGuard Predictive Console

EngineGuard Predictive Console is a predictive-maintenance project for classifying engine health from sensor readings. The refreshed Streamlit interface keeps the original inference flow and model assets while presenting the project with cleaner portfolio-ready naming.

## Highlights

- Streamlit interface for scoring engine maintenance risk.
- Sensor inputs for RPM, pressure, and temperature readings.
- Random Forest model artifact stored in `models/best_model.joblib`.
- Training, inference, data preparation, and deployment helper scripts in `src/`.
- Static `index.html` showcase page for simple web deployment.

## Project Structure

```text
data/
models/
src/
Dockerfile
requirements.txt
index.html
vercel.json
```

## Run Locally

```bash
pip install -r requirements.txt
streamlit run src/app.py
```

## Notes

This repository intentionally omits old live-resource links and account-specific deployment instructions. Configure any hosting, tokens, or external model storage in your own environment before deploying the full Streamlit app.
