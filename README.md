## AQI Forecast

`aqi-forecast` is a small but complete Python project that fetches historical Air Quality Index (AQI) measurements, trains an LSTM deep learning model, and exposes predictions through a FastAPI service plus a dark-themed Streamlit dashboard.

### Features
- Automated data ingestion from OpenAQ with a realistic synthetic fallback.
- Feature engineering pipeline with lags, rolling stats, and calendar fields.
- Reproducible training script that trains an LSTM model and persists it with scaler metadata.
- Production-ready FastAPI prediction service and Streamlit UI.
- **Seasonal analysis**: Predict seasonal changes based on historical patterns and forecast trends.
- Docker + Makefile workflows, pytest test suite, and CI starter workflow.

### Project Layout
```
aqi-forecast/
├── data/
├── frontend/
├── models/
├── src/
├── tests/
└── ...
```

### Prerequisites
- Python 3.10+
- pip
- Optional: Docker / Docker Compose

### Quick Start
```bash
git clone <repo>
cd aqi-forecast
python -m venv .venv
.venv\Scripts\activate  # or source .venv/bin/activate
pip install -r requirements.txt
```

### From-Scratch Runbook
1. **Clone + enter project**
   ```bash
   git clone <repo>
   cd aqi-forecast
   ```
2. **Create and activate a virtualenv**
   ```bash
   python -m venv .venv
   # Windows
   .venv\Scripts\activate
   # macOS/Linux
   source .venv/bin/activate
   ```
3. **Install dependencies**
   ```bash
   pip install --upgrade pip
   pip install -r requirements.txt
   ```
4. **Train the baseline model (creates data + artifacts)**
   ```bash
   python src/train_model.py
   ```
5. **Start backend API**
   ```bash
   uvicorn src.api.main:app --reload --port 8000
   ```
6. **In a new terminal (same venv), launch Streamlit UI**
   ```bash
   streamlit run frontend/streamlit_app.py
   ```
7. **Optional: run tests**
   ```bash
   pytest
   ```

### Make Targets
```bash
make install     # create venv & install deps
make train       # fetch/generate data and train the model
make run-api     # start FastAPI with uvicorn on :8000
make run-ui      # launch Streamlit dashboard on :8501
make test        # run pytest
```

### Training
`python -m src.train_model` downloads (or synthesizes) data, creates sequences, splits chronologically, trains an LSTM model with early stopping, evaluates MAE/RMSE, and stores `models/model.keras` plus `models/scaler.joblib`. The LSTM model uses a sequence length of 14 days to predict the next day's AQI.

### Running the API
```bash
uvicorn src.api.main:app --reload --port 8000
```
Endpoints:
- `GET /` – project info
- `GET /health` – service status + model metadata
- `POST /predict`

Example request:
```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"city": "Delhi", "days_of_history": 90, "parameter": "pm25"}'
```

Response includes seasonal information:
```json
{
  "predicted_aqi": 145.2,
  "city": "Delhi",
  "model": "LSTM",
  "seasonal_info": {
    "current_season": "Winter",
    "seasonal_pattern": 138.5,
    "seasonal_change": 6.7,
    "next_season": "Spring",
    "forecast_trend": -12.3
  }
}
```

### Streamlit UI (Dark Mode)
```bash
streamlit run frontend/streamlit_app.py
```
The dashboard fetches recent AQI history, visualises it via dark-friendly charts, invokes the FastAPI `/predict` endpoint, and highlights the next-day AQI forecast. 

**Seasonal Analysis Features:**
- Displays current season and seasonal patterns
- Shows predicted AQI vs historical seasonal average
- Visualizes seasonal trends with interactive charts
- Forecasts seasonal patterns for the next 90 days
- Compares prediction against historical seasonal patterns

If the API is offline, the UI falls back to a naive persistence prediction and displays a warning. Override the backend URL with `API_URL=http://host:8000 streamlit run ...` or via `st.secrets`.

**Manual dataset uploads:** switch the sidebar source selector to “Upload CSV” and provide the [Air Quality Data in India](https://www.kaggle.com/datasets/rohanrao/air-quality-data-in-india) `city_day.csv` file (or any CSV with `Date`, `City`, `AQI`). The app charts your uploaded data and, if you have trained the local model, produces an on-device prediction using the same RandomForest artifacts.

### Docker
Build & run via Docker Compose:
```bash
docker compose up --build
```
This launches both the FastAPI service (`localhost:8000`) and Streamlit UI (`localhost:8501`).

### Data Notes
- **Primary data source**: `city_day.csv` - Air Quality Data in India from Kaggle (https://www.kaggle.com/datasets/rohanrao/air-quality-data-in-india)
  - Contains AQI data for multiple Indian cities from 2015-2020
  - Automatically loaded when available in the project root
- **Fallback sources**:
  - [OpenAQ](https://docs.openaq.org/) API (no API key required) for cities not in city_day.csv
  - Synthetic AQI data generator when all else fails
- Sample data is saved to `data/sample_aqi.csv` for reference.

### Improvements
- Add more LSTM layers or use bidirectional LSTM/GRU for better sequence learning.
- Incorporate attention mechanisms or Transformer architectures.
- Add meteorological covariates (temperature, humidity, wind) and pollutant mixtures as additional features.
- Use ensemble methods combining LSTM with other models (XGBoost, etc.).
- Deploy inference via serverless or managed containers, enable caching, add monitoring/alerting.

### Testing & CI
`pytest` covers feature engineering and API contract (with graceful skips when the model is absent). `.github/workflows/ci.yml` runs `make test` on GitHub Actions.

### Screenshots
Add Streamlit screenshots or animated GIFs under `docs/` and reference them here to showcase the dark-themed dashboard.

### License
MIT (update as needed).

