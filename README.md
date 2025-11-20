# House Price Prediction API

A lightweight FastAPI service for predicting house prices using a KNN regression model. The project includes model training, a REST API, and a Docker setup so reviewers can run everything easily.

## Project Structure

```
app/
  main.py
  schemas.py
  api_contract.md
  test_api.py
data/
  future_unseen_examples.csv
  kc_house_data.csv
  zipcode_demographics.csv
model/
  model_features.json
  model.pkl
scripts/
  create_model.py
  evaluate_model.py
Dockerfile
conda_environment.yml
README.md
```

## Environment Setup (Local)

Create environment:
```bash
conda env create -f conda_environment.yml
conda activate housing
```

Train the model (optional step):
```bash
python scripts/create_model.py
```

This generates:
- `model/model.pkl`
- `model/model_features.json`

## Run the API Locally

Start server:
```bash
uvicorn app.main:app --reload
```

Swagger UI: http://127.0.0.1:8000/docs

## Testing the API

Send sample predictions:
```bash
python app/test_api.py
```

The script takes 5 rows from `future_unseen_examples.csv` and posts them to the API.

## Docker Deployment

Build image:
```bash
docker build -t house-price-api .
```

Run container:
```bash
docker run -p 8000:8000 house-price-api
```

Access API: http://127.0.0.1:8000

## API Contract

**POST /predict**

Input: must follow the schema defined in `app/schemas.py`

Output example:
```json
{
  "predicted_price": 458520.0,
  "zipcode": "98118",
  "model_version": "1.0",
  "timestamp": "2025-11-20T18:31:56.408032+00:00"
}
```

## Model Evaluation

Run:
```bash
python scripts/evaluate_model.py
```

This prints:
- MAE
- RMSE
- R²
- Error distribution (mean, median, std)

## Notes

- The Docker image already contains trained model artifacts.
- Reviewers can build & run the API without retraining anything.
- Feature ordering is enforced using `model_features.json`.