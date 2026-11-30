.PHONY: setup data train test api dashboard mlflow docker

setup:      ## create venv and install everything
	python3.12 -m venv .venv && .venv/bin/pip install -r requirements-dev.txt && .venv/bin/pip install -e .
data:       ## download the dataset (~150 MB)
	.venv/bin/python -m fraud.data
train:      ## train models, log to MLflow, save best model
	.venv/bin/python -m fraud.train
test:
	.venv/bin/pytest -v
api:        ## http://127.0.0.1:8000/docs
	.venv/bin/uvicorn app.api:app --reload
dashboard:  ## http://localhost:8501
	.venv/bin/streamlit run app/dashboard.py
mlflow:     ## http://127.0.0.1:5000
	.venv/bin/mlflow ui --backend-store-uri sqlite:///mlflow.db
docker:
	docker build -t fraud-api . && docker run -p 8000:8000 fraud-api
