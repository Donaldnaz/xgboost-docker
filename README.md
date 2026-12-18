# Fraud Detection

An XGBoost fraud detection system trained in Amazon SageMaker and deployed to AWS Lambda as a container.

Kaggle transaction data is cleaned with pandas and NumPy. scikit-learn splits the data and scores the model with ROC-AUC and PR-AUC. XGBoost learns the classifier in SageMaker. The saved model is baked into a Docker image, pushed to Amazon ECR, and invoked through Lambda for real-time fraud scores.

```text
Kaggle CSV
    -> pandas / NumPy cleaning
    -> scikit-learn split and metrics
    -> XGBoost training in Amazon SageMaker
    -> artifacts/model.ubj
    -> Docker image -> Amazon ECR -> AWS Lambda
```

## Stack

* **Data:** pandas, NumPy, Kaggle transactions
* **Training:** Amazon SageMaker, scikit-learn, XGBoost
* **Serving:** Docker, Amazon ECR, AWS Lambda (container image)

## Project structure

```text
xgboost-docker/
├── data/
│   └── raw/                         # gitignored Kaggle CSV
│       └── .gitkeep
├── notebooks/
│   └── fraud_detection.ipynb        # SageMaker-style explore, split, and train
├── src/
│   ├── preprocess.py                # pandas / NumPy cleaning and features
│   └── train.py                     # scikit-learn split + XGBoost training
├── lambda/
│   ├── Dockerfile                   # AWS Lambda Python base image
│   ├── lambda_function.py           # inference handler
│   ├── requirements.txt
│   └── event.json                   # sample invoke payload
├── artifacts/                       # SageMaker XGBoost model.ubj
├── requirements-train.txt
└── README.md
```

`app.py`, the root `Dockerfile`, and `requirements.txt` are a local HTTP server for checking a model file. The system deployed from this repo is the Lambda container in `lambda/`.

## 1. Kaggle data

Download the transactions file from Kaggle and save it as:

```text
data/raw/transactions.csv
```

The CSV stays on your machine. Git ignores everything in `data/raw/` except `.gitkeep`.

Expected columns:

| Column | Role |
| :--- | :--- |
| `TransactionID` | Identifier, returned with the score |
| `MerchantID` | Identifier, also used for the train-only fraud rate |
| `Timestamp` | Parsed into `HourOfDay` and `DayOfWeek` |
| `Amount` | Model feature |
| `is_fraud` | Target, `0` or `1` |
| `IsFestiveDate` | Optional. Missing values are filled with `0` |

Rename columns from the Kaggle download to these names before training. `MerchantFraudRateSmoothed` is not in the raw file. It is computed from the training split only, then mapped onto later rows.

## 2. Preprocess and train in SageMaker

The training code is what ran for the SageMaker XGBoost model. Reproduce it locally, or in a SageMaker notebook, with:

```bash
pip install -r requirements-train.txt
python src/train.py
```

`src/preprocess.py` parses types with pandas and builds the numeric matrix with NumPy. `src/train.py` does four things:

1. Stratified 80/20 split with scikit-learn.
2. Merchant fraud rate fit on the training rows only, with a count smoothing prior.
3. XGBoost training with `scale_pos_weight` for the rare fraud class.
4. Save `artifacts/model.ubj`.

The same steps are in `notebooks/fraud_detection.ipynb`. Open it with the working directory set to the repo root.

Holdout metrics are ROC-AUC and PR-AUC. PR-AUC is the one to watch when fraud is about 1% of rows.

## 3. Deploy the SageMaker model to Lambda

Copy the trained XGBoost file to `artifacts/model.ubj` if SageMaker wrote it elsewhere. Uncomment the model `COPY` in `lambda/Dockerfile`, then build from the repo root:

```bash
docker build --platform linux/amd64 -f lambda/Dockerfile -t fraud-lambda:local .
```

Run the Lambda runtime interface emulator:

```bash
docker run --platform linux/amd64 -p 9000:8080 -e FRAUD_THRESHOLD=0.5 fraud-lambda:local
```

Invoke it with the sample event:

```bash
curl -XPOST "http://localhost:9000/2015-03-31/functions/function/invocations" -H "Content-Type: application/json" -d @lambda/event.json
```

### `lambda/event.json`

```json
{
  "transactions": [
    {
      "TransactionID": "txn_9001",
      "MerchantID": "M_042",
      "Amount": 1240.5,
      "HourOfDay": 2,
      "DayOfWeek": 5,
      "IsFestiveDate": 1,
      "MerchantFraudRateSmoothed": 0.018
    }
  ]
}
```

### Example response

```json
{
  "statusCode": 200,
  "headers": {
    "Content-Type": "application/json"
  },
  "body": "{\"results\": [{\"TransactionID\": \"txn_9001\", \"MerchantID\": \"M_042\", \"fraud_score\": 0.7421, \"is_fraud_flag\": true}]}"
}
```

Push that image to Amazon ECR and set the Lambda function package type to Image. The handler is `lambda_function.handler`.

## Lambda environment variables

| Variable | Description | Default |
| :--- | :--- | :--- |
| `FRAUD_THRESHOLD` | Score at or above this value sets `is_fraud_flag` | `0.5` |
| `MODEL_PATH` | Model file inside the container | `/var/task/model.ubj` |

## Deploy notes

* Build for `linux/amd64`. Lambda container images use that architecture.
* The feature order in `src/preprocess.py` and `lambda/lambda_function.py` is the same list. Change both together.
* Bake `model.ubj` into the image. The handler does not download the model at invoke time.
