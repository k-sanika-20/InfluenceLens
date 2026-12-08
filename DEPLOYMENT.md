# Deployment Guide

This project trains a comment-sentiment model (LightGBM + TF-IDF, tuned with
Optuna, class imbalance handled with ADASYN) and serves it through a Flask
API ([flask_app/app.py](flask_app/app.py)), consumed by the
[Chrome extension](chrome-extension/README.md).

## 1. Train the model locally

```bash
pip install -r requirements.txt
dvc repro
```

This downloads the public dataset, preprocesses it, runs the Optuna +
ADASYN training pipeline, and produces `lgbm_model.pkl` and
`tfidf_vectorizer.pkl` in the repo root, plus a baseline-vs-tuned comparison
at `reports/model_comparison.json`.

## 2. Run the API locally

```bash
cd flask_app
pip install -r requirements.txt
python app.py
```

Visit `http://localhost:5000/health` to confirm it's up. Import
[postman/InfluenceLens.postman_collection.json](postman/InfluenceLens.postman_collection.json)
into Postman to exercise every endpoint.

## 3. Run it with Docker

```bash
docker build -t influencelens .
docker run -p 5000:5000 influencelens
```

## 4. Deploy to AWS (EC2 Auto Scaling Group + CloudWatch)

You'll need your own AWS account and credentials configured on your machine
— run `aws configure` **yourself**, entering your own access key/secret.
Never share these keys with anyone, including in chat.

### One-time setup

```bash
aws configure                     # your own AWS access key / secret

# 1. Create an ECR repository for the image
aws ecr create-repository --repository-name influencelens --region us-east-1

# 2. Build and push the image
ECR_URI=$(aws ecr describe-repositories --repository-names influencelens \
  --query 'repositories[0].repositoryUri' --output text --region us-east-1)
aws ecr get-login-password --region us-east-1 | docker login --username AWS --password-stdin "$ECR_URI"
docker build -t "$ECR_URI:latest" .
docker push "$ECR_URI:latest"

# 3. Provision the EC2 Auto Scaling Group + CloudWatch dashboard
aws cloudformation deploy \
  --template-file deploy/cloudformation/infra.yaml \
  --stack-name influencelens \
  --capabilities CAPABILITY_IAM \
  --parameter-overrides EcrImageUri="$ECR_URI:latest" \
  --region us-east-1
```

This creates:
- An EC2 **Launch Template** whose instances pull the image from ECR and run
  it on boot (`deploy/cloudformation/infra.yaml`).
- An **Auto Scaling Group** (default: min 1, max 3) with a target-tracking
  scaling policy on CPU utilization (50%).
- A **CloudWatch dashboard** (`influencelens`) showing CPU and instance
  count.
- An IAM instance role scoped to ECR read + CloudWatch agent permissions
  only.

Find the running instance's public IP in the EC2 console (or
`aws autoscaling describe-auto-scaling-groups --auto-scaling-group-name influencelens-asg`)
and hit `http://<ip>:5000/health`.

### Redeploying after changes

```bash
docker build -t "$ECR_URI:latest" . && docker push "$ECR_URI:latest"
aws autoscaling start-instance-refresh --auto-scaling-group-name influencelens-asg
```

### Automating it via GitHub Actions

`.github/workflows/cicd.yaml` trains and tests the model on every push, and
will also build/push the image and trigger the instance refresh if you add
these to the GitHub repo settings:

- **Settings → Secrets and variables → Actions → Secrets**: `AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY`
- **Settings → Secrets and variables → Actions → Variables**: `AWS_REGION`, `ECR_REPOSITORY` (the `$ECR_URI` from above), `ASG_NAME` (`influencelens-asg`)

Without those, the workflow just trains and tests — no AWS calls are made.

### Tearing it down

```bash
aws cloudformation delete-stack --stack-name influencelens --region us-east-1
aws ecr delete-repository --repository-name influencelens --force --region us-east-1
```

## Notes

- MLflow tracking defaults to a local file store (`./mlruns`) — no separate
  tracking server needed. Set `MLFLOW_TRACKING_URI` to point at your own
  server if you set one up later.
- DVC remote storage (for `dvc push`/`dvc pull`) isn't configured — see
  `.dvc/config` for instructions on pointing it at your own S3 bucket.
- EC2 + ASG will incur real AWS cost while running — tear the stack down
  when you're not using it.
