# Cloud Detect Trainer

Train the image classification model used by simpleCloudDetect. The trainer runs in
Docker, uses an NVIDIA GPU when present, and falls back to CPU. It exports an ONNX
model that is drop-in compatible with the detection app.

## Requirements

- Docker and Docker Compose.
- A data folder with one subfolder per class. Each subfolder name becomes a class.
- For GPU training: an NVIDIA GPU with the NVIDIA Container Toolkit installed.

## Data layout

```
data/
  Clear/      image1.jpg image2.jpg ...
  Cloudy/     ...
  Overcast/   ...
```

## Run

Set the data and output folders, then start the service.

```
DATA_DIR=/path/to/data RUNS_DIR=/path/to/runs docker compose up --build
```

Open http://localhost:8000.

For GPU, run on a host with the NVIDIA runtime and add `--gpus all`, or enable the
deploy block in docker-compose.yaml.

## Workflow

The trainer is a pipeline. Work the stages in order, or skip straight to Train if
your images are already sorted into one subfolder per class.

```
Raw -> Thin -> Sort -> Curate (manual) -> Prepare -> Train -> Results
```

Stages:

1. Thin (`/thin`): remove near-duplicate captures so the dataset is diverse, not
   redundant. Point it at the raw folder; the source is not modified.
2. Sort (`/sort`): use a trained model to classify images into one folder per class.
   Low-confidence images go to a `_review` folder.
3. Curate (manual): review the sorted folders on disk and move misplaced files by
   hand. There is no page for this step; it is a checkpoint before Prepare.
4. Prepare (`/prepare`): resize and lay out the curated images into the training
   dataset that Train consumes.
5. Train (`/train`): enter the data folder and select Scan to confirm classes and
   counts, pick a goal (Fast, Balanced, or Best), open Advanced settings if needed,
   then select Train and watch the live accuracy and loss chart.
6. Results (`/runs/{id}`): review accuracy and per-class scores, test the model with
   an image URL or an uploaded image, and download `model.zip` (containing
   `model.onnx`, `labels.txt`, and `metrics.json`).

Routes:

- `/` Overview: the pipeline map and recent runs.
- `/train` Train: the training page (formerly the landing page).
- `/runs` Results: the list of all runs, each linking to its results page.

## API

The browser UI and external agents use the same endpoints.

- POST /api/scan with {"data_dir": "/data"}
- POST /api/jobs with {"data_dir": "/data", "preset": "balanced", "overrides": {}}
- GET /api/jobs/{id} returns status and per-epoch metrics
- GET /api/runs and GET /api/runs/{id}
- POST /api/runs/{id}/predict with {"image_url": "..."} or /predict-upload with a file
- GET /api/runs/{id}/model downloads the zip
- GET /api/health and GET /api/device

Each epoch is also written to the container logs as a JSON line prefixed with EPOCH.

## Model contract

The exported model matches the detection app: ONNX opset 18, input name `input`
shape (1, 3, 300, 300) float32, output name `output` (raw logits), ImageNet
normalization, and labels.txt with one class per line in output-index order.
