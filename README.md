# Russian Blue ↔ Grumpy Cat: CycleGAN Image Translation

An unpaired image-to-image translation system using CycleGAN, translating between
Russian Blue cats and Grumpy Cats without paired training data.

## Project Structure

```
cyclegan/
├── data/
│   ├── russian_blue/          # domain A images (Grumpify Cat dataset)
│   └── grumpy_cat/            # domain B images
├── src/
│   ├── models.py               # Generator + PatchDiscriminator architecture
│   ├── dataset.py              # Unpaired dataset loader + preprocessing
│   └── train.py                # Full training loop
├── outputs/
│   ├── checkpoints/            # saved generator weights (.pth)
│   └── samples/                # sample translations saved during training
├── api/
│   ├── inference.py            # loads a trained generator, translates one image
│   └── main.py                 # FastAPI /translate endpoint
├── frontend/
│   └── index.html              # upload UI, calls the API
├── report/
│   └── TECHNICAL_REPORT.md
└── requirements.txt
```

## Setup

```bash
pip install -r requirements.txt
```

No virtual environment is required to run this — a plain `pip install` into your
current Python environment is sufficient.

## Dataset

Download the Grumpify Cat dataset:
```
https://efrosgans.eecs.berkeley.edu/cyclegan/datasets/grumpifycat.zip
```
Extract it and place the two image folders at `data/russian_blue/` and
`data/grumpy_cat/` (verify which extracted folder — `trainA`/`trainB` — corresponds
to which breed before renaming, since this isn't guaranteed by folder name alone).

## Training

```bash
python -m src.train
```
Runs the full CycleGAN training loop (two generators, two discriminators,
adversarial + cycle-consistency + identity losses). Checkpoints are saved to
`outputs/checkpoints/` every 5 epochs; sample translated images are saved to
`outputs/samples/` after every epoch for visual progress tracking.

Training is compute-heavy at full resolution (256×256, 9 residual blocks) — a GPU
is strongly recommended. This project was trained on Google Colab's free-tier GPU.

Key hyperparameters (in `src/train.py`):
- `NUM_EPOCHS`, `BATCH_SIZE`, `LR`
- `LAMBDA_CYCLE`, `LAMBDA_IDENTITY` — loss weighting (see technical report for the
  hyperparameter experiment comparing `LAMBDA_CYCLE = 10` vs `15`)

## Running Inference + API

```bash
cd api
uvicorn main:app --reload --port 8000
```
Visit `http://127.0.0.1:8000/docs` for an interactive test page, or use the
frontend below.

`api/inference.py` loads the trained generator checkpoints (paths set near the
top of the file — update to point at whichever epoch's checkpoint you want to
serve) and exposes a `translate_image(pil_image, direction)` function used by
the API.

## Frontend

Open `frontend/index.html` directly in a browser (no build step, no server
needed for the page itself) while the FastAPI server is running. Upload a cat
image, choose a translation direction, and view the original and generated
image side by side.

## Report

See `report/TECHNICAL_REPORT.md` for the full writeup: architecture, training
methodology, experiments, results, and documented limitations/failure cases.