# Fashion Trend Predictor

A multi-source fashion trend pipeline that combines text + images to score trends, cluster similar signals, and run forecasting + clustering for decision support.

## What this repo delivers
- Trend scoring: freshness decay, growth (log-diff), breadth bonus, and stage classification.
- Trend de-duplication: TF-IDF + cosine similarity clustering to reduce clutter.
- Image trends: CLIP tags + MMFashion attributes + OpenCV colors aggregated weekly.
- Models: forecasting (Prophet/ARIMA) with backtest metrics + KMeans on CLIP embeddings.

## Quick start (evaluator)

```bash
# From repo root
python -m venv .venv
# Windows: .venv\Scripts\activate
# Mac/Linux: source .venv/bin/activate

pip install -e ".[dev]"
```

Optional extras (recommended for full pipeline):

```bash
pip install -e ".[sources,nlp,vision,modeling]"
```

### Large files (download separately)
The following assets are too large for GitHub and should be downloaded manually:
- MMFashion checkpoint: <ADD_DRIVE_LINK_FOR_MMFASHION_CHECKPOINT>
- Merged image archive: <ADD_DRIVE_LINK_FOR_IMAGE_ARCHIVE>

After download:
1) Place the MMFashion checkpoint at `mmfashion/checkpoint/CateAttrPredict/resnet/global/epoch_40.pth`
2) Extract images into `data/processed_merged/images/`

### Use the merged dataset (no reprocessing)
The deduped, source-wise merged data is stored here:
- `data/processed_merged/`
- `data/processed_merged/manifest.json` (what was merged)

### Run key pipelines
Text sources (example):
```bash
python -m ftp.cli run --config configs/pipeline.yaml --source reddit
python -m ftp.cli run --config configs/pipeline.yaml --source google_trends
```

Image trends (uses local images + MMFashion + CLIP):
```bash
python -m ftp.cli image-trends --config configs/pipeline.yaml
```

Model training (forecasting + KMeans; classification is disabled by default):
```bash
python -m ftp.cli models --config configs/pipeline.yaml --image-run data/processed/<RUN_ID>_image_trends
```

Outputs land in `data/processed/` (runs) and `reports/` (summaries/comparisons).

### Final submission outputs
The latest finalized artifacts are copied here:
- `final/image_trends/`
- `final/models/` (includes `forecast_metrics.csv`)

## Configuration
Edit `configs/pipeline.yaml` to adjust sources, thresholds, clustering, and modeling settings.

Notes:
- YouTube source requires an API key in `configs/pipeline.yaml` (sources.youtube.api_key).
- Network access is required for live scraping (Reddit, Google Trends, Flickr, etc.).
- CLIP labels are loaded from `data/aux/clip_labels.txt` via `image_trends.clip.labels_path` in `configs/pipeline.yaml`.

## Repo structure (high level)
- `src/ftp/`: core pipeline, sources, scoring, clustering, modeling.
- `configs/`: pipeline configuration.
- `data/processed_merged/`: deduped, source-wise merged outputs.
- `reports/`: comparisons, reports, and helper scripts.
