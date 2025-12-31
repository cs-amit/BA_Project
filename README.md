# Fashion Trend Predictor (Global-first -> Country localization)

This repo detects fashion trends globally (from text signals), then produces a country-level view:
- local momentum
- local lifecycle stage (Emerging/Rising/Peaking/Declining)
- gap vs global stage

## Quick start

```bash
# From repo root
python -m venv .venv
# Windows: .venv\Scripts\activate
# Mac/Linux: source .venv/bin/activate

pip install -e ".[dev]"
cp .env.example .env
```

Run the sample pipeline (uses synthetic data for now):

```bash
python -m ftp.cli run --config configs/pipeline.yaml
```

Run the Reddit ingestion (requires network access):

```bash
python -m ftp.cli run --config configs/pipeline.yaml --source reddit
```

Outputs land in `data/processed/` and `reports/`.

## What exists today
- A clean schema (Trend / Signal / TrendCountry)
- A scoring module (momentum, breadth, decay) with simple, explainable math
- A local demo run that generates fake signals and runs end-to-end


## Large files (download separately)
The following assets are too large for GitHub and should be downloaded manually:
- MMFashion checkpoint: <ADD_DRIVE_LINK_FOR_MMFASHION_CHECKPOINT>
- Merged image archive: <ADD_DRIVE_LINK_FOR_IMAGE_ARCHIVE>

After download:
1) Place the MMFashion checkpoint at `mmfashion/checkpoint/CateAttrPredict/resnet/global/epoch_40.pth`
2) Extract images into `data/processed_merged/images/`

## Next steps (when you're ready)
- Plug real sources (Reddit / Google Trends / Instagram metadata / Pinterest)
- Add country inference rules per platform
- Add dashboard (Streamlit) or export to Excel/PowerPoint
