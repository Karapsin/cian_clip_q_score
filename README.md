# Measuring Product Quality Using Images

This repository contains the code and precomputed outputs for the paper **“Measuring Product Quality Using Images: The CLIP Q-Score and an Application to Real Estate”** by Fabian Slonimczyk and Danila Karapsin.

- Paper: https://arxiv.org/abs/2608.01544
- DOI: https://doi.org/10.48550/arXiv.2608.01544

The **CLIP Q-score** is an open, reproducible, and computationally efficient visual-quality metric based on contrastive language–image pre-training. It compares images with sets of natural-language descriptions through the open
`openai/clip-vit-base-patch32` model.

The application covers approximately 500,000 real-estate images and evaluates whether the metric predicts listing characteristics, asking prices, and time on the market for secondary sales and long-term rentals.

## License

This repository uses the **Creative Commons Attribution-NonCommercial-ShareAlike 4.0 International** license.

See [LICENSE](LICENSE) for the full license text.

## Repository overview

```text
code/
  clip_and_photo_stats/
    compute_clip_and_photo_stats.py   # Run the CLIP and image-quality pipeline
    prepare_variant_inputs.py         # Prepare the offer and selected-photo inputs
  figures_and_tables/
    figures.ipynb                     # Generate figure PDFs
    tables.ipynb                      # Generate regression tables and numeric exports
    build_exhibits_pdf.py             # Combine tables and figures into one PDF
    update_variant_report.py          # Build the HTML variant comparison report
  utils/
    clip_utils.py                     # CLIP model and embedding helpers
    image_quality.py                  # Image dimensions and technical-quality metrics
    paper_data.py                     # Listing, photo, and LLaMA4 data preparation
    paper_models.py                   # Hedonic and machine-learning price models
    paper_survival.py                 # Survival and Cox proportional-hazards models
    paper_variants.py                 # Interior-only and all-CLIP specifications
    paper_variant_plots.py            # Alternate-specification figures
    paper_variant_tables.py           # Alternate-specification tables

inputs/
  prompts.json                        # IEP, interior, exterior, and floor-plan prompts
  datasets/                           # Listing, geography, and precomputed analysis data

outputs/
  clip_and_photo_stats/               # Classification, CLIP, and photo-quality scores
  figures/                            # Individual figure PDFs
  tables/                             # LaTeX tables and numeric CSV exports

tables_and_figures.pdf                # Combined paper exhibit
requirements.txt
```

## What the code produces

The image pipeline performs four stages:

1. **Interior/exterior/plan classification** — classifies each photo as interior, exterior view, street/common-area, or floor plan.
2. **Interior quality scoring** — produces low-, medium-, and high-quality CLIP similarities and a probability associated with unfinished interiors.
3. **Technical image-quality metrics** — records dimensions, resolution, brightness, sharpness, clarity, and BRISQUE.
4. **Exterior and floor-plan quality scoring** — measures low-to-high quality for exterior images and floor plans.

The economic analysis compares two specifications:

- **A. Interior photos only:** interior Q-score and the count of interior photos.
- **B. All CLIP features:** interior, exterior, and floor-plan Q-scores, unfinished-interior probability, and a cross-type photo count.

## Installation

Create a Python environment and install the pipeline dependencies:

```bash
python -m venv .venv

# Linux/macOS
source .venv/bin/activate

# Windows
.venv\Scripts\activate

python -m pip install --upgrade pip
pip install -r requirements.txt
```

The export notebooks additionally use common analysis and plotting packages such as `geopandas`, `lifelines`, `matplotlib`, `seaborn`, `statsmodels`, `scikit-learn`, `scipy`, `patsy`, `shap`, and Jupyter. If they are not already installed, install them with:

```bash
pip install geopandas lifelines matplotlib seaborn statsmodels scikit-learn scipy patsy shap jupyter
```

Building `tables_and_figures.pdf` also requires a working XeLaTeX installation with `geometry`, `booktabs`, and `fontspec`, plus `fontconfig` and DejaVu Serif.

## Using the precomputed outputs

The repository includes the processed listings, scoring results, figures, tables, and combined exhibit. Open the notebooks from the repository root:

```bash
jupyter notebook code/figures_and_tables/figures.ipynb
jupyter notebook code/figures_and_tables/tables.ipynb
```

Run the cells in order to refresh the outputs under `outputs/`. The notebooks read the processed data already included in `inputs/datasets/` and `outputs/clip_and_photo_stats/`.

Build the combined PDF after refreshing the notebooks:

```bash
python code/figures_and_tables/build_exhibits_pdf.py
```

Build the HTML comparison report for variants A and B:

```bash
python code/figures_and_tables/update_variant_report.py
```

The report is written outside the repository as `../comparison_report.html` by default.

## Recomputing image scores

The raw property photographs are not included. Recomputing the image outputs requires access to the original image archive.

Before running:

- Configure the image source and SSH settings in `code/clip_and_photo_stats/compute_clip_and_photo_stats.py`.
- Set `STAGES_TO_RUN` to the stages required for the run.
- Set `FRESH_RUN = True` to discard resumable batch parts and restart a stage set.
- Ensure CUDA is available if GPU acceleration is desired; the pipeline otherwise falls back to CPU.

Then run:

```bash
python code/clip_and_photo_stats/compute_clip_and_photo_stats.py
```

The pipeline downloads images in property batches, caches intermediate batch files under `.parts/`, and writes final Parquet files to `outputs/clip_and_photo_stats/`.

If only selected exterior and floor-plan photo statistics need to be recomputed, `prepare_variant_inputs.py` can use either a local image root or SSH:

```bash
# Local image directory
python code/clip_and_photo_stats/prepare_variant_inputs.py --photo-root /path/to/cian_project_photos

# Remote image archive
python code/clip_and_photo_stats/prepare_variant_inputs.py --ssh-target user@host
```

The script also accepts `--offers-only`, `--archived-stats-dir`, `--ssh-config`, `--remote-root`, and `--workers`.

## Data and scoring details

- Listing and geography inputs are stored as Parquet files under `inputs/datasets/`.
- `listing_photo_offers.parquet` maps each property to the photo offer represented in the source listing links.
- Scores are prompt-based CLIP similarities rather than labels produced by a new or fine-tuned model.
- The quality-adjusted listing scores use residuals from regressions of raw photo scores on technical image characteristics, pooled separately by market.
- Model fittings and shared-sample comparisons are reproducible by rerunning the notebooks from the shipped data.

## Citation

```bibtex
@article{slonimczyk2026clipqscore,
  title   = {Measuring Product Quality Using Images: The CLIP Q-Score and an Application to Real Estate},
  author  = {Slonimczyk, Fabian and Karapsin, Danila},
  journal = {arXiv preprint},
  year    = {2026},
  eprint  = {2608.01544},
  archivePrefix = {arXiv},
  primaryClass = {econ.EM},
  doi     = {10.48550/arXiv.2608.01544}
}
```
