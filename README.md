# Flood-LLM

Code for **Flood-LLM: An AI-Driven Framework for Property-Level Flood Risk
Assessment Using Multi-Source Urban Data** (Sustainability 2026, 18, 2957,
[doi:10.3390/su18062957](https://doi.org/10.3390/su18062957)).

Flood-LLM estimates the council's property-level flood-risk levels — creek,
river, storm tide and overland flow, each on a 0-3 scale — from heterogeneous
urban data (parcel geometry, terrain, drainage infrastructure, waterways,
historical flood extents) using a multi-agent LLM framework:

```
  property + neighbours, 100 m buffer
              │
   ┌──────────┴───────────┐
   │ Relevant Info Agent  │  structured records → natural-language context
   └──────────┬───────────┘
              │
   ┌──────────┴───────────┐
   │ Div-max Neighbor     │  keep k maximally diverse neighbours,
   │ Info Agent           │  summarise the rest ("X is similar to Y")
   └──────────┬───────────┘
              │  context
   ┌──────────┴───────────┐
   │ Learnable Estimation │  LoRA-tuned LLM → $[creek, river, storm, overland]$
   │ Agent                │  plus a written rationale
   └──────────────────────┘
```

This repository contains everything needed to go from a processed dataset to
trained checkpoints, predictions and the paper's metrics. Training is delegated
to [LLaMA-Factory](https://github.com/hiyouga/LLaMA-Factory); the multi-agent
plumbing, the data contract and the evaluation are here.

## ⚠️ Data availability

**The processed Brisbane tables are not included here.** The underlying layers are licensed by Brisbane City
Council and the Queensland Government.

The raw layers are public. Download them from the sources below and rebuild the
processed tables with the tools in this repository; the whole path is scripted.

| layer | source |
| --- | --- |
| Property parcels, waterways, gullies, pipes, coastline, historical flood extents | [Brisbane City Council Open Data Portal](https://data.brisbane.qld.gov.au/pages/home/) |
| Contour map (elevation) | [Queensland Spatial Catalogue](https://qldspatial.information.qld.gov.au/catalogue/custom/index.page) |
| Flood risk labels (Flood Awareness Maps) | same portals; the four per-hazard layers |

```bash
# 1. labels from the four Flood Awareness Maps (High=3, Medium=2, Low/Very Low=1)
python tools/assign_labels.py --raw data/raw/brisbane_flood \
    --out data/raw/property_ground_truth.csv

# 2. the three tables: details, labels, history
python tools/import_bcc_exports.py --raw data/raw/brisbane_flood \
    --out data/processed --ground-truth data/raw/property_ground_truth.csv

# 3. neighbours, 100 m infrastructure, coastline distance (needs geopandas)
python tools/build_spatial_relations.py --raw data/raw/brisbane_flood \
    --out data/processed/spatial_relations.jsonl --buffer-m 100

# 4. check the result against the documented contract
python -m floodllm.validate --data-dir data/processed --strict --digest
```

What is published here is the exact **[data format specification](docs/DATA_FORMAT.md)**
and a validator that enforces it, so a dataset rebuilt from the portals is
checked against the same contract the code expects. The step-by-step rebuild
recipe, with sizes and runtimes, is in
**[docs/DATA_REQUESTS.md](docs/DATA_REQUESTS.md)** — that page is also the reply to
send to anyone who asks for the data.

A 12-parcel **synthetic** dataset in [`examples/demo`](examples/demo) lets you run
the whole pipeline without any real data.

## Install

```bash
pip install -r requirements.txt          # numpy only (validation, prompts, metrics)
pip install -e .                         # optional: floodllm-validate / -build / -evaluate
```

Training additionally needs LLaMA-Factory:

```bash
pip install llamafactory
```

## Quick start

```bash
# 1. validate (synthetic demo, runs in <1 s)
python -m floodllm.validate --data-dir examples/demo

# 2. build LLaMA-Factory training/test files
#    (random 80/20 split by default; --split-mode file uses splits.csv)
python -m floodllm.dataset --data-dir examples/demo \
    --out-dir data/generated --k 2 --cutoff-len 4096
# -> data/generated/{train,test}_samples.json, dataset_info.json, build_stats.json

# 3. train and predict on a GPU machine
llamafactory-cli train configs/lora_qwen3_1_7b_instruct.yaml
llamafactory-cli train configs/predict_qwen3_1_7b_instruct.yaml

# 4. score the predictions
python -m floodllm.evaluate \
    --predictions outputs/predict_qwen3_1_7b/generated_predictions.jsonl \
    --area-csv data/processed/property_details.csv
# -> outputs/eval/report.md, outputs/eval/metrics.json
```

Reproducing the paper's numbers, including ablations and the k-sweep, is
described step by step in **[docs/REPRODUCTION.md](docs/REPRODUCTION.md)**.

## Repository layout

```
floodllm/
  schema.py      the data contract (single source of truth) + Markdown renderer
  io_utils.py    streaming CSV/JSONL readers with encoding fallbacks
  validate.py    validator + in-memory Dataset; `python -m floodllm.validate`
  context.py     Relevant Info Agent: records -> prompt text
  neighbor.py    Div-max Neighbor Info Agent (Eq. 21-24)
  agents.py      optional LLM summaries + LLM embeddings (torch/transformers)
  prompt.py      prompt templates, $[c,r,s,o]$ formatting and parsing
  dataset.py     builds LLaMA-Factory train/test files; `python -m floodllm.dataset`
  metrics.py     confusion matrix, Accuracy, Level Accuracy, A.P.A.
  evaluate.py    scores generated_predictions.jsonl; `python -m floodllm.evaluate`
  baselines.py   SVM / Random Forest / MLP baselines (scikit-learn)
configs/         LLaMA-Factory LoRA train/predict YAML for LLaMA-3.2-1B and Qwen3-1.7B
data/            dataset_info template (generated files are git-ignored)
docs/            DATA_FORMAT.md, PROMPTS.md, REPRODUCTION.md, DATA_REQUESTS.md
examples/demo/   synthetic 12-parcel dataset
tools/           build spatial relations from shapefiles, rebuild the CSVs from BCC
                 exports, register the dataset with LLaMA-Factory, pre-push checks
tests/           61 unit tests, no GPU required
```

## Design notes

* **The format is the contract.** `floodllm/schema.py` declares every column, its
  type and its bounds; the validator, the dataset builder and
  `docs/DATA_FORMAT.md` (`--print-spec`) are generated from it. Loaders call the
  validator first, so a malformed table cannot reach training.
* **No GDAL, no torch in the core.** Spatial joins happen upstream; the core
  package needs numpy at most, and the whole test suite runs on a CPU.
* **Deterministic prompts.** Neighbour selection breaks ties by id, infrastructure
  is sorted by distance, and no sampling is involved, so the same dataset always
  produces byte-identical prompts.
* **Honest gaps.** `docs/REPRODUCTION.md` separates what the paper states, what
  this implementation chose where the paper is silent, and what could not be
  reconstructed at all.

## Results

Overall accuracy (%) against the Brisbane City Council flood maps, from Table 3:

| Model | Creek | River | Storm tide | Overland flow |
| --- | --- | --- | --- | --- |
| SVM | 66.74 | 56.11 | 73.41 | 53.15 |
| Random Forest | 68.70 | 60.86 | 78.55 | 55.95 |
| MLP | 72.32 | 60.15 | 75.33 | 55.08 |
| GCN | 80.70 | 83.59 | 80.75 | 76.48 |
| LLaMA-3.2-1B-Instruct (untuned) | 4.84 | 5.10 | 3.45 | 2.05 |
| Qwen3-1.7B-Instruct (untuned) | 5.70 | 6.15 | 7.59 | 6.04 |
| Flood-LLaMA | 88.80 | 90.75 | 91.75 | 80.55 |
| Flood-Qwen | 90.40 | 88.55 | 95.45 | 87.60 |



## Citation

```bibtex
@article{jiang2026floodllm,
  title   = {Flood-LLM: An AI-Driven Framework for Property-Level Flood Risk
             Assessment Using Multi-Source Urban Data},
  author  = {Jiang, Jing and Wang, Yifei and Manfredini, Manfredo},
  journal = {Sustainability},
  volume  = {18},
  number  = {6},
  pages   = {2957},
  year    = {2026},
  doi     = {10.3390/su18062957}
}
```

## License

Apache-2.0 (see [LICENSE](LICENSE)). The code is released for research use; the
data it was trained on is not included and remains subject to its own licences.

## Scope

Flood-LLM is an exploratory research framework. It is not a substitute for
hydrodynamic modelling and must not be used for statutory or regulatory flood
decisions. See the paper's Discussion (Section 4.4) for the limitations of the
approach.
