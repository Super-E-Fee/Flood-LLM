# Demo dataset (synthetic)

Twelve invented parcels around Toowong, Brisbane, with plausible coordinates,
elevations, flood levels, historical flags and neighbourhood relations. They are
**not** real council data and carry no scientific meaning: the only purpose is to
let you exercise the whole pipeline — validate, build, evaluate — on a laptop in
under a second, without the 519,009-parcel Brisbane dataset.

```bash
python -m floodllm.validate --data-dir examples/demo
python -m floodllm.dataset  --data-dir examples/demo --out-dir .temp/generated --k 2
python -m floodllm.dataset  --data-dir examples/demo --out-dir .temp/generated --split-mode file
```

The first build uses the default random 80/20 split (10 train / 2 test); the
second uses `splits.csv` (8 train / 4 test) and therefore exercises the same code
path as a spatial hold-out.

The files follow [`docs/DATA_FORMAT.md`](../../docs/DATA_FORMAT.md) exactly:

| file | rows |
| --- | --- |
| `property_details.csv` | 12 |
| `property_ground_truth.csv` | 12 |
| `his_flood.csv` | 12 |
| `splits.csv` | 12 (8 train, 4 test) |
| `spatial_relations.jsonl` | 12 |

Parcel ids start at `90012000`. Distances are metres, coordinates WGS84.
