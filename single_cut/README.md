# Single-cut stereo tomato detection (stable)

Working system: detects tomato **center** + **one** stem/cut point on left/right stereo images.

Do not break this folder when experimenting — use `../three_cuts` for the 3-cut test variant.

## Run

```bash
# from tomato repo root
python single_cut/src/main.py
```

Inputs: `input/left.png`, `input/right.png`  
Outputs: `output/left_marked.jpg`, `output/right_marked.jpg`, `output/detections.json`

Uses `OPENAI_API_KEY` from `tomato/.env` (or `single_cut/.env`).

## Markers

- Red: fruit center
- Green: single stem/cut point
