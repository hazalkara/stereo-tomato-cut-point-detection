# Three-cuts stereo tomato detection (test)

Built on `single_cut`, but returns **three** spaced cut candidates on the branch:

- `cut_left` — left side of the vine
- `cut_middle` — middle / near fruit attachment
- `cut_right` — right side of the vine

Plus the fruit `center`. Intended for testing alternate harvest points.

Does **not** modify `single_cut`.

## Run

```bash
# from tomato repo root
python three_cuts/src/main.py
```

Inputs: `input/left.png`, `input/right.png`  
Outputs: `output/left_marked.jpg`, `output/right_marked.jpg`, `output/detections.json`

## Markers

| Color | Meaning |
|-------|---------|
| Red | Tomato center |
| Blue | Cut left |
| Green | Cut middle |
| Yellow | Cut right |

Points stay small; no connecting lines.

## JSON (per object)

```json
{
  "id": 1,
  "center": { "x": 320, "y": 234 },
  "cut_left": { "x": 250, "y": 180 },
  "cut_middle": { "x": 321, "y": 183 },
  "cut_right": { "x": 400, "y": 175 },
  "cuts_uncertain": false
}
```
