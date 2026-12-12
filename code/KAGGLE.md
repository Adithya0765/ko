# Kaggle T4 x2 run with local VLM inference

This notebook path uses `Qwen/Qwen2.5-VL-7B-Instruct` with 4-bit bitsandbytes weights. It runs two independent replicas—one per T4—and distributes distinct local media assets across workers. The GPUs are separate devices; this is data parallelism, not a combined 32 GB memory pool. Video is inspected through up to six sampled frames per clip. Findings are cached by media SHA-256 and attached to the existing output's creative recommendation/evidence fields; the deterministic evaluator continues to own allocation arithmetic and hard guardrails.

## Three Kaggle code cells

The repository branch must contain these changes before using Cell 1. Select **GPU T4 x2** and turn **Internet on** in Notebook settings. First-run model downloads are several GB. Stop the session when finished.

### Cell 1 — clone the prepared branch

```python
%cd /kaggle/working
!git clone --single-branch --branch arena/e6f2b1db-ko https://github.com/Adithya0765/ko.git
%cd /kaggle/working/ko
!git status --short
```

### Cell 2 — install runtime and select the vision model

```python
%cd /kaggle/working/ko
!pip -q install -U "transformers>=4.49.0,<5.0" accelerate bitsandbytes qwen-vl-utils opencv-python-headless

import torch
MODEL_ID = "Qwen/Qwen2.5-VL-7B-Instruct"
print("CUDA devices:", torch.cuda.device_count())
!nvidia-smi
assert torch.cuda.is_available() and torch.cuda.device_count() >= 2, "Choose Kaggle GPU T4 x2 first"
```

### Cell 3 — inspect media, build output, evaluate, and download

```python
%cd /kaggle/working/ko
!python code/vision.py --model {MODEL_ID} --workers 2 --max-frames 6 --max-new-tokens 256
!python code/main.py --input dataset/marketing_requests.csv --output output.csv --traces evaluation/agent_traces.jsonl
!python code/evaluation/main.py output.csv

from pathlib import Path
from IPython.display import FileLink, display
with open("evaluation/evaluation.md", encoding="utf-8") as f:
    report = f.read().splitlines()
print("\n".join(report[:12]))
review_rows = [line for line in report if "| REVIEW |" in line]
print("\nFirst review reasons:\n" + "\n".join(review_rows[:25]) if review_rows else "\nNo review cases.")
display(FileLink("output.csv"))
display(FileLink("evaluation/evaluation.md"))
display(FileLink("evaluation/usage_report.md"))
```

## Notes

- The Vision Language Model cache is written to `evaluation/visual_evidence.json`. Keep that file with the generated `output.csv` and traces if you need to reproduce the exact visual-enriched run.
- `vision.py` writes measured model call and token counts to `evaluation/vision_usage.json` and `evaluation/usage_report.md`; local T4 inference has no hosted API token bill, but the download uses Kaggle internet.
- Each unique asset is inspected once; unchanged SHA-256 entries are reused. The VLM returns a visual description, confidence-labelled visible text, uncertainty notes, and sampled video-frame timestamps.
- Visual observations can inform creative/production review, but never replace settled campaign outcomes or client limit checks. Review low-confidence OCR and safety-critical production findings against the asset.
- If VRAM errors occur, use `--max-frames 4`, reduce `max_pixels` in `vision.py`, or use one worker per GPU sequentially. The supported worker configuration deliberately keeps one model replica on each separate GPU.
