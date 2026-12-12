# Evidence-first campaign planner

This submission uses a model-free decision-science agent rather than an LLM call. It combines cutoff-aware SQL retrieval, pooled outcome/guardrail metrics, completed-experiment reconstruction, local creative-asset inspection, and a constrained budget optimizer. The budget ranking for ordinary cost-per-outcome cases uses campaign-level empirical-Bayes Gamma–Poisson shrinkage: a weak prior is estimated from the retrieved case's own outcome-per-dollar observations, and a 90% one-sided conservative yield is used to avoid overreacting to low-volume noise. The raw confirmed cost/outcome remains visible in the CSV. Explicit signed-block and net-contribution requests use their stated arithmetic instead of overriding it with a generic model.

## Run

From the repository root with the supplied `dataset/` files present:

```bash
python3 code/main.py --input dataset/marketing_requests.csv --output output.csv --traces evaluation/agent_traces.jsonl
python3 code/evaluation/main.py output.csv
```

The baseline run needs no external API, key, package install, or hosted model call (Python 3.10+ standard library only). Optional visual enrichment is available in `code/vision.py`; see `code/KAGGLE.md` and `notebooks/kaggle_vlm.ipynb` for a two-T4 Kaggle run using Qwen2.5-VL-7B in 4-bit mode. That optional path downloads model weights and requires `transformers`, `accelerate`, `bitsandbytes`, `qwen-vl-utils`, and OpenCV. `output.csv` is the complete 500-request run. The evaluator writes one verdict per case to `evaluation/evaluation.md`.

## Agent tools and evidence

`EvidenceTools` provides separate brief, scope, delivery, outcome, secondary-rate, ad-limit, completed-test, video-segment, and creative/media-catalog retrieval methods. All report reads apply the request's `as_of` cutoff. The media catalog reads local image/video files and records format, byte length, hash and available raster dimensions; creative claims are grounded in supplied copy/CTA, media paths, completed-test descriptions, or segment reports, rather than inferred visual details unsupported by metadata.

Outcome metrics are matched by the request's exact qualifying event. Pooled cost is total historical spend divided by settled matching outcomes. A missing or pending primary/guardrail report cannot qualify a placement. Secondary counts are pooled using their numerators and denominators. Budget feasibility respects scope caps, dated ad limits, eligibility, signed indivisible blocks, and post-rollout test affordability. A/B findings are reported only for completed assigned arms with primary outcome evidence available by cutoff; a proposed experiment never changes today's allocation.

## Evaluation

The evaluator verifies output schema/coverage, array JSON cells, brief and source references, cutoff-eligible delivery evidence, eligible campaign/scope IDs, budget reconciliation, metric/limit status for every funded placement, completed comparison provenance, proposed-test completeness, and agent trace coverage. Read `evaluation/evaluation.md` for all case verdicts and `evaluation/usage_report.md` for run cost accounting.
