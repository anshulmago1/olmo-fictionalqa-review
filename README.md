# OLMo FictionalQA Review Scheduling

Code and configuration for a paired continual-training experiment measuring whether repeated review
improves delayed retention of fictional facts in an OLMo-family language model.

## Headline result

Repeated review reduced final old-fact answer-token loss by approximately **4.3%** relative to no
review after a 180-step no-review buffer. Uniform and expanding-interval review performed nearly
identically.

| Condition | Reviews | Final old-fact loss ↓ | Final new-fact loss ↓ | Old-loss increase during buffer ↓ |
|---|---:|---:|---:|---:|
| No review | 0 | 3.981 | 2.993 | +0.151 |
| Uniform | 12 | 3.809 | 3.018 | +0.161 |
| Expanding | 12 | 3.808 | 3.015 | +0.158 |

Values are means across three paired seeds. Review improved the retained level, but did not
measurably slow forgetting during the buffer. This pilot does **not** establish that one spacing
schedule is better or that review improves general reasoning or pretraining efficiency.

## Experiment

- **Model:** [`allenai/DataDecide-dolma1_7-300M`](https://huggingface.co/allenai/DataDecide-dolma1_7-300M)
- **Pinned model revision:** `4b1b42ff7c5224a077c4f5624824dd7c8bbe98d7`
- **Adaptation:** LoRA, rank 16
- **Seeds:** 17, 23, and 42
- **Old knowledge:** 20 fictional events
- **New knowledge:** 40 separate fictional events
- **Stage one:** 60 updates learning old facts
- **Stage two:** 180 updates learning new facts, with scheduled review
- **Delayed test:** 180 additional new-fact updates with no old-fact review
- **Matched review budget:** 12 review updates for uniform and expanding
- **Primary metric:** held-out old-fact answer-token loss after the buffer

For each seed, all three conditions reuse the same stage-one checkpoint and the same old/new fact
split. The review arms share the same number of review updates and the same first and last review
steps; only the placement of the intervening reviews changes.

## Dataset

The experiment uses the public
[`jwkirchenbauer/fictionalqa`](https://huggingface.co/datasets/jwkirchenbauer/fictionalqa) dataset:

- configuration: `fict_qa`
- pinned revision: `131cb74fdc3e601b5e896ed768ad9852ea35a8f9`
- training input: fictional statements
- evaluation: separately worded questions and natural answers

Entire fictional events are assigned to either the old-fact or new-fact split to prevent story
leakage. The dataset is downloaded reproducibly by the code and is not committed to this repository.

## Repository map

- [`src/olmo_core/review_lab/`](src/olmo_core/review_lab/): dataset construction, review schedules,
  training, evaluation, and reporting
- [`configs/final.yaml`](configs/final.yaml): exact three-seed experiment used for the headline result
- [`configs/smoke.yaml`](configs/smoke.yaml): short GPU smoke test
- [`tests/`](tests/): unit tests

## Setup

Use Python 3.10–3.12 on a CUDA machine. Install the version of PyTorch appropriate for the machine
first, then install the experiment:

```bash
git clone https://github.com/anshulmago1/olmo-fictionalqa-review.git
cd olmo-fictionalqa-review
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
# Install CUDA-enabled PyTorch following https://pytorch.org/get-started/locally/
python -m pip install -e '.[train,dev]'
python -m pip install --no-deps 'ai2-olmo==0.6.0'
```

The experiment pins Transformers 4.57.6 because the public DataDecide checkpoint uses the legacy
`hf_olmo` model wrapper.

## Reproduce

Run the unit tests:

```bash
pytest -q
```

Build the pinned FictionalQA split and inspect the resolved schedules:

```bash
olmo-review --config configs/final.yaml build-data
olmo-review --config configs/final.yaml inspect
olmo-review --config configs/final.yaml doctor
```

Run all three paired conditions:

```bash
olmo-review --config configs/final.yaml sweep
```

Completed condition runs are skipped automatically. Rebuild the report without retraining with:

```bash
olmo-review --config configs/final.yaml summarize
```

Outputs are written under `runs/review_lab/olmo370m-fictionalqa-3seeds-buffer180/`, including the
aggregate and seed-level CSV files, a Markdown report, a retention–plasticity plot, and complete
per-condition metric traces.

## Provenance

This standalone repository was extracted from the experiment contributed to
[`edu-llm/OLMo-core`](https://github.com/edu-llm/OLMo-core/pull/27). It contains the experiment code
and final configurations only; model checkpoints, downloaded data, and generated runs are excluded.

## License

Apache 2.0. See [`LICENSE`](LICENSE).
