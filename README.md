# Code and Proposed Dataset for APLER

![APLER Framework](Framework.png)
# APLER

**Adaptive Latent Event Reasoning with Process Distillation for Document-Level Event Extraction**

APLER is a document-level event extraction framework based on large language models and latent reasoning. This repository provides selected implementation code, training and evaluation utilities, and the Emergency-EE dataset for academic research.

![APLER Framework](Framework.png)

## Installation

The implementation is based on Python, PyTorch, Transformers, and PEFT. The dependencies are specified in `requirements.txt` (including PyTorch 2.7.1, Transformers 4.52.4, and PEFT 0.15.2).

```bash
git clone https://github.com/fakuanone/apler-main.git
cd apler-main
pip install -r requirements.txt
```

The default local APLER configuration described in the project documentation uses Qwen2.5-3B-Instruct with BF16 precision. Training requires access to the corresponding backbone weights and a compatible CUDA environment supporting BF16.

## Emergency-EE Dataset

Emergency-EE is a Chinese document-level emergency event extraction dataset comprising 4,518 documents, 21,144 event instances, and 88,594 argument values, covering 16 event types and 42 argument roles. Documents are stored in JSONL format, with event types, triggers, role arguments, and sentence-level evidence.

- [Dataset files](data/)
- [Dataset Card](data/DatasetCard.md)
- [Annotation Guidelines](docs/ANNOTATION_GUIDELINES.md)

## Usage

Run the following examples from the repository root in a Bash environment with the required local runtime inputs prepared. The commands use the default experiment settings and save execution logs alongside the experiment outputs.

### 1. Training

Set the experiment name, output directory, and log destination, then launch training.

```bash
RUN_NAME="apler_emergency_data"
OUTPUT_ROOT="outputs"
RUN_DIR="${OUTPUT_ROOT}/${RUN_NAME}"
LOG_DIR="${OUTPUT_ROOT}/logs"
TRAIN_LOG="${LOG_DIR}/${RUN_NAME}_train.log"

mkdir -p "$LOG_DIR"
(
  set -o pipefail
  python -u train.py \
    --output "$RUN_DIR" \
    2>&1 | tee "$TRAIN_LOG"
)
```

Training outputs and checkpoints are saved under the selected run directory. The console output is also recorded in the training log.

### 2. Evaluation

Select a checkpoint from the corresponding training run, specify the evaluation split, and save the evaluation report and execution log.

```bash
RUN_NAME="apler_emergency_data"
RUN_DIR="outputs/${RUN_NAME}"
CKPT_DIR="${RUN_DIR}/best"
EVAL_SPLIT="test"
REPORT_DIR="outputs/evaluation"
REPORT_PATH="${REPORT_DIR}/${RUN_NAME}_${EVAL_SPLIT}.json"
EVAL_LOG="${REPORT_DIR}/${RUN_NAME}_${EVAL_SPLIT}.log"

mkdir -p "$REPORT_DIR"
(
  set -o pipefail
  python -u test.py \
    --checkpoint "$CKPT_DIR" \
    --split "$EVAL_SPLIT" \
    --output "$REPORT_PATH" 2>&1 | tee "$EVAL_LOG"
)
```

The `best` or `last` checkpoint alias can be selected as needed. Evaluation results are written to the specified report path.

### 3. Resume Training

Continue an existing run from its original output directory and append the execution log.

```bash
RUN_NAME="apler_emergency_data"
RUN_DIR="outputs/${RUN_NAME}"
LOG_DIR="outputs/logs"
TRAIN_LOG="${LOG_DIR}/${RUN_NAME}_train.log"
mkdir -p "$LOG_DIR"
(
  set -o pipefail
  python -u train.py --output "$RUN_DIR" \
    --resume 2>&1 | tee -a "$TRAIN_LOG"
)
```

Keep the original experiment settings and runtime inputs unchanged when resuming training.

### 4. Additional Options

For further command-line options, refer to the help provided by the training and evaluation entry points.

```bash
python train.py --help
python test.py --help
```

## Released Resources

| Resource | Description |
| --- | --- |
| `src/`, `apler/src/` | Released model implementation code |
| `train.py` | Model training entry point |
| `test.py` | Event extraction evaluation entry point |
| `requirements.txt` | Software dependencies |
| `data/` | Emergency-EE dataset and dataset documentation |
| `docs/` | Annotation guidelines |

## License

Project-owned software and dataset resources are provided under noncommercial license terms as specified in [LICENSE](LICENSE). Third-party materials remain subject to their respective licenses.
