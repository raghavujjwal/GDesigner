# Running HumanEval and SVAMP on Kaggle with Qwen2.5-Coder-1.5B

These commands assume the notebook working directory contains this repository.
On Kaggle, enable a GPU accelerator before running the benchmark.
Run multi-line shell examples in a `%%bash` cell so exported environment
variables persist for the command in that cell.

## 1. Install the small Kaggle dependency set

```bash
pip install -r requirements-kaggle.txt
```

The full `requirements.txt` pins many desktop and CUDA-specific packages. Prefer
`requirements-kaggle.txt` on Kaggle.

## 2. Choose the Qwen model

Use the instruct checkpoint as the chat model:

```bash
export GDESIGNER_HF_MAX_NEW_TOKENS=768
export GDESIGNER_HF_TEMPERATURE=0
export GDESIGNER_HF_DEVICE_MAP=auto
export GDESIGNER_HF_DTYPE=auto
```

Pass the model with:

```text
--llm_name hf:Qwen/Qwen2.5-Coder-1.5B-Instruct
```

If Kaggle internet is disabled, add the Qwen model as a Kaggle model/input and
pass its local path instead, for example:

```text
--llm_name hf:/kaggle/input/qwen2.5-coder-1.5b-instruct/transformers/default/1
```

You can also set:

```bash
export GDESIGNER_HF_LOCAL_FILES_ONLY=1
```

## 3. Smoke test HumanEval

```bash
python experiments/run_humaneval.py \
  --llm_name hf:Qwen/Qwen2.5-Coder-1.5B-Instruct \
  --mode DirectAnswer \
  --agent_nums 1 \
  --batch_size 1 \
  --num_rounds 1 \
  --limit 2 \
  --result_file /kaggle/working/humaneval_qwen_smoke.json
```

## 4. Full HumanEval run

```bash
python experiments/run_humaneval.py \
  --llm_name hf:Qwen/Qwen2.5-Coder-1.5B-Instruct \
  --mode DirectAnswer \
  --agent_nums 1 \
  --batch_size 1 \
  --num_rounds 1 \
  --result_file /kaggle/working/humaneval_qwen.json
```

For the original multi-agent topology, replace the mode and agent count:

```bash
python experiments/run_humaneval.py \
  --llm_name hf:Qwen/Qwen2.5-Coder-1.5B-Instruct \
  --mode FullConnected \
  --agent_nums 5 \
  --batch_size 1 \
  --num_rounds 1 \
  --result_file /kaggle/working/humaneval_qwen_fullconnected.json
```

## 5. SVAMP dataset path

Add an SVAMP dataset to the Kaggle notebook inputs. The runner accepts JSON,
JSONL, or CSV files with common SVAMP fields such as `Body`, `Question`, and
`Answer`.

Example path:

```text
/kaggle/input/svamp/SVAMP.json
```

## 6. Smoke test SVAMP

```bash
python experiments/run_svamp.py \
  --dataset_json /kaggle/input/svamp/SVAMP.json \
  --llm_name hf:Qwen/Qwen2.5-Coder-1.5B-Instruct \
  --mode DirectAnswer \
  --agent_nums 1 \
  --batch_size 1 \
  --num_rounds 1 \
  --limit 5 \
  --result_file /kaggle/working/svamp_qwen_smoke.json
```

## 7. Full SVAMP run

```bash
python experiments/run_svamp.py \
  --dataset_json /kaggle/input/svamp/SVAMP.json \
  --llm_name hf:Qwen/Qwen2.5-Coder-1.5B-Instruct \
  --mode DirectAnswer \
  --agent_nums 1 \
  --batch_size 1 \
  --num_rounds 1 \
  --result_file /kaggle/working/svamp_qwen.json
```

## Notes

- `DirectAnswer` is much cheaper and is the right first run on Kaggle.
- `FullConnected` uses several generations per example, so expect it to be much
  slower.
- Result files are JSON arrays containing each question, model response,
  extracted answer, solved flag, and running accuracy.
- If the embedding model cannot be loaded, the code now falls back to
  deterministic local embeddings so the run can still proceed.
