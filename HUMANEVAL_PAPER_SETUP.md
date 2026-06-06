# HumanEval paper setup

Primary source: [G-Designer: Architecting Multi-agent Communication Topologies via Graph Neural Networks](https://openreview.net/pdf/ac2d69ee4852bf5e47910fa3e4da09a7322def18.pdf)

Paper facts used here:

- The original paper used GPT models through the OpenAI API.
- This reproduction keeps the paper's multi-agent HumanEval protocol but substitutes `Qwen/Qwen2.5-Coder-1.5B-Instruct` as the underlying LLM.
- The HumanEval setup uses five agents with different programming personas.
- Multi-agent temperature is `1`; single-agent baselines use `0`.
- The summarizer produces the final answer after `K = 3` rounds.
- The NodeEncoder uses `all-MiniLM-L6-v2` with embedding dimension `384`.
- The reported optimization uses `M = 10` graph samples.
- The optimization subset size is `B' in {40, 80}`; the repo default of 10 batches with batch size 4 gives `B' = 40`.

Important honesty note:

The public repo is not a line-by-line implementation of every equation in Sections 4.2 and 4.3 of the paper. In particular, the paper describes a VGAE encoder-decoder plus the refinement objective in Equation (14). The dedicated runner here enforces the paper's HumanEval experimental setup and uses the authors' public code path, but it should be described as a paper-aligned reproduction setup, not a new exact rewrite of Equations (10)-(17). Because this version uses Qwen instead of GPT, its numbers should not be reported as the paper's original HumanEval results.

Run:

```bash
python experiments/run_humaneval_paper.py \
  --llm_name hf:Qwen/Qwen2.5-Coder-1.5B-Instruct \
  --mode FullConnected \
  --batch_size 4 \
  --num_rounds 3 \
  --num_iterations 10 \
  --paper_sample_times 10 \
  --result_file result/humaneval_paper.json \
  --trace_file result/humaneval_paper_trace.jsonl
```

For the first trace-heavy run, use a small optimization split and exactly 25
scored eval questions:

```bash
python experiments/run_humaneval_paper.py \
  --llm_name hf:Qwen/Qwen2.5-Coder-1.5B-Instruct \
  --mode FullConnected \
  --batch_size 1 \
  --num_rounds 3 \
  --paper_sample_times 3 \
  --train_limit 5 \
  --eval_limit 25 \
  --save_graph_checkpoint /kaggle/working/gdesigner_humaneval_graph.pt \
  --result_file /kaggle/working/humaneval_qwen_25_results.json \
  --trace_file /kaggle/working/humaneval_qwen_25_trace.jsonl \
  --output_zip /kaggle/working/humaneval_qwen_25_outputs.zip
```

After this finishes, run additional eval-only batches from the saved graph
without redoing the optimization examples:

```bash
python experiments/run_humaneval_paper.py \
  --llm_name hf:Qwen/Qwen2.5-Coder-1.5B-Instruct \
  --mode FullConnected \
  --batch_size 1 \
  --num_rounds 3 \
  --eval_only \
  --load_graph_checkpoint /kaggle/working/gdesigner_humaneval_graph.pt \
  --eval_start 30 \
  --eval_limit 25 \
  --result_file /kaggle/working/humaneval_qwen_eval_30_54_results.json \
  --trace_file /kaggle/working/humaneval_qwen_eval_30_54_trace.jsonl \
  --output_zip /kaggle/working/humaneval_qwen_eval_30_54_outputs.zip
```

The zip is created by the runner after it writes the final trace event. To show
a clickable download link in Kaggle:

```python
from IPython.display import FileLink, display
display(FileLink("/kaggle/working/humaneval_qwen_25_outputs.zip"))
```

Then export a readable agent trace report:

```bash
python experiments/export_trace_markdown.py \
  --trace_file /kaggle/working/humaneval_qwen_25_trace.jsonl \
  --output_file /kaggle/working/humaneval_qwen_25_trace_report.md \
  --max_chars 6000
```

And re-check the saved result labels against the HumanEval tests:

```bash
python experiments/evaluate_humaneval_results.py \
  --result_file /kaggle/working/humaneval_qwen_25_results.json \
  --output_file /kaggle/working/humaneval_qwen_25_eval_audit.json
```

Required environment variables:

```bash
GDESIGNER_AGENT_TEMPERATURE=1
GDESIGNER_HF_MAX_NEW_TOKENS=768
GDESIGNER_HF_TEMPERATURE=1
GDESIGNER_HF_DEVICE_MAP=auto
GDESIGNER_HF_DTYPE=auto
```

The trace file is JSONL. It contains `spatial_graph`, `llm_call`, `node_output`,
`candidate_evaluated`, `best_candidate_selected`, and `batch_summary` events.
`node_output` records which agents produced each output, which predecessor
agents it received from, and which successor agents it was passed to. The result
JSON stores HumanEval feedback plus `Marked wrong`, `Review required`, and
`Review flag` fields for failed or suspicious evaluations. On Kaggle, put all
outputs under `/kaggle/working` so they appear in the notebook output files and
can be downloaded.
