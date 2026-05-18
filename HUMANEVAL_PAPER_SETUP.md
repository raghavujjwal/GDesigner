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

Required environment variables:

```bash
GDESIGNER_AGENT_TEMPERATURE=1
GDESIGNER_HF_MAX_NEW_TOKENS=768
GDESIGNER_HF_TEMPERATURE=1
GDESIGNER_HF_DEVICE_MAP=auto
GDESIGNER_HF_DTYPE=auto
```

The trace file is JSONL. It contains `llm_call`, `node_output`, `candidate_evaluated`,
`best_candidate_selected`, and `batch_summary` events. On Kaggle, put it under
`/kaggle/working/...jsonl` so it appears in the notebook output files and can be
downloaded.
