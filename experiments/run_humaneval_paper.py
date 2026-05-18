import asyncio
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import List, Union, Literal
import argparse
import copy
import random

import torch

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)
sys.stdout.reconfigure(encoding="utf-8")

# Explicit imports register the HumanEval agents/prompts without pulling in optional tool stacks.
import GDesigner.llm.gpt_chat  # noqa: F401
import GDesigner.llm.hf_chat  # noqa: F401
import GDesigner.prompt.humaneval_prompt_set  # noqa: F401
import GDesigner.agents.code_writing  # noqa: F401
import GDesigner.agents.final_decision  # noqa: F401

from GDesigner.graph.graph import Graph
from GDesigner.tools.coding.python_executor import PyExecutor
from GDesigner.utils.const import GDesigner_ROOT
from GDesigner.utils.globals import CompletionTokens, Cost, PromptTokens, Time
from GDesigner.utils.trace_logger import write_trace


def read_jsonl(path: str) -> list:
    with open(path, "r", encoding="utf-8") as file:
        return [json.loads(line) for line in file if line.strip()]


def load_result(result_file: Path):
    if not result_file.exists():
        with open(result_file, "w", encoding="utf-8") as file:
            json.dump([], file)

    with open(result_file, "r", encoding="utf-8") as file:
        return json.load(file)


def dataloader(data_list, batch_size, i_batch):
    return data_list[i_batch * batch_size:i_batch * batch_size + batch_size]


def parse_args():
    parser = argparse.ArgumentParser(
        description="HumanEval runner aligned to the G-Designer paper setup."
    )
    parser.add_argument("--dataset_json", type=str, default="datasets/humaneval/humaneval-py.jsonl")
    parser.add_argument("--result_file", type=str, default=None)
    parser.add_argument("--trace_file", type=str, default=None,
                        help="Optional JSONL file for full model/agent traces.")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--max_batches", type=int, default=None)
    parser.add_argument("--llm_name", type=str, default="hf:Qwen/Qwen2.5-Coder-1.5B-Instruct")
    parser.add_argument("--mode", type=str, default="FullConnected",
                        choices=["DirectAnswer", "FullConnected", "Random", "Chain", "Debate", "Layered", "Star"])
    parser.add_argument("--lr", type=float, default=0.1)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--num_rounds", type=int, default=3,
                        help="Paper setting uses K=3 rounds.")
    parser.add_argument("--num_iterations", type=int, default=10,
                        help="With batch_size=4, 10 batches gives B'=40 training queries.")
    parser.add_argument("--paper_sample_times", type=int, default=10,
                        help="Paper setting uses M=10 graph samples during optimization.")
    parser.add_argument("--agent_names", nargs="+", type=str, default=["CodeWriting"])
    parser.add_argument("--agent_nums", nargs="+", type=int, default=[5],
                        help="Paper protocol uses five agents; this runner substitutes Qwen by default.")
    parser.add_argument("--decision_method", type=str, default="FinalWriteCode")
    parser.add_argument("--optimized_spatial", action="store_true", default=True)
    parser.add_argument("--optimized_temporal", action="store_true", default=False)
    parser.add_argument("--eval_after_train", action="store_true", default=True)
    args = parser.parse_args()

    if len(args.agent_names) != len(args.agent_nums):
        parser.error("The number of agent names must match the number of agent counts.")
    return args


def _single_answer_and_utility(task_record, raw_answer):
    if not isinstance(raw_answer, list):
        raise TypeError(f"Expected a list for the answer, but got {type(raw_answer).__name__}")
    answer = raw_answer[0].lstrip("```python\n").rstrip("\n```")
    is_solved, _, _ = PyExecutor().execute(answer, [task_record["test"]], timeout=100)
    return answer, float(is_solved)


async def _run_graph_sample(graph, task: str, num_rounds: int, trace_context: dict = None):
    realized_graph = copy.deepcopy(graph)
    realized_graph.gcn = graph.gcn
    realized_graph.mlp = graph.mlp
    realized_graph.trace_context = trace_context or {}
    for node in realized_graph.nodes.values():
        node.trace_context_provider = lambda graph=realized_graph: graph.trace_context
    realized_graph.decision_node.trace_context_provider = lambda graph=realized_graph: graph.trace_context
    return await realized_graph.arun({"task": task}, num_rounds)


async def main():
    args = parse_args()

    # Paper detail: temperature 1 for multi-agent methods.
    os.environ.setdefault("GDESIGNER_AGENT_TEMPERATURE", "1")
    if args.trace_file:
        os.environ["GDESIGNER_TRACE_FILE"] = args.trace_file
        Path(args.trace_file).parent.mkdir(parents=True, exist_ok=True)

    dataset = read_jsonl(args.dataset_json)
    if args.limit is not None:
        dataset = dataset[:args.limit]

    current_time = Time.instance().value or time.strftime("%Y-%m-%d-%H-%M-%S", time.localtime())
    Time.instance().value = current_time

    if args.result_file:
        result_file = Path(args.result_file)
        result_file.parent.mkdir(parents=True, exist_ok=True)
    else:
        result_dir = Path(f"{GDesigner_ROOT}/result/humaneval_paper")
        result_dir.mkdir(parents=True, exist_ok=True)
        safe_llm_name = args.llm_name.replace("/", "_").replace(":", "_")
        result_file = result_dir / f"{safe_llm_name}_{current_time}.json"

    if args.trace_file is None:
        trace_file = result_file.with_suffix(".trace.jsonl")
        os.environ["GDESIGNER_TRACE_FILE"] = str(trace_file)
    else:
        trace_file = Path(args.trace_file)
    if trace_file.exists():
        trace_file.unlink()

    write_trace({
        "event": "run_start",
        "runner": "run_humaneval_paper",
        "dataset_json": args.dataset_json,
        "result_file": str(result_file),
        "trace_file": str(trace_file),
        "llm_name": args.llm_name,
        "mode": args.mode,
        "batch_size": args.batch_size,
        "num_rounds": args.num_rounds,
        "num_iterations": args.num_iterations,
        "paper_sample_times": args.paper_sample_times,
        "agent_names": args.agent_names,
        "agent_nums": args.agent_nums,
        "decision_method": args.decision_method,
    })

    agent_names = [name for name, num in zip(args.agent_names, args.agent_nums) for _ in range(num)]
    kwargs = get_kwargs(args.mode, len(agent_names))
    graph = Graph(
        domain="humaneval",
        llm_name=args.llm_name,
        agent_names=agent_names,
        decision_method=args.decision_method,
        optimized_spatial=args.optimized_spatial,
        optimized_temporal=args.optimized_temporal,
        **kwargs,
    )
    graph.gcn.train()
    optimizer = torch.optim.Adam(graph.gcn.parameters(), lr=args.lr)

    num_batches = math.ceil(len(dataset) / args.batch_size)
    if args.max_batches is not None:
        num_batches = min(num_batches, args.max_batches)

    total_solved, total_executed = (0, 0)
    is_eval = False

    for i_batch in range(num_batches):
        print(f"Batch {i_batch}", 80 * "-")
        start_ts = time.time()
        current_batch = dataloader(dataset, args.batch_size, i_batch)
        if not current_batch:
            break

        data = load_result(result_file)
        loss_terms: List[torch.Tensor] = []
        utilities: List[float] = []

        for record in current_batch:
            if is_eval:
                trace_context = {
                    "phase": "eval",
                    "batch_index": i_batch,
                    "task_id": record.get("task_id"),
                    "sample_index": 0,
                }
                raw_answer, _ = await _run_graph_sample(graph, record["prompt"], args.num_rounds, trace_context)
                answer, utility = _single_answer_and_utility(record, raw_answer)
                loss_terms.append(torch.tensor(0.0))
                write_trace({
                    "event": "candidate_evaluated",
                    **trace_context,
                    "answer": answer,
                    "utility": utility,
                })
            else:
                sampled_runs = await asyncio.gather(*[
                    _run_graph_sample(
                        graph,
                        record["prompt"],
                        args.num_rounds,
                        {
                            "phase": "train",
                            "batch_index": i_batch,
                            "task_id": record.get("task_id"),
                            "sample_index": sample_idx,
                        },
                    )
                    for sample_idx in range(args.paper_sample_times)
                ])
                sample_utilities = []
                sample_losses = []
                sample_answers = []
                for sample_idx, (raw_answer, log_prob) in enumerate(sampled_runs):
                    answer, utility = _single_answer_and_utility(record, raw_answer)
                    sample_answers.append(answer)
                    sample_utilities.append(utility)
                    sample_losses.append(-log_prob * utility)
                    write_trace({
                        "event": "candidate_evaluated",
                        "phase": "train",
                        "batch_index": i_batch,
                        "task_id": record.get("task_id"),
                        "sample_index": sample_idx,
                        "answer": answer,
                        "utility": utility,
                        "log_prob": float(log_prob.detach().cpu()) if isinstance(log_prob, torch.Tensor) else float(log_prob),
                    })

                best_idx = max(range(len(sample_utilities)), key=lambda idx: (sample_utilities[idx], -idx))
                answer = sample_answers[best_idx]
                utility = sample_utilities[best_idx]
                loss_terms.append(torch.mean(torch.stack(sample_losses)))
                write_trace({
                    "event": "best_candidate_selected",
                    "phase": "train",
                    "batch_index": i_batch,
                    "task_id": record.get("task_id"),
                    "best_sample_index": best_idx,
                    "best_utility": utility,
                    "sample_utilities": sample_utilities,
                })

            total_solved += utility
            total_executed += 1
            accuracy = total_solved / total_executed
            utilities.append(utility)
            data.append({
                "Question": record["prompt"],
                "Tests": record["test"],
                "Attempt answer": answer,
                "Solved": bool(utility),
                "Total solved": total_solved,
                "Total executed": total_executed,
                "Accuracy": accuracy,
                "Phase": "eval" if is_eval else "train",
            })

        with open(result_file, "w", encoding="utf-8") as file:
            json.dump(data, file, indent=4)

        if not is_eval and loss_terms:
            total_loss = torch.mean(torch.stack(loss_terms))
            optimizer.zero_grad()
            total_loss.backward()
            optimizer.step()
            print("loss:", total_loss.item())
        else:
            total_loss = torch.tensor(0.0)

        print(f"Batch time {time.time() - start_ts:.3f}")
        print(f"Accuracy: {accuracy}")
        print("utilities:", utilities)
        write_trace({
            "event": "batch_summary",
            "batch_index": i_batch,
            "phase": "eval" if is_eval else "train",
            "accuracy": accuracy,
            "utilities": utilities,
            "batch_time": time.time() - start_ts,
            "trace_file": str(trace_file),
            "result_file": str(result_file),
        })

        if args.eval_after_train and not is_eval and i_batch + 1 == args.num_iterations:
            is_eval = True
            total_solved = 0
            total_executed = 0
            graph.gcn.eval()
            print("Start Eval")

        print(f"Cost {Cost.instance().value}")
        print(f"PromptTokens {PromptTokens.instance().value}")
        print(f"CompletionTokens {CompletionTokens.instance().value}")

    write_trace({
        "event": "run_complete",
        "result_file": str(result_file),
        "trace_file": str(trace_file),
        "total_cost": Cost.instance().value,
        "prompt_tokens": PromptTokens.instance().value,
        "completion_tokens": CompletionTokens.instance().value,
    })


def get_kwargs(mode: Union[Literal["DirectAnswer"], Literal["FullConnected"], Literal["Random"],
                           Literal["Chain"], Literal["Debate"], Literal["Layered"], Literal["Star"]],
               N: int):
    initial_spatial_probability: float = 0.5
    fixed_spatial_masks: List[List[int]] = None
    initial_temporal_probability: float = 0.5
    fixed_temporal_masks: List[List[int]] = None
    node_kwargs = None

    def generate_layered_graph(N, layer_num=2):
        adj_matrix = [[0 for _ in range(N)] for _ in range(N)]
        base_size = N // layer_num
        remainder = N % layer_num
        layers = []
        for i in range(layer_num):
            size = base_size + (1 if i < remainder else 0)
            layers.extend([i] * size)
        random.shuffle(layers)
        for i in range(N):
            current_layer = layers[i]
            for j in range(N):
                if layers[j] == current_layer + 1:
                    adj_matrix[i][j] = 1
        return adj_matrix

    def generate_star_graph(n):
        matrix = [[0] * n for _ in range(n)]
        for i in range(0, n):
            for j in range(i + 1, n):
                matrix[i][j] = 1
        return matrix

    if mode == "DirectAnswer":
        fixed_spatial_masks = [[0]]
        fixed_temporal_masks = [[0]]
        node_kwargs = [{"role": "Programming Expert"}]
    elif mode == "FullConnected":
        fixed_spatial_masks = [[1 if i != j else 0 for i in range(N)] for j in range(N)]
        fixed_temporal_masks = [[0 for _ in range(N)] for _ in range(N)]
    elif mode == "Random":
        fixed_spatial_masks = [[random.randint(0, 1) if i != j else 0 for i in range(N)] for j in range(N)]
        fixed_temporal_masks = [[0 for _ in range(N)] for _ in range(N)]
    elif mode == "Chain":
        fixed_spatial_masks = [[1 if i == j + 1 else 0 for i in range(N)] for j in range(N)]
        fixed_temporal_masks = [[0 for _ in range(N)] for _ in range(N)]
    elif mode == "Debate":
        fixed_spatial_masks = [[0 for i in range(N)] for j in range(N)]
        fixed_temporal_masks = [[0 for _ in range(N)] for _ in range(N)]
    elif mode == "Layered":
        fixed_spatial_masks = generate_layered_graph(N)
        fixed_temporal_masks = [[0 for _ in range(N)] for _ in range(N)]
    elif mode == "Star":
        fixed_spatial_masks = generate_star_graph(N)
        fixed_temporal_masks = [[0 for _ in range(N)] for _ in range(N)]

    return {
        "initial_spatial_probability": initial_spatial_probability,
        "fixed_spatial_masks": fixed_spatial_masks,
        "initial_temporal_probability": initial_temporal_probability,
        "fixed_temporal_masks": fixed_temporal_masks,
        "node_kwargs": node_kwargs,
    }


if __name__ == "__main__":
    asyncio.run(main())
