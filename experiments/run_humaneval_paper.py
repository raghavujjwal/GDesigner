import asyncio
import json
import math
import os
import sys
import time
import zipfile
from pathlib import Path
from typing import Dict, List, Tuple, Union, Literal
import argparse
import copy
import random

import torch

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)
sys.stdout.reconfigure(encoding="utf-8")

# Explicit imports register the HumanEval agents/prompts without pulling in optional tool stacks.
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
    parser.add_argument("--train_limit", type=int, default=5,
                        help="Number of HumanEval examples used for graph optimization before eval.")
    parser.add_argument("--eval_limit", type=int, default=25,
                        help="Number of HumanEval examples to score and report after training.")
    parser.add_argument("--eval_start", type=int, default=None,
                        help="Dataset index where eval starts. Defaults to train_limit.")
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
    parser.add_argument("--eval_only", action="store_true",
                        help="Skip graph optimization and run only the eval split.")
    parser.add_argument("--save_graph_checkpoint", type=str, default=None,
                        help="Optional path to save trained graph parameters.")
    parser.add_argument("--load_graph_checkpoint", type=str, default=None,
                        help="Optional path to load graph parameters before eval/train.")
    parser.add_argument("--output_zip", type=str, default=None,
                        help="Optional zip path for bundling output files at the end of the run.")
    parser.add_argument("--zip_extra_files", nargs="*", default=[],
                        help="Additional files or directories to include in --output_zip.")
    args = parser.parse_args()

    if len(args.agent_names) != len(args.agent_nums):
        parser.error("The number of agent names must match the number of agent counts.")
    return args


def _clean_answer(raw_answer) -> str:
    if not isinstance(raw_answer, list):
        raise TypeError(f"Expected a list for the answer, but got {type(raw_answer).__name__}")
    answer = raw_answer[0].strip()
    if answer.startswith("```python"):
        answer = answer[len("```python"):].strip()
    elif answer.startswith("```"):
        answer = answer[len("```"):].strip()
    if answer.endswith("```"):
        answer = answer[:-3].strip()
    return answer


def evaluate_humaneval_answer(task_record: Dict, raw_answer) -> Tuple[str, float, Dict]:
    answer = _clean_answer(raw_answer)
    executor = PyExecutor()
    executor_passed, feedback, state = executor.execute(answer, [task_record["test"]], timeout=100)
    official_passed = executor.evaluate(
        task_record.get("entry_point", ""),
        answer,
        task_record["test"],
        timeout=100,
    ) if task_record.get("entry_point") else bool(executor_passed)
    evaluator_mismatch = bool(executor_passed) != bool(official_passed)
    marked_wrong = not bool(official_passed)
    if evaluator_mismatch:
        review_flag = "EVALUATOR_MISMATCH_REVIEW"
    elif marked_wrong:
        review_flag = "FAILED_HUMANEVAL_TESTS"
    else:
        review_flag = "PASSED"
    evaluation = {
        "executor_passed": bool(executor_passed),
        "official_passed": bool(official_passed),
        "marked_wrong": marked_wrong,
        "review_required": marked_wrong or evaluator_mismatch,
        "review_flag": review_flag,
        "feedback": feedback,
        "test_state": list(state),
    }
    return answer, float(official_passed), evaluation


def save_graph_checkpoint(path: str, graph: Graph, args, train_examples: int) -> None:
    checkpoint_path = Path(path)
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "gcn_state_dict": graph.gcn.state_dict(),
        "mlp_state_dict": graph.mlp.state_dict(),
        "spatial_masks": graph.spatial_masks.detach().cpu(),
        "temporal_masks": graph.temporal_masks.detach().cpu(),
        "metadata": {
            "llm_name": args.llm_name,
            "mode": args.mode,
            "agent_names": args.agent_names,
            "agent_nums": args.agent_nums,
            "decision_method": args.decision_method,
            "num_rounds": args.num_rounds,
            "paper_sample_times": args.paper_sample_times,
            "train_examples": train_examples,
            "saved_at": time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime()),
        },
    }
    torch.save(payload, checkpoint_path)
    print(f"Saved graph checkpoint: {checkpoint_path}")


def load_graph_checkpoint(path: str, graph: Graph) -> Dict:
    checkpoint_path = Path(path)
    payload = torch.load(checkpoint_path, map_location="cpu")
    graph.gcn.load_state_dict(payload["gcn_state_dict"])
    if "mlp_state_dict" in payload:
        graph.mlp.load_state_dict(payload["mlp_state_dict"])
    if "spatial_masks" in payload:
        graph.spatial_masks.data.copy_(payload["spatial_masks"].to(graph.spatial_masks.device))
    if "temporal_masks" in payload:
        graph.temporal_masks.data.copy_(payload["temporal_masks"].to(graph.temporal_masks.device))
    metadata = payload.get("metadata", {})
    print(f"Loaded graph checkpoint: {checkpoint_path}")
    if metadata:
        print("Checkpoint metadata:", json.dumps(metadata, indent=2))
    return metadata


def create_output_zip(zip_path: str, paths: List[str]) -> None:
    target = Path(zip_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    added = []
    seen = set()
    with zipfile.ZipFile(target, "w", compression=zipfile.ZIP_DEFLATED) as bundle:
        for raw_path in paths:
            if not raw_path:
                continue
            path = Path(raw_path)
            if not path.exists():
                continue
            if path.resolve() == target.resolve():
                continue
            candidates = [path] if path.is_file() else [p for p in path.rglob("*") if p.is_file()]
            for file_path in candidates:
                resolved = str(file_path.resolve())
                if resolved in seen:
                    continue
                seen.add(resolved)
                if path.is_dir():
                    arcname = str(Path(path.name) / file_path.relative_to(path))
                else:
                    arcname = file_path.name
                bundle.write(file_path, arcname=arcname)
                added.append(str(file_path))
    print(f"Created output zip: {target}")
    print("Bundled files:")
    for file_path in added:
        print(f"  - {file_path}")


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
    if args.eval_only:
        eval_start = args.eval_start if args.eval_start is not None else 0
        train_dataset = []
    else:
        eval_start = args.eval_start if args.eval_start is not None else args.train_limit
        train_dataset = dataset[:args.train_limit] if args.train_limit > 0 else []
    eval_dataset = dataset[eval_start:eval_start + args.eval_limit] if args.eval_limit > 0 else []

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
        "train_limit": args.train_limit,
        "eval_limit": args.eval_limit,
        "eval_start": eval_start,
        "eval_only": args.eval_only,
        "save_graph_checkpoint": args.save_graph_checkpoint,
        "load_graph_checkpoint": args.load_graph_checkpoint,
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
    loaded_checkpoint_metadata = None
    if args.load_graph_checkpoint:
        loaded_checkpoint_metadata = load_graph_checkpoint(args.load_graph_checkpoint, graph)
    optimizer = torch.optim.Adam(graph.gcn.parameters(), lr=args.lr)

    global_batch_index = 0
    final_accuracy_by_phase = {}
    for phase, phase_dataset in (("train", train_dataset), ("eval", eval_dataset)):
        if not phase_dataset:
            continue
        is_eval = phase == "eval"
        if is_eval:
            graph.gcn.eval()
            print("Start Eval")
        else:
            graph.gcn.train()
            print("Start Train")

        num_batches = math.ceil(len(phase_dataset) / args.batch_size)
        if args.max_batches is not None:
            num_batches = min(num_batches, args.max_batches)

        total_solved, total_executed = (0.0, 0)
        for phase_batch_index in range(num_batches):
            print(f"{phase.title()} batch {phase_batch_index}", 80 * "-")
            start_ts = time.time()
            current_batch = dataloader(phase_dataset, args.batch_size, phase_batch_index)
            if not current_batch:
                break

            data = load_result(result_file)
            loss_terms: List[torch.Tensor] = []
            utilities: List[float] = []

            for item_index, record in enumerate(current_batch):
                task_id = record.get("task_id") or record.get("name") or f"{phase}_{phase_batch_index}_{item_index}"
                dataset_index = dataset.index(record)
                if is_eval:
                    trace_context = {
                        "phase": "eval",
                        "batch_index": global_batch_index,
                        "phase_batch_index": phase_batch_index,
                        "dataset_index": dataset_index,
                        "task_id": task_id,
                        "sample_index": 0,
                    }
                    raw_answer, _ = await _run_graph_sample(graph, record["prompt"], args.num_rounds, trace_context)
                    answer, utility, evaluation = evaluate_humaneval_answer(record, raw_answer)
                    loss_terms.append(torch.tensor(0.0))
                    write_trace({
                        "event": "candidate_evaluated",
                        **trace_context,
                        "answer": answer,
                        "utility": utility,
                        "evaluation": evaluation,
                    })
                else:
                    sampled_runs = await asyncio.gather(*[
                        _run_graph_sample(
                            graph,
                            record["prompt"],
                            args.num_rounds,
                            {
                                "phase": "train",
                                "batch_index": global_batch_index,
                                "phase_batch_index": phase_batch_index,
                                "dataset_index": dataset_index,
                                "task_id": task_id,
                                "sample_index": sample_idx,
                            },
                        )
                        for sample_idx in range(args.paper_sample_times)
                    ])
                    sample_utilities = []
                    sample_losses = []
                    sample_answers = []
                    sample_evaluations = []
                    for sample_idx, (raw_answer, log_prob) in enumerate(sampled_runs):
                        answer, utility, evaluation = evaluate_humaneval_answer(record, raw_answer)
                        sample_answers.append(answer)
                        sample_utilities.append(utility)
                        sample_evaluations.append(evaluation)
                        sample_losses.append(-log_prob * utility)
                        write_trace({
                            "event": "candidate_evaluated",
                            "phase": "train",
                            "batch_index": global_batch_index,
                            "phase_batch_index": phase_batch_index,
                            "dataset_index": dataset_index,
                            "task_id": task_id,
                            "sample_index": sample_idx,
                            "answer": answer,
                            "utility": utility,
                            "evaluation": evaluation,
                            "log_prob": float(log_prob.detach().cpu()) if isinstance(log_prob, torch.Tensor) else float(log_prob),
                        })

                    best_idx = max(range(len(sample_utilities)), key=lambda idx: (sample_utilities[idx], -idx))
                    answer = sample_answers[best_idx]
                    utility = sample_utilities[best_idx]
                    evaluation = sample_evaluations[best_idx]
                    loss_terms.append(torch.mean(torch.stack(sample_losses)))
                    write_trace({
                        "event": "best_candidate_selected",
                        "phase": "train",
                        "batch_index": global_batch_index,
                        "phase_batch_index": phase_batch_index,
                        "dataset_index": dataset_index,
                        "task_id": task_id,
                        "best_sample_index": best_idx,
                        "best_utility": utility,
                        "sample_utilities": sample_utilities,
                    })

                total_solved += utility
                total_executed += 1
                accuracy = total_solved / total_executed
                utilities.append(utility)
                data.append({
                    "Task ID": task_id,
                    "Dataset index": dataset_index,
                    "Entry point": record.get("entry_point"),
                    "Question": record["prompt"],
                    "Tests": record["test"],
                    "Attempt answer": answer,
                    "Solved": bool(utility),
                    "Marked wrong": evaluation["marked_wrong"],
                    "Review required": evaluation["review_required"],
                    "Review flag": evaluation["review_flag"],
                    "Evaluation": evaluation,
                    "Total solved": total_solved,
                    "Total executed": total_executed,
                    "Accuracy": accuracy,
                    "Phase": phase,
                    "Batch index": global_batch_index,
                    "Phase batch index": phase_batch_index,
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
                "batch_index": global_batch_index,
                "phase_batch_index": phase_batch_index,
                "phase": phase,
                "accuracy": accuracy,
                "utilities": utilities,
                "batch_time": time.time() - start_ts,
                "trace_file": str(trace_file),
                "result_file": str(result_file),
            })

            print(f"Cost {Cost.instance().value}")
            print(f"PromptTokens {PromptTokens.instance().value}")
            print(f"CompletionTokens {CompletionTokens.instance().value}")
            global_batch_index += 1

        final_accuracy_by_phase[phase] = total_solved / total_executed if total_executed else None
        if phase == "train" and args.save_graph_checkpoint:
            save_graph_checkpoint(args.save_graph_checkpoint, graph, args, len(train_dataset))

    write_trace({
        "event": "run_complete",
        "result_file": str(result_file),
        "trace_file": str(trace_file),
        "train_examples": len(train_dataset),
        "eval_examples": len(eval_dataset),
        "final_accuracy_by_phase": final_accuracy_by_phase,
        "loaded_checkpoint_metadata": loaded_checkpoint_metadata,
        "saved_graph_checkpoint": args.save_graph_checkpoint,
        "total_cost": Cost.instance().value,
        "prompt_tokens": PromptTokens.instance().value,
        "completion_tokens": CompletionTokens.instance().value,
    })
    if args.output_zip:
        zip_paths = [
            str(result_file),
            str(trace_file),
            args.save_graph_checkpoint,
            args.load_graph_checkpoint,
            *args.zip_extra_files,
        ]
        create_output_zip(args.output_zip, zip_paths)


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
