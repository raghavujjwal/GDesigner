import argparse
import json
from collections import defaultdict
from pathlib import Path


def _short(text, max_chars):
    if text is None:
        return ""
    text = str(text)
    if max_chars <= 0 or len(text) <= max_chars:
        return text
    return text[:max_chars] + "\n\n...[truncated]..."


def _fenced(text, max_chars):
    return "```text\n" + _short(text, max_chars).replace("```", "` ` `") + "\n```"


def _agent_list(items):
    if not items:
        return "`none`"
    rendered = []
    for item in items:
        label = item.get("role") or item.get("agent_name") or "agent"
        node_id = item.get("node_id", "unknown")
        rendered.append(f"`{node_id}` ({label})")
    return ", ".join(rendered)


def parse_args():
    parser = argparse.ArgumentParser(description="Export a GDesigner JSONL trace into readable Markdown.")
    parser.add_argument("--trace_file", required=True)
    parser.add_argument("--output_file", required=True)
    parser.add_argument("--max_chars", type=int, default=0,
                        help="Max chars per prompt/response. 0 means no truncation.")
    return parser.parse_args()


def main():
    args = parse_args()
    trace_path = Path(args.trace_file)
    output_path = Path(args.output_file)
    events = []
    with trace_path.open("r", encoding="utf-8") as file:
        for line in file:
            line = line.strip()
            if line:
                events.append(json.loads(line))

    grouped = defaultdict(list)
    summaries = []
    for event in events:
        if event.get("event") == "batch_summary":
            summaries.append(event)
        if event.get("event") in {
            "spatial_graph",
            "llm_call",
            "node_output",
            "candidate_evaluated",
            "best_candidate_selected",
        }:
            key = (
                event.get("phase", "unknown"),
                event.get("batch_index", "unknown"),
                event.get("task_id", "unknown_task"),
                event.get("sample_index", "summary"),
            )
            grouped[key].append(event)

    lines = [
        "# GDesigner Trace Report",
        "",
        f"- Trace file: `{trace_path}`",
        f"- Total trace events: `{len(events)}`",
        "",
    ]

    if summaries:
        lines.extend(["## Batch Summaries", ""])
        for event in summaries:
            lines.extend([
                f"### {event.get('phase')} batch `{event.get('phase_batch_index', event.get('batch_index'))}`",
                "",
                f"- Accuracy: `{event.get('accuracy')}`",
                f"- Utilities: `{event.get('utilities')}`",
                f"- Batch time: `{event.get('batch_time')}`",
                "",
            ])

    for key in sorted(grouped, key=lambda x: (
        str(x[0]),
        int(x[1]) if str(x[1]).isdigit() else 10**9,
        str(x[2]),
        str(x[3]),
    )):
        phase, batch_index, task_id, sample_index = key
        lines.extend([
            f"## Phase `{phase}` | Batch `{batch_index}` | Task `{task_id}` | Sample `{sample_index}`",
            "",
        ])
        for event in grouped[key]:
            event_name = event.get("event")
            if event_name == "spatial_graph":
                edges = event.get("edges", [])
                lines.extend([
                    f"### Graph Routing | Round `{event.get('round_index')}`",
                    "",
                    f"- Stage: `{event.get('stage')}`",
                    f"- Edges: `{len(edges)}`",
                    "",
                ])
                for edge in edges:
                    lines.append(f"- `{edge.get('from_node')}` -> `{edge.get('to_node')}`")
                lines.append("")
            elif event_name == "llm_call":
                lines.extend([
                    f"### LLM Call | Round `{event.get('round_index')}` | {event.get('role')} ({event.get('agent_name')})",
                    "",
                    f"- Timestamp: `{event.get('timestamp')}`",
                    f"- Node: `{event.get('node_id')}`",
                    f"- Stage: `{event.get('stage')}`",
                    "",
                    "#### System Prompt",
                    _fenced(event.get("system_prompt"), args.max_chars),
                    "",
                    "#### User Prompt",
                    _fenced(event.get("user_prompt"), args.max_chars),
                    "",
                    "#### Visible Model Response",
                    _fenced(event.get("response"), args.max_chars),
                    "",
                ])
            elif event_name == "node_output":
                lines.extend([
                    f"### Agent Output | Round `{event.get('round_index')}` | {event.get('role')} ({event.get('agent_name')})",
                    "",
                    f"- Timestamp: `{event.get('timestamp')}`",
                    f"- Node: `{event.get('node_id')}`",
                    f"- Received from: {_agent_list(event.get('spatial_predecessors'))}",
                    f"- Passed to: {_agent_list(event.get('spatial_successors'))}",
                    "",
                    "#### Output",
                    _fenced("\n\n".join(str(item) for item in event.get("outputs", [])), args.max_chars),
                    "",
                ])
            elif event_name == "candidate_evaluated":
                evaluation = event.get("evaluation") or {}
                lines.extend([
                    "### Candidate Evaluated",
                    "",
                    f"- Timestamp: `{event.get('timestamp')}`",
                    f"- Utility: `{event.get('utility')}`",
                    f"- Marked wrong: `{evaluation.get('marked_wrong')}`",
                    f"- Review flag: `{evaluation.get('review_flag')}`",
                    f"- Executor passed: `{evaluation.get('executor_passed')}`",
                    f"- Official passed: `{evaluation.get('official_passed')}`",
                    "",
                    "#### Candidate Response",
                    _fenced(event.get("response") or event.get("answer"), args.max_chars),
                    "",
                    "#### Evaluation Feedback",
                    _fenced(evaluation.get("feedback"), args.max_chars),
                    "",
                ])
            elif event_name == "best_candidate_selected":
                lines.extend([
                    "### Best Candidate Selected",
                    "",
                    f"- Timestamp: `{event.get('timestamp')}`",
                    f"- Best sample index: `{event.get('best_sample_index')}`",
                    f"- Best utility: `{event.get('best_utility')}`",
                    f"- Sample utilities: `{event.get('sample_utilities')}`",
                    "",
                ])
            elif event_name == "batch_summary":
                lines.extend([
                    "### Batch Summary",
                    "",
                    f"- Timestamp: `{event.get('timestamp')}`",
                    f"- Accuracy: `{event.get('accuracy')}`",
                    f"- Utilities: `{event.get('utilities')}`",
                    f"- Batch time: `{event.get('batch_time')}`",
                    "",
                ])

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("\n".join(lines), encoding="utf-8")
    print(output_path)


if __name__ == "__main__":
    main()
