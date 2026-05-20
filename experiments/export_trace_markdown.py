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
    for event in events:
        if event.get("event") in {"llm_call", "candidate_evaluated", "best_candidate_selected", "batch_summary"}:
            key = (
                event.get("phase", "unknown"),
                event.get("batch_index", "unknown"),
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

    for key in sorted(grouped, key=lambda x: (str(x[0]), int(x[1]) if str(x[1]).isdigit() else 10**9, str(x[2]))):
        phase, batch_index, sample_index = key
        lines.extend([
            f"## Phase `{phase}` | Batch `{batch_index}` | Sample `{sample_index}`",
            "",
        ])
        for event in grouped[key]:
            event_name = event.get("event")
            if event_name == "llm_call":
                lines.extend([
                    f"### LLM Call: {event.get('role')} ({event.get('agent_name')})",
                    "",
                    f"- Timestamp: `{event.get('timestamp')}`",
                    f"- Node: `{event.get('node_id')}`",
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
            elif event_name == "candidate_evaluated":
                lines.extend([
                    "### Candidate Evaluated",
                    "",
                    f"- Timestamp: `{event.get('timestamp')}`",
                    f"- Predicted answer: `{event.get('predicted_answer')}`",
                    f"- True answer: `{event.get('true_answer')}`",
                    f"- Utility: `{event.get('utility')}`",
                    "",
                    "#### Candidate Response",
                    _fenced(event.get("response") or event.get("answer"), args.max_chars),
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
