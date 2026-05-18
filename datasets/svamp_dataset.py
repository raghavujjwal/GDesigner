import csv
import json
import re
from pathlib import Path
from typing import Any, Dict, Iterable, List


def _first_present(item: Dict[str, Any], keys: Iterable[str], default: str = "") -> str:
    for key in keys:
        value = item.get(key)
        if value is not None and str(value).strip() != "":
            return str(value).strip()
    return default


def _load_records(path: str) -> List[Dict[str, Any]]:
    dataset_path = Path(path)
    suffix = dataset_path.suffix.lower()

    if suffix == ".jsonl":
        records = []
        with dataset_path.open("r", encoding="utf-8") as file:
            for line in file:
                line = line.strip()
                if line:
                    records.append(json.loads(line))
        return records

    if suffix == ".csv":
        with dataset_path.open("r", encoding="utf-8", newline="") as file:
            return list(csv.DictReader(file))

    with dataset_path.open("r", encoding="utf-8") as file:
        data = json.load(file)
    if isinstance(data, list):
        return data
    for key in ("data", "records", "examples"):
        if isinstance(data.get(key), list):
            return data[key]
    raise ValueError(f"Unsupported SVAMP JSON structure in {path}")


def load_svamp_dataset(path: str) -> List[Dict[str, str]]:
    list_data_dict = []
    for record in _load_records(path):
        body = _first_present(record, ("Body", "body", "Context", "context"))
        question = _first_present(record, ("Question", "question", "Problem", "problem"))
        task = f"{body} {question}".strip() if body else question
        answer = _first_present(
            record,
            ("Answer", "answer", "target", "Target", "final_answer", "FinalAnswer"),
        ).replace(",", "")
        if not task or not answer:
            continue
        list_data_dict.append(
            {
                "task": task,
                "step": _first_present(record, ("Equation", "equation", "Rationale", "rationale")),
                "answer": answer,
            }
        )
    return list_data_dict


def extract_numeric_answer(text: Any) -> str:
    matches = re.findall(r"-?\d+(?:\.\d+)?", str(text).replace(",", ""))
    return matches[-1] if matches else ""


def numeric_equal(predicted: Any, expected: Any, tolerance: float = 1e-6) -> bool:
    predicted_number = extract_numeric_answer(predicted)
    expected_number = extract_numeric_answer(expected)
    if not predicted_number or not expected_number:
        return False
    return abs(float(predicted_number) - float(expected_number)) <= tolerance
