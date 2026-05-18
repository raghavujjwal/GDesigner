import json
import os
import threading
import time
from pathlib import Path
from typing import Any, Dict, Optional


_lock = threading.Lock()


def _json_default(value: Any):
    try:
        return str(value)
    except Exception:
        return "<unserializable>"


def get_trace_path() -> Optional[Path]:
    trace_file = os.getenv("GDESIGNER_TRACE_FILE", "").strip()
    if not trace_file:
        return None
    return Path(trace_file)


def trace_enabled() -> bool:
    return get_trace_path() is not None


def write_trace(event: Dict[str, Any]) -> None:
    trace_path = get_trace_path()
    if trace_path is None:
        return

    event = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime()),
        **event,
    }
    trace_path.parent.mkdir(parents=True, exist_ok=True)
    with _lock:
        with trace_path.open("a", encoding="utf-8") as file:
            file.write(json.dumps(event, ensure_ascii=False, default=_json_default) + "\n")
