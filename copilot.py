"""Root entrypoint for harness ClassSystem (--class) and JSON-lines stdio (Docker/--cmd)."""

import json
import sys
import traceback

from src.interview.engine import AIInterviewerCopilot
from src.llm.client import LlamaCppClient


METHODS = ("start", "suggest", "asked", "record", "notes", "report", "rank")


def main() -> None:
    """Serve the 7 harness methods over line-delimited JSON on stdin/stdout."""
    copilot = AIInterviewerCopilot(llm_client=LlamaCppClient.from_env())
    for raw in sys.stdin.buffer:
        if not raw.strip():
            continue
        try:
            request = json.loads(raw.decode("utf-8"))
            method = request.get("method")
            if method not in METHODS:
                raise ValueError(f"unknown method {method!r}")
            params = request.get("params") or {}
            result = getattr(copilot, method)(**params)
            reply = {"result": {} if result is None else result}
        except Exception as exc:
            traceback.print_exc(file=sys.stderr)
            reply = {"error": {"message": f"{type(exc).__name__}: {exc}"}}
        sys.stdout.buffer.write(json.dumps(reply, ensure_ascii=True).encode("ascii") + b"\n")
        sys.stdout.buffer.flush()


if __name__ == "__main__":
    main()
