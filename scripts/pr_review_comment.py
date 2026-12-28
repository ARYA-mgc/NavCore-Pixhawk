"""NavCore PR Review Bot comment generator from CI lint, mypy, and pytest logs."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
from pathlib import Path
import re


def parse_pytest(report_path: str) -> dict:
    result = {"passed": 0, "failed": 0, "errors": 0, "skipped": 0, "total": 0, "status": "PASS"}
    path = Path(report_path)
    if not path.exists() or path.stat().st_size == 0:
        result["status"] = "UNKNOWN"
        return result
    content = path.read_text(encoding="utf-8", errors="replace")
    m = re.search(r"=+\s*(.*?)\s*=+\s*$", content, re.MULTILINE)
    if m:
        s = m.group(1)
        for key in ("passed", "failed", "error", "skipped"):
            km = re.search(rf"(\d+)\s+{key}", s)
            if km:
                out_k = "errors" if key == "error" else key
                result[out_k] = int(km.group(1))
    result["total"] = result["passed"] + result["failed"] + result["errors"] + result["skipped"]
    if result["failed"] > 0 or result["errors"] > 0:
        result["status"] = "FAIL"
    return result


def main() -> None:
    p = argparse.ArgumentParser(description="Generate CI review summary")
    p.add_argument("--pytest-report", required=True)
    p.add_argument("--output", default="review_comment.md")
    args = p.parse_args()
    py_res = parse_pytest(args.pytest_report)
    ts = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    body = (
        f"## NavCore CI Summary ({ts})\n\n"
        f"- PyTest status: **{py_res['status']}** "
        f"({py_res['passed']} passed, {py_res['failed']} failed, {py_res['errors']} errors)\n"
    )
    Path(args.output).write_text(body, encoding="utf-8")


if __name__ == "__main__":
    main()
