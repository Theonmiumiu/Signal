"""Text operations executed by Python inside the agent's container."""

import json
import os
from pathlib import Path
import sys
from tempfile import NamedTemporaryFile


def read(path: Path, offset: int = 1, limit: int = 2000) -> dict:
    for name, value in (("offset", offset), ("limit", limit)):
        if type(value) is not int:
            raise ValueError(f"{name} must be an integer")
        if value < 1:
            raise ValueError(f"{name} must be at least 1")
    lines = []
    max_bytes = 50 * 1024
    remaining = max_bytes
    with path.open(encoding="utf-8", newline="") as file:
        for number, line in enumerate(file, 1):
            if number < offset:
                continue
            size = len(line.encode("utf-8"))
            if len(lines) == limit:
                reason = f"Reached the line limit (limit={limit})."
            elif size > max_bytes:
                reason = f"Line {number} exceeds 50 KiB. Use run_bash to inspect a slice."
                if not lines:
                    raise ValueError(reason)
            elif size > remaining:
                reason = "Adding the next line would exceed the 50 KiB page limit."
            else:
                lines.append(line)
                remaining -= size
                continue
            return {"content": "".join(lines), "next_offset": number, "truncation_reason": reason}
    return {"content": "".join(lines), "next_offset": None}


def write(path: Path, content: str) -> dict:
    if not isinstance(content, str):
        raise ValueError("content must be a string")
    if path.exists() and not os.access(path, os.W_OK):
        raise PermissionError(f"Current agent has no write access to {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, mode="w", encoding="utf-8", delete_on_close=False) as draft:
        draft.write(content)
        draft.close()
        if path.exists():
            os.chmod(draft.name, path.stat().st_mode & 0o777)
        os.replace(draft.name, path)
    return {"written": str(path)}


def edit(path: Path, edits: list[dict]) -> dict:
    if not isinstance(edits, list):
        raise ValueError("edits must be a list")
    if not edits:
        raise ValueError("edits must contain at least one replacement")
    original = path.read_text(encoding="utf-8", newline="")
    changes = []
    for index, item in enumerate(edits):
        if not isinstance(item, dict):
            raise ValueError(f"edits[{index}] must be an object")
        for field in ("oldText", "newText"):
            if field not in item:
                raise ValueError(f"edits[{index}] is missing {field}")
            if not isinstance(item[field], str):
                raise ValueError(f"edits[{index}].{field} must be a string")
        extra = item.keys() - {"oldText", "newText"}
        if extra:
            raise ValueError(f"edits[{index}] has unexpected fields: {', '.join(sorted(extra))}")
        old, new = item["oldText"], item["newText"]
        if not old:
            raise ValueError(f"edits[{index}].oldText must not be empty")
        start = original.find(old)
        if start == -1:
            raise ValueError(f"edits[{index}].oldText not found. Read the current file.")
        if original.find(old, start + 1) != -1:
            raise ValueError(f"edits[{index}].oldText matches multiple locations. Include more context.")
        changes.append((start, start + len(old), index, new))

    parts = []
    cursor = 0
    changes.sort()
    for position, (start, end, index, new) in enumerate(changes):
        if start < cursor:
            previous = changes[position - 1][2]
            raise ValueError(f"edits[{previous}] and edits[{index}] overlap. Merge them into one replacement.")
        parts.extend((original[cursor:start], new))
        cursor = end
    parts.append(original[cursor:])
    return write(path, "".join(parts))


if __name__ == "__main__":
    os.umask(0o077)
    operation = {"read": read, "write": write, "edit": edit}[sys.argv[1]]
    try:
        arguments = json.load(sys.stdin)
        path = Path(arguments.pop("path")).resolve()
        if path.exists() and not path.is_file():
            raise ValueError(f"Expected a regular file: {path}")
        print(json.dumps(operation(path, **arguments), ensure_ascii=False))
    except (KeyError, OSError, TypeError, ValueError) as error:
        print(json.dumps({"error": str(error)}))
