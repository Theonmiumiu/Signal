from functools import partial

from .loop import Tool
from .sandbox import DockerSandbox


def file_tools(sandbox: DockerSandbox, role: str) -> tuple[Tool, ...]:
    path = {"type": "string", "minLength": 1, "description": "Absolute path or relative to your Bash workspace."}
    read = Tool(
        name="read",
        description=(
            "Read UTF-8 text from a file. offset is the first line (1-based), limit is the number "
            "of lines. Returns complete lines in content, up to 50 KiB. At EOF next_offset is null. "
            "Otherwise truncation_reason explains why reading stopped. Resume with offset=next_offset "
            "or use run_bash if a single line exceeds 50 KiB."
        ),
        parameters={
            "type": "object",
            "properties": {
                "path": path,
                "offset": {"type": "integer", "minimum": 1, "default": 1},
                "limit": {"type": "integer", "minimum": 1, "default": 2000},
            },
            "required": ["path"],
            "additionalProperties": False,
        },
        run=partial(sandbox.run_file_tool, role, "read"),
    )
    write = Tool(
        name="write",
        description="Create or overwrite a UTF-8 file, creating parent directories. Use edit for partial changes.",
        parameters={
            "type": "object",
            "properties": {"path": path, "content": {"type": "string"}},
            "required": ["path", "content"],
            "additionalProperties": False,
        },
        run=partial(sandbox.run_file_tool, role, "write"),
    )
    edit = Tool(
        name="edit",
        description=(
            "Replace text in one UTF-8 file. Each oldText must occur exactly once in the original "
            "file. All edits must be disjoint. If any match fails, the file stays unchanged."
        ),
        parameters={
            "type": "object",
            "properties": {
                "path": path,
                "edits": {
                    "type": "array", "minItems": 1,
                    "items": {
                        "type": "object",
                        "properties": {"oldText": {"type": "string", "minLength": 1}, "newText": {"type": "string"}},
                        "required": ["oldText", "newText"],
                        "additionalProperties": False,
                    },
                },
            },
            "required": ["path", "edits"],
            "additionalProperties": False,
        },
        run=partial(sandbox.run_file_tool, role, "edit"),
    )
    return read, write, edit
