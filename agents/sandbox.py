from contextlib import ExitStack
from csv import writer
from functools import partial
from io import StringIO
import json
import os
from pathlib import Path, PurePosixPath
from shutil import which
import subprocess
from tempfile import TemporaryDirectory, TemporaryFile
from threading import Thread
from typing import Optional
from uuid import uuid4

from .loop import Tool

ROLE_UIDS = {"a": 10001, "b": 10002}
DATASET_NAMES = {"a": "training_samples.jsonl", "b": "validation_samples.jsonl"}
BASH_JOB_DIRECTORY = ".bash-jobs"
_BASH_WAIT_SECONDS = 1
_BASH_PREVIEW_BYTES = 8_192
_BASH_LAUNCHER = """
umask 077 && ulimit -u 32 || exit
log_directory="$1/$2"
mkdir -p -- "$1" && mkdir -- "$log_directory" || exit
exec > "$log_directory/stdout.log" 2> "$log_directory/stderr.log" || exit
write_status() {
    printf '{"status":"%s","exit_code":%s}\\n' "$1" "$2" > "$log_directory/.status.json.tmp" &&
        mv -fT -- "$log_directory/.status.json.tmp" "$log_directory/status.json"
}
write_status running null || exit
bash --noprofile --norc -O globstar -s
exit_code=$?
write_status exited "$exit_code"
exit "$exit_code"
"""
_BASH_PREVIEW = """
set -e
if [ -f "$1/stdout.log" ]; then tail -c "$2" -- "$1/stdout.log"; fi
if [ -f "$1/stderr.log" ]; then tail -c "$2" -- "$1/stderr.log" >&2; fi
"""


# Only the host's publishing process runs with this group.
PUBLISH_GID = 10003
_PUBLISH_MODELS = """
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

sources = [Path(name) for name in json.load(sys.stdin)]
for index, source in enumerate(sources):
    field = f"Candidate [{index}].model_path"
    if not source.is_relative_to("submissions") or source.resolve() != source.absolute():
        print(f"{field} must stay under submissions/ without symbolic links")
        sys.exit()
    if not source.is_file():
        print(f"{field} does not name an existing regular model file")
        sys.exit()

with TemporaryDirectory(dir="/workspace/models") as directory:
    batch = Path(directory) / "batch"
    batch.mkdir()
    for index, source in enumerate(sources):
        model = batch / f"{index}{source.suffix}"
        os.link(source, model)
        model.chmod(0o444)
    published = batch.rename(sys.argv[1])
    published.chmod(0o555)
"""


class DockerSandbox:
    """Run one experiment container with a persistent workspace volume."""

    def __init__(
        self,
        image: str = "signal-sandbox:py313-cpu",
        *,
        training_samples: Optional[Path] = None,
        validation_samples: Optional[Path] = None,
    ) -> None:
        self._image = image
        self._datasets = {"a": training_samples, "b": validation_samples}
        self._docker: tuple[str, ...] = ()
        self._cleanup: Optional[ExitStack] = None
        self.container_name: Optional[str] = None
        self.workspace_volume: Optional[str] = None

    def __enter__(self) -> "DockerSandbox":
        if self._cleanup is not None:
            raise RuntimeError("The Docker sandbox is already running")

        executable = which("docker")
        if executable is None:
            raise RuntimeError("Docker CLI is unavailable")
        socket = Path.home() / ".docker/run/docker.sock"
        if not socket.is_socket():
            raise RuntimeError("Docker Desktop is not running")

        dataset_mounts = self._dataset_mounts()
        run_id = uuid4().hex
        self.container_name = f"signal-sandbox-{run_id}"
        self.workspace_volume = f"signal-workspace-{run_id}"

        with ExitStack() as startup:
            config = startup.enter_context(TemporaryDirectory())
            self._docker = (executable, "--config", config, "--host", f"unix://{socket}")
            startup.callback(self._control, "rm", "--force", self.container_name, check=False)
            self._control(
                "run", "--detach", "--rm", "--init", "--name", self.container_name,
                "--pull=never", "--network=none", "--ipc=none", "--read-only",
                "--cap-drop=ALL", "--cap-add=CHOWN", "--security-opt=no-new-privileges",
                "--cpus=2", "--memory=2g", "--pids-limit=96", "--log-driver=none",
                "--mount", f"type=volume,source={self.workspace_volume},target=/workspace",
                *dataset_mounts,
                "--entrypoint", "sleep", self._image, "infinity",
            )
            setup = ("exec", "--user", "0:0", self.container_name)
            self._control(*setup, "chmod", "0711", "/workspace")
            self._control(*setup, "install", "-d", "-m", "0731", "-g", str(PUBLISH_GID), "/workspace/models")
            for role, uid in ROLE_UIDS.items():
                workspace = f"/workspace/{role}"
                temporary = f"{workspace}/tmp"
                self._control(*setup, "mkdir", "-p", temporary)
                self._control(*setup, "chmod", "0700", workspace, temporary)
                self._control(*setup, "chown", f"{uid}:{uid}", temporary, workspace)
                if self._datasets[role] is not None:
                    dataset = f"{workspace}/{DATASET_NAMES[role]}"
                    try:
                        self._control(
                            "exec", "--user", f"{uid}:{uid}", self.container_name,
                            "test", "-r", dataset,
                        )
                    except RuntimeError as error:
                        raise RuntimeError(f"Agent {role.upper()} cannot read {dataset}") from error
            self._cleanup = startup.pop_all()
        return self

    def __exit__(self, *exception: object) -> None:
        if self._cleanup is not None:
            cleanup, self._cleanup = self._cleanup, None
            cleanup.close()

    def run_file_tool(self, role: str, operation: str, path: str, **arguments: object) -> str:
        """Run trusted file operations as the same user and in the same directory as Bash."""
        if self._cleanup is None or self.container_name is None:
            raise RuntimeError("The Docker sandbox is not running")
        if role not in ROLE_UIDS or operation not in ("read", "write", "edit"):
            raise ValueError("Unknown agent or file operation")
        if not isinstance(path, str) or not path:
            raise ValueError("path must be a nonempty string")
        uid = ROLE_UIDS[role]
        program = Path(__file__).with_name("file_ops.py").read_text(encoding="utf-8")
        return self._control(
            "exec", "--interactive", "--user", f"{uid}:{uid}", "--workdir", f"/workspace/{role}",
            self.container_name, "python", "-I", "-c", program, operation,
            input_text=json.dumps({"path": path, **arguments}),
        )

    def start_bash_job(self, role: str, command: str) -> tuple[str, subprocess.Popen[bytes]]:
        """Start a job that records status and output in the role's workspace."""
        container = self.container_name
        if self._cleanup is None or container is None:
            raise RuntimeError("The Docker sandbox is not running")
        uid = ROLE_UIDS.get(role)
        if uid is None:
            raise ValueError("Bash requires agent a or b")
        if not isinstance(command, str) or not command.strip():
            raise ValueError("Bash command must not be empty")

        job_id = uuid4().hex
        workspace = f"/workspace/{role}"
        with TemporaryFile() as source:
            source.write(command.encode("utf-8"))
            source.seek(0)
            process = subprocess.Popen(
                [
                    *self._docker, "exec", "--interactive", "--user", f"{uid}:{uid}",
                    "--workdir", workspace, "--env", f"HOME={workspace}",
                    "--env", f"TMPDIR={workspace}/tmp", container,
                    "bash", "--noprofile", "--norc", "-c", _BASH_LAUNCHER,
                    "signal-bash", BASH_JOB_DIRECTORY, job_id,
                ],
                stdin=source, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                env={"PATH": os.defpath},
            )
        return job_id, process

    def bash_tool(self, role: str) -> Tool:
        if role not in ROLE_UIDS:
            raise ValueError("Bash requires agent a or b")
        return Tool(
            name="run_bash",
            description=(
                "Run Bash in your private workspace. Use **/*.py for recursive globbing, find for "
                "file paths and grep for content. If the command exits during a brief wait, "
                "status is 'exited' and the response includes exit_code, stdout, and stderr. "
                "If it is still running, status is 'running' and the command continues in the "
                "background. Both responses include job_id, status_path, stdout_path, and stderr_path. "
                "Read status_path for the latest status and the exit code once the job exits. "
                "Output can be truncated in the response. Read stdout_path and stderr_path for the full logs."
            ),
            parameters={
                "type": "object",
                "properties": {"command": {"type": "string", "description": "Bash commands to execute"}},
                "required": ["command"],
                "additionalProperties": False,
            },
            run=partial(self.run_bash, role),
        )

    def run_bash(self, role: str, command: str) -> str:
        job_id, process = self.start_bash_job(role, command)
        log_directory = f"{BASH_JOB_DIRECTORY}/{job_id}"
        result: dict[str, object] = {
            "job_id": job_id,
            "status_path": f"{log_directory}/status.json",
            "stdout_path": f"{log_directory}/stdout.log",
            "stderr_path": f"{log_directory}/stderr.log",
        }
        try:
            stdout, stderr = process.communicate(timeout=_BASH_WAIT_SECONDS)
        except subprocess.TimeoutExpired:
            Thread(target=process.communicate, daemon=True).start()
            result["status"] = "running"
            return json.dumps(result, ensure_ascii=False)

        result.update(status="exited", exit_code=process.returncode)
        uid = ROLE_UIDS[role]
        try:
            preview = subprocess.run(
                [
                    *self._docker, "exec", "--user", f"{uid}:{uid}", str(self.container_name),
                    "timeout", "1", "bash", "--noprofile", "--norc", "-c", _BASH_PREVIEW,
                    "signal-preview", f"/workspace/{role}/{log_directory}", str(_BASH_PREVIEW_BYTES + 1),
                ],
                capture_output=True, timeout=2, env={"PATH": os.defpath},
            )
        except subprocess.TimeoutExpired:
            result["output_error"] = "Timed out reading the output preview"
        else:
            stdout += preview.stdout
            stderr += preview.stderr
            if preview.returncode != 0:
                result["output_error"] = "Could not read the complete output preview"

        result.update(
            stdout=stdout[-_BASH_PREVIEW_BYTES:].decode("utf-8", errors="replace"),
            stderr=stderr[-_BASH_PREVIEW_BYTES:].decode("utf-8", errors="replace"),
            output_truncated=max(len(stdout), len(stderr)) > _BASH_PREVIEW_BYTES,
        )
        return json.dumps(result, ensure_ascii=False)

    def publish_models(self, paths: tuple[PurePosixPath, ...]) -> tuple[PurePosixPath, ...]:
        """Publish A's selected model files in submission order on the shared volume."""
        if self._cleanup is None or self.container_name is None:
            raise RuntimeError("The Docker sandbox is not running")
        batch = PurePosixPath("/workspace/models") / uuid4().hex
        error = self._control(
            "exec", "--interactive", "--user", f"{ROLE_UIDS['a']}:{PUBLISH_GID}",
            "--workdir", "/workspace/a", self.container_name,
            "python", "-I", "-c", _PUBLISH_MODELS, str(batch),
            input_text=json.dumps([str(path) for path in paths]),
        )
        if error:
            raise ValueError(error.strip())
        return tuple(batch / f"{index}{path.suffix}" for index, path in enumerate(paths))

    def _dataset_mounts(self) -> list[str]:
        mounts: list[str] = []
        for role, dataset in self._datasets.items():
            if dataset is None:
                continue
            source = dataset.resolve(strict=True)
            if not source.is_file():
                raise ValueError(f"Dataset for agent {role.upper()} must be a file")
            mount = StringIO()
            writer(mount, lineterminator="\n").writerow(
                ("type=bind", f"source={source}", f"target=/workspace/{role}/{DATASET_NAMES[role]}", "readonly")
            )
            mounts.extend(("--mount", mount.getvalue().removesuffix("\n")))
        return mounts

    def _control(self, *arguments: str, check: bool = True, input_text: Optional[str] = None) -> str:
        try:
            result = subprocess.run(
                [*self._docker, *arguments], capture_output=True, input=input_text, encoding="utf-8",
                timeout=15, env={"PATH": os.defpath},
            )
        except subprocess.TimeoutExpired as error:
            raise RuntimeError("Docker did not respond in time") from error
        if check and result.returncode:
            raise RuntimeError(result.stderr.strip() or "Docker operation failed")
        return result.stdout
