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
from threading import TIMEOUT_MAX
from typing import Optional
from uuid import uuid4

from .bash_jobs import BASH_JOB_DIRECTORY, BashJobs
from .loop import Tool

ROLE_UIDS = {"a": 10001, "b": 10002}
DATASET_NAMES = {"a": "training_samples.jsonl", "b": "validation_samples.jsonl"}


def _validate_ms(name: str, value: int) -> None:
    if type(value) is not int or value < 0:
        raise ValueError(f"{name} must be a nonnegative integer")
    if value > TIMEOUT_MAX * 1000:
        raise ValueError(f"{name} exceeds the system wait limit")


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
        self._jobs = BashJobs()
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
            startup.callback(self._jobs.close)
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

    def start_bash_job(self, role: str, command: str) -> str:
        """Register a live command and return its ID without waiting for completion."""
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
        launcher = Path(__file__).with_name("bash_process.py").read_text(encoding="utf-8")
        with TemporaryFile() as source:
            source.write(command.encode("utf-8"))
            source.seek(0)
            process = subprocess.Popen(
                [
                    *self._docker, "exec", "--interactive", "--user", f"{uid}:{uid}",
                    "--workdir", workspace, "--env", f"HOME={workspace}",
                    "--env", f"TMPDIR={workspace}/tmp", "--env", "PYTHONUNBUFFERED=1", container,
                    "python", "-I", "-c", launcher, f"{BASH_JOB_DIRECTORY}/{job_id}",
                ],
                stdin=source, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                env={"PATH": os.defpath},
            )
        self._jobs.register(role, job_id, process)
        return job_id

    def bash_tool(self, role: str) -> Tool:
        if role not in ROLE_UIDS:
            raise ValueError("Bash requires agent a or b")
        return Tool(
            name="run_bash",
            description=(
                "Start one Bash command in your workspace. Use **/*.py, find or grep for searches. "
                "Wait up to yield_time_ms (default 5000). For background work use 0 and omit '&'. "
                "Jobs finish when Bash exits and its output streams close. Returns job_id, status, "
                "stdout and stderr so far. 'exited' includes exit_code. For 'running', use wait_job "
                "with this ID, not another Bash command to poll. If output_truncated, read the full "
                "logs via stdout_path and stderr_path."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "command": {"type": "string"},
                    "yield_time_ms": {"type": "integer", "minimum": 0, "default": 5000},
                },
                "required": ["command"],
                "additionalProperties": False,
            },
            run=partial(self.run_bash, role),
        )

    def wait_job_tool(self, role: str) -> Tool:
        if role not in ROLE_UIDS:
            raise ValueError("wait_job requires agent a or b")
        return Tool(
            name="wait_job",
            description=(
                "Wait for any listed Bash job to exit, including one already finished. "
                "timeout_ms defaults to 60000. Use 0 for an immediate check. Returns reason "
                "('job_finished' or 'timeout'), elapsed_ms and jobs in input order. Each job "
                "includes status, exit_code (null while running), and only new stdout and stderr. "
                "If output_truncated, use read on stdout_path or stderr_path. A timeout leaves jobs "
                "running. Only include still-running IDs in the next wait."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "job_ids": {
                        "type": "array", "minItems": 1, "uniqueItems": True,
                        "items": {"type": "string", "minLength": 1},
                    },
                    "timeout_ms": {"type": "integer", "minimum": 0, "default": 60000},
                },
                "required": ["job_ids"],
                "additionalProperties": False,
            },
            run=partial(self.wait_job, role),
        )

    def run_bash(self, role: str, command: str, yield_time_ms: int = 5000) -> str:
        _validate_ms("yield_time_ms", yield_time_ms)
        job_id = self.start_bash_job(role, command)
        result = self._jobs.wait(role, [job_id], yield_time_ms)
        return json.dumps(result["jobs"][0], ensure_ascii=False)

    def wait_job(self, role: str, job_ids: list[str], timeout_ms: int = 60000) -> str:
        _validate_ms("timeout_ms", timeout_ms)
        result = self._jobs.wait(role, job_ids, timeout_ms)
        return json.dumps(result, ensure_ascii=False)

    def require_idle(self, role: str) -> None:
        """Reject a handoff while the submitting agent still has work in the sandbox."""
        if self._cleanup is None or self.container_name is None:
            raise RuntimeError("The Docker sandbox is not running")
        uid = ROLE_UIDS[role]
        # A newly launched Docker command may not have a container PID yet.
        job_ids = self._jobs.running_ids(role)
        if job_ids:
            raise ValueError(
                f"Unfinished Bash jobs. Use wait_job with job_ids={json.dumps(job_ids)} "
                "and repeat with the remaining IDs until all jobs finish"
            )

        # Detached children can outlive Bash. Check every thread, even if its leader exited.
        processes = self._control(
            "exec", "--user", "0:0", self.container_name, "ps", "-eL", "-o", "uid=,pid=,state=",
        )
        rows = [line.split() for line in processes.splitlines()]
        if not rows or any(len(row) != 3 or not row[0].isdigit() or not row[1].isdigit() for row in rows):
            raise RuntimeError("Could not verify sandbox processes from ps output")
        pids = {pid for owner, pid, state in rows if owner == str(uid) and state not in ("Z", "X")}
        if pids:
            raise ValueError(
                f"Your processes are still running (PIDs {', '.join(sorted(pids))}). "
                "Inspect them with ps and wait for them to exit or stop unneeded processes"
            )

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
