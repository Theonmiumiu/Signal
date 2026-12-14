from contextlib import ExitStack
from csv import writer
from io import StringIO
import os
from pathlib import Path
from shutil import which
import subprocess
from tempfile import TemporaryDirectory, TemporaryFile
from typing import Optional
from uuid import uuid4

ROLE_UIDS = {"a": 10001, "b": 10002}
DATASET_NAMES = {"a": "training_samples.jsonl", "b": "validation_samples.jsonl"}
BASH_JOB_DIRECTORY = ".bash-jobs"
_BASH_LAUNCHER = """
umask 077 && ulimit -u 32 || exit
log_directory="$1/$2"
mkdir -p -- "$1" && mkdir -- "$log_directory" || exit
exec > "$log_directory/stdout.log" 2> "$log_directory/stderr.log" || exit
exec bash --noprofile --norc -s
"""


class DockerSandbox:
    """Run one experiment container with a persistent workspace volume."""

    def __init__(
        self,
        image: str = "python:3.13-slim",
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

    def start_bash_job(self, role: str, command: str) -> tuple[str, subprocess.Popen[bytes]]:
        """Start a job whose stdout and stderr are saved in the role's workspace."""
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

    def _control(self, *arguments: str, check: bool = True) -> None:
        try:
            result = subprocess.run(
                [*self._docker, *arguments], capture_output=True, text=True,
                timeout=15, env={"PATH": os.defpath},
            )
        except subprocess.TimeoutExpired as error:
            raise RuntimeError("Docker did not respond in time") from error
        if check and result.returncode:
            raise RuntimeError(result.stderr.strip() or "Docker operation failed")
