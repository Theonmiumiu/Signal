import codecs
from dataclasses import dataclass, field
import subprocess
from threading import Condition, Thread
from time import monotonic
from typing import Optional

from .bash_process import output_chunks

BASH_JOB_DIRECTORY = ".bash-jobs"
_PREVIEW_BYTES = 8192


@dataclass
class BashJob:
    job_id: str
    process: subprocess.Popen
    exit_code: Optional[int] = None
    stdout: bytearray = field(default_factory=bytearray)
    stderr: bytearray = field(default_factory=bytearray)
    truncated: bool = False
    output_error: Optional[str] = None

    def collect(self, changed: Condition) -> None:
        error = None
        with self.process:
            try:
                for name, data in output_chunks(self.process):
                    with changed:
                        self._append(name, data)
            except (OSError, ValueError) as exc:
                error = str(exc)
                self.process.kill()
        with changed:
            self.output_error = error
            self.exit_code = self.process.returncode
            changed.notify_all()

    def _append(self, name: str, data: bytes) -> None:
        buffer = self.stdout if name == "stdout" else self.stderr
        buffer.extend(data)
        if len(buffer) > _PREVIEW_BYTES:
            del buffer[:-_PREVIEW_BYTES]
            self.truncated = True

    def snapshot(self) -> dict:
        finished = self.exit_code is not None
        directory = f"{BASH_JOB_DIRECTORY}/{self.job_id}"
        result = {
            "job_id": self.job_id,
            "status": "exited" if finished else "running",
            "exit_code": self.exit_code,
            "status_path": f"{directory}/status.json",
            "stdout_path": f"{directory}/stdout.log",
            "stderr_path": f"{directory}/stderr.log",
            "output_truncated": self.truncated,
        }
        if self.output_error is not None:
            result["output_error"] = self.output_error
        for name, buffer in (("stdout", self.stdout), ("stderr", self.stderr)):
            # Keep an incomplete UTF-8 character for the next snapshot.
            result[name], consumed = codecs.utf_8_decode(buffer, "replace", finished)
            del buffer[:consumed]
        self.truncated = False
        return result


class BashJobs:
    """One sandbox's jobs, keyed by owner and ID. Only tool calls consume output."""

    def __init__(self) -> None:
        self._jobs: dict[tuple[str, str], BashJob] = {}
        self._changed = Condition()

    def register(self, role: str, job_id: str, process: subprocess.Popen) -> None:
        job = BashJob(job_id, process)
        with self._changed:
            self._jobs[role, job_id] = job
        Thread(target=job.collect, args=(self._changed,), daemon=True).start()

    def running_ids(self, role: str) -> list[str]:
        """List unfinished jobs without consuming their output."""
        with self._changed:
            return [
                job.job_id for (owner, _), job in self._jobs.items()
                if owner == role and job.exit_code is None
            ]

    def wait(self, role: str, job_ids: list[str], timeout_ms: int) -> dict:
        if not isinstance(job_ids, list) or not job_ids:
            raise ValueError("job_ids must be a nonempty list")
        if any(not isinstance(key, str) or not key for key in job_ids):
            raise ValueError("Each job ID must be a nonempty string")
        if len(set(job_ids)) != len(job_ids):
            raise ValueError("job_ids contains duplicate IDs")
        with self._changed:
            jobs = []
            for key in job_ids:
                job = self._jobs.get((role, key))
                if job is None:
                    raise ValueError(f"Unknown job ID for this agent: {key}")
                jobs.append(job)
            start = monotonic()
            finished = self._changed.wait_for(
                lambda: any(job.exit_code is not None for job in jobs),
                timeout=timeout_ms / 1000,
            )
            return {
                "reason": "job_finished" if finished else "timeout",
                "elapsed_ms": round((monotonic() - start) * 1000),
                "jobs": [job.snapshot() for job in jobs],
            }

    def close(self) -> None:
        """Reap any remaining Docker clients after container shutdown."""
        with self._changed:
            for job in self._jobs.values():
                if job.exit_code is None:
                    job.process.kill()
            self._changed.wait_for(
                lambda: all(job.exit_code is not None for job in self._jobs.values()), timeout=1,
            )
            self._jobs.clear()
