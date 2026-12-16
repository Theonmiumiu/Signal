"""Drain both pipes on the host and forward Bash output inside Docker."""

import json
import os
from pathlib import Path
import selectors
import subprocess
import sys


def output_chunks(process: subprocess.Popen):
    """Drain both streams concurrently, including the last bytes before exit."""
    with selectors.DefaultSelector() as pipes:
        pipes.register(process.stdout, selectors.EVENT_READ, "stdout")
        pipes.register(process.stderr, selectors.EVENT_READ, "stderr")
        while pipes.get_map():
            for key, _ in pipes.select():
                data = key.fileobj.read1(65536)
                if data:
                    yield key.data, data
                else:
                    pipes.unregister(key.fileobj)


def launch(directory: Path) -> int:
    """Run in the container under the agent's UID, with the command on stdin."""
    import resource

    os.umask(0o077)
    resource.setrlimit(resource.RLIMIT_NPROC, (32, 32))
    directory.mkdir(parents=True)

    def write_status(status, exit_code):
        draft = directory / ".status.json.tmp"
        draft.write_text(json.dumps({"status": status, "exit_code": exit_code}))
        draft.replace(directory / "status.json")

    write_status("running", None)
    with (directory / "stdout.log").open("wb", buffering=0) as stdout, \
            (directory / "stderr.log").open("wb", buffering=0) as stderr:
        streams = {"stdout": (stdout, sys.stdout.buffer), "stderr": (stderr, sys.stderr.buffer)}
        with subprocess.Popen(
            ["bash", "--noprofile", "--norc", "-O", "globstar", "-s"],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        ) as process:
            for name, data in output_chunks(process):
                log, pipe = streams[name]
                log.write(data)
                pipe.write(data)
                pipe.flush()
    code = process.returncode
    if code < 0:
        code = 128 - code  # Shell convention for signals.
    write_status("exited", code)
    return code


if __name__ == "__main__":
    sys.exit(launch(Path(sys.argv[1])))
