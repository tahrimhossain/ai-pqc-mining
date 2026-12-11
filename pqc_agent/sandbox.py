"""Disposable Docker workspaces. Only containers explicitly created here are removed."""

import subprocess
import threading
import uuid

LABEL = "org.ai-pqc-mining.sandbox=1"


def docker(*args, timeout=30, input_text=None, check=True):
    return subprocess.run(["docker", *args], input=input_text, text=True,
                          capture_output=True, timeout=timeout, check=check)


class Sandbox:
    def __init__(self, image="bash:5.2", timeout=20, max_output=32000):
        self.image = image
        self.timeout = timeout
        self.max_output = max_output
        self.name = "pqc-agent-" + uuid.uuid4().hex
        self.started = False
        self.lock = threading.Lock()

    def __enter__(self):
        try:
            docker("run", "-d", "--name", self.name, "--label", LABEL,
                   "--network", "none", "--read-only", "--user", "65534:65534",
                   "--cap-drop", "ALL", "--security-opt", "no-new-privileges",
                   "--memory", "512m", "--cpus", "1", "--pids-limit", "64",
                   "--tmpfs", "/tmp:rw,noexec,nosuid,nodev,size=64m,mode=1777",
                   "--workdir", "/tmp", "--pull", "never", self.image,
                   "sleep", "3600")
            self.started = True
        except BaseException:
            # A Docker client timeout can occur after the daemon created the container.
            self.close()
            raise
        return self

    def execute(self, command, input_data=""):
        with self.lock:
            return self._execute(command, input_data)

    def _execute(self, command, input_data):
        if len(command) > 16000:
            raise ValueError("command exceeds limit")
        if len(input_data.encode("utf-8")) > 262144:
            raise ValueError("input data exceeds limit")
        if input_data:
            proc = docker("exec", "-i", self.name, "bash", "-c",
                          "cat > /tmp/evidence.txt", input_text=input_data, check=False)
            if proc.returncode:
                raise RuntimeError("could not write sandbox evidence")
        # Capture output inside the container in a bounded tmpfs file, then truncate
        # before it reaches the host. The timeout kills the process group.
        script = 'ulimit -f 1024; timeout -s KILL "$1" bash --noprofile --norc -c "$2" > /tmp/output 2>&1; r=$?; head -c "$3" /tmp/output; rm -f /tmp/output; exit "$r"'
        try:
            proc = docker("exec", self.name, "bash", "-c", script, "sandbox",
                          str(self.timeout), command, str(self.max_output),
                          timeout=self.timeout + 10, check=False)
            return f"exit_code={proc.returncode}\n{proc.stdout}\n{proc.stderr[:2000]}"
        except subprocess.TimeoutExpired as e:
            # A timed-out exec is not safe to reuse.
            self.close()
            raise TimeoutError("sandbox command timed out; container removed") from e

    def close(self):
        # The name contains a random UUID and is never derived from repository data.
        try:
            proc = docker("rm", "-f", self.name, check=False)
            if proc.returncode and "No such container" not in proc.stderr:
                raise RuntimeError(f"sandbox cleanup failed for {self.name}: {proc.stderr[:500]}")
        finally:
            self.started = False

    def __exit__(self, exc_type, exc, tb):
        self.close()


def list_stopped():
    result = docker("ps", "-a", "--filter", f"label={LABEL}", "--filter", "status=exited",
                    "--format", "{{.ID}}\t{{.Names}}\t{{.Status}}")
    return [line for line in result.stdout.splitlines() if line]


def cleanup_stopped():
    """Remove only stopped containers with our ownership label."""
    removed = []
    for line in list_stopped():
        container_id = line.split("\t", 1)[0]
        if not container_id or any(c not in "0123456789abcdef" for c in container_id):
            raise ValueError("unexpected Docker container ID")
        docker("rm", container_id)
        removed.append(container_id)
    return removed
