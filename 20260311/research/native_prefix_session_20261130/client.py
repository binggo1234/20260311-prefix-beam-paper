"""Incremental Python access to one native session with a global deadline."""
import json
from pathlib import Path
import queue
import subprocess
import threading
import time


class NativePrefixSession:
    def __init__(self, executable, config, output_directory):
        self.started_at = time.monotonic()
        self.deadline = self.started_at + config['total_seconds']
        self.folder = Path(output_directory)
        self.folder.mkdir()
        self.input_path = self.folder / 'input.json'
        self.output_path = self.folder / 'output.json'
        self.input_path.write_text(json.dumps(config))
        self.messages = queue.Queue()
        self.errors = (self.folder / 'stderr.log').open('w')
        self.process = None
        try:
            self.process = subprocess.Popen(
                [str(Path(executable).resolve()), '--serve', str(self.input_path), str(self.output_path)],
                stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self.errors,
                text=True, bufsize=1)
            self.reader = threading.Thread(target=self._receive, daemon=True)
            self.reader.start()
            if self._read() != {'ready': True}:
                raise RuntimeError('native session failed to initialize')
        except Exception:
            self.close()
            raise

    def _receive(self):
        for line in self.process.stdout:
            self.messages.put(line)
        self.messages.put(None)

    def _read(self):
        remaining = self.deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError('native session total deadline reached')
        try:
            line = self.messages.get(timeout=remaining)
        except queue.Empty:
            self.close()
            raise TimeoutError('native session response exceeded total deadline')
        if line is None:
            raise RuntimeError('native session exited; see ' + str(self.folder / 'stderr.log'))
        return json.loads(line)

    def complete(self, prefix):
        if self.process.poll() is not None:
            raise RuntimeError('native session is closed')
        if time.monotonic() >= self.deadline:
            raise TimeoutError('native session total deadline reached')
        self.process.stdin.write(json.dumps({'prefix': prefix}) + '\n')
        self.process.stdin.flush()
        return self._read()

    def close(self):
        if self.process is not None:
            if self.process.stdin is not None and not self.process.stdin.closed:
                self.process.stdin.close()
            try:
                self.process.wait(timeout=2)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait(timeout=2)
            if hasattr(self, 'reader'):
                self.reader.join(timeout=1)
            self.process.stdout.close()
        self.errors.close()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()
