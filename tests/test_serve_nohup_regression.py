"""Regression checks for ignored SIGHUP (nohup) preservation in start.sh and starter.serve."""

import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import time
import unittest
import urllib.error

from tests.test_serve import OPENER, REPO, START_SH, free_port, post


class NohupServeTests(unittest.TestCase):
    def _wait_ready(self, port, proc, log_path, timeout=60):
        deadline = time.monotonic() + timeout
        while proc.poll() is None and time.monotonic() < deadline:
            try:
                with OPENER.open(f"http://127.0.0.1:{port}/health", timeout=2) as response:
                    if response.status == 200:
                        return
            except urllib.error.HTTPError as error:
                error.close()
            except OSError:
                pass
            time.sleep(0.05)
        self.fail(f"Server did not become ready on 127.0.0.1:{port} (rc={proc.poll()}):\n{log_path.read_text()}")

    def _wait_pids_gone(self, pids, timeout=10):
        deadline = time.monotonic() + timeout
        for pid in pids:
            while time.monotonic() < deadline:
                try:
                    os.kill(pid, 0)
                except ProcessLookupError:
                    break
                time.sleep(0.02)
            else:
                os.kill(pid, signal.SIGKILL)
                self.fail(f"rank PID {pid} survived SIGTERM")

    def _cleanup(self, proc, start_new_session):
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                if start_new_session:
                    try:
                        os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                else:
                    proc.kill()
                proc.wait(timeout=15)

    def test_nohup_start_sh_survives_process_group_sighup(self):
        root = Path(tempfile.mkdtemp(prefix="serve-nohup-startsh-", dir=os.environ.get("TEST_ARTIFACTS")))
        port = free_port()
        log_path = root / "serve.log"
        log = log_path.open("w")
        self.addCleanup(log.close)
        env = {**os.environ, "API_KEY": "", "CUDA_VISIBLE_DEVICES": "", "OMP_NUM_THREADS": "1",
               "NPROC": "2", "PYTHONPATH": str(REPO)}
        proc = subprocess.Popen(
            [str(START_SH), "--model", str(root), "--host", "127.0.0.1", "--port", str(port),
             "--engine", "tests.test_serve:ControlledEngine", "--max-context", "32"],
            stdout=log, stderr=log, env=env, start_new_session=True,
            preexec_fn=lambda: signal.signal(signal.SIGHUP, signal.SIG_IGN),
        )
        self.addCleanup(self._cleanup, proc, True)
        self._wait_ready(port, proc, log_path)
        pids = [int((root / f"rank-{r}.pid").read_text()) for r in (0, 1)]
        self.assertEqual(post(port, "before", 4), (200, {"choices": [{"text": "BEFORE:4"}]}))
        os.killpg(os.getpgid(proc.pid), signal.SIGHUP)
        time.sleep(2.5)
        self.assertIsNone(proc.poll(), f"start.sh exited on ignored SIGHUP (nohup):\n{log_path.read_text()}")
        self.assertEqual(post(port, "after", 4), (200, {"choices": [{"text": "AFTER:4"}]}))
        proc.terminate()
        proc.wait(timeout=20)
        self._wait_pids_gone(pids)

    def test_serve_main_preserves_ignored_sighup(self):
        root = Path(tempfile.mkdtemp(prefix="serve-nohup-direct-", dir=os.environ.get("TEST_ARTIFACTS")))
        port = free_port()
        master_port = free_port()
        log_path = root / "serve.log"
        log = log_path.open("w")
        self.addCleanup(log.close)
        env = {**os.environ, "API_KEY": "", "CUDA_VISIBLE_DEVICES": "", "OMP_NUM_THREADS": "1",
               "PYTHONPATH": str(REPO), "RANK": "0", "WORLD_SIZE": "1", "LOCAL_RANK": "0",
               "MASTER_ADDR": "127.0.0.1", "MASTER_PORT": str(master_port)}
        proc = subprocess.Popen(
            [sys.executable, "-m", "starter.serve", "--model", str(root),
             "--host", "127.0.0.1", "--port", str(port),
             "--engine", "tests.test_serve:ControlledEngine", "--max-context", "32"],
            stdout=log, stderr=log, env=env,
            preexec_fn=lambda: signal.signal(signal.SIGHUP, signal.SIG_IGN),
        )
        self.addCleanup(self._cleanup, proc, False)
        self._wait_ready(port, proc, log_path)
        self.assertEqual(post(port, "before", 4), (200, {"choices": [{"text": "BEFORE:4"}]}))
        proc.send_signal(signal.SIGHUP)
        time.sleep(1.5)
        self.assertIsNone(proc.poll(), f"starter.serve exited on ignored SIGHUP (nohup):\n{log_path.read_text()}")
        self.assertEqual(post(port, "after", 4), (200, {"choices": [{"text": "AFTER:4"}]}))
        proc.terminate()
        self.assertEqual(proc.wait(timeout=20), -signal.SIGTERM)


if __name__ == "__main__":
    unittest.main()
