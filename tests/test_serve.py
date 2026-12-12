"""CPU checks of the torchrun-hosted OpenAI-compatible starter server and `./start.sh`."""

from concurrent.futures import ThreadPoolExecutor
import http.client
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from unittest.mock import patch
import urllib.error
import urllib.request

from safetensors.torch import load_file, save_file
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import PreTrainedTokenizerFast

from starter import serve
from starter.engine import Engine
from tests.fixtures import make_checkpoint, make_draft_checkpoint

REPO = Path(__file__).resolve().parents[1]
START_SH = REPO / "start.sh"
# Node proxies would intercept loopback; urllib's no_proxy match misses bracketed IPv6 hosts.
OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


class ControlledEngine:
    """Test engine supporting hold/init-sleep markers to exercise HTTP concurrency and signals."""

    def __init__(self, model_path, rank, world_size, device, max_context):
        self.root = Path(model_path)
        self.rank = rank
        (self.root / f"rank-{rank}.pid").write_text(str(os.getpid()))
        sleep_file = self.root / "init_sleep"
        if sleep_file.exists():
            time.sleep(float(sleep_file.read_text()))

    def synchronize(self):
        pass

    def close(self):
        pass

    def generate(self, prompt, max_new_tokens):
        if not prompt:
            raise ValueError("Empty prompt")
        if prompt == "hold":
            deadline = time.monotonic() + 15
            while not (self.root / "release").exists() and time.monotonic() < deadline:
                time.sleep(0.02)
        if self.rank == 0:
            return f"{prompt.upper()}:{max_new_tokens}"


def free_port():
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


def make_bf16_checkpoint_with_tokenizer(root):
    config = make_checkpoint(root)
    make_draft_checkpoint(root, config)
    for path in Path(root).rglob("*.safetensors"):
        save_file({k: v.bfloat16() for k, v in load_file(path).items()}, path)
    vocab = {"[UNK]": 0, "one": 1, "assistant": 2}
    for i in range(3, 16):
        vocab[f"t{i}"] = i
    tok = Tokenizer(models.WordLevel(vocab, unk_token="[UNK]"))
    tok.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    PreTrainedTokenizerFast(tokenizer_object=tok, unk_token="[UNK]").save_pretrained(root)


def post(port, prompt, max_tokens=8, host="127.0.0.1", api_key=None):
    body = {"model": "IQuest-Q1", "prompt": prompt, "max_tokens": max_tokens}
    headers = {"Content-Type": "application/json"}
    if api_key is not None:
        headers["Authorization"] = f"Bearer {api_key}"
    request = urllib.request.Request(
        f"http://{host}:{port}/v1/completions",
        data=json.dumps(body).encode(),
        headers=headers,
    )
    with OPENER.open(request, timeout=60) as response:
        return response.status, json.loads(response.read())


class ServeTests(unittest.TestCase):
    def launch(self, model_dir, engine, host="127.0.0.1", port=None, max_context=32,
               via_start_sh=False, nproc=2, preexec_fn=None, start_new_session=False,
               api_key=None, extra_env=None):
        port = free_port() if port is None else port
        log_path = Path(model_dir) / f"serve-{port}.log"
        log = log_path.open("w")
        self.addCleanup(log.close)
        if via_start_sh:
            cmd = [str(START_SH)]
        else:
            cmd = [sys.executable, "-m", "torch.distributed.run", "--standalone",
                   f"--nproc_per_node={nproc}", "-m", "starter.serve"]
        cmd += ["--model", str(model_dir), "--host", host, "--port", str(port),
                "--engine", engine, "--max-context", str(max_context)]
        if api_key is not None:
            cmd += ["--api-key", api_key]
        env = {**os.environ, "API_KEY": "", "CUDA_VISIBLE_DEVICES": "", "OMP_NUM_THREADS": "1",
               "NPROC": str(nproc), "PYTHONPATH": str(REPO), **(extra_env or {})}
        proc = subprocess.Popen(cmd, stdout=log, stderr=log, env=env,
                                preexec_fn=preexec_fn, start_new_session=start_new_session)

        def cleanup():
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

        self.addCleanup(cleanup)
        return port, proc, log_path

    def wait_ready(self, host, port, proc, log_path, timeout=60):
        url_host = f"[{host}]" if ":" in host else host
        deadline = time.monotonic() + timeout
        while proc.poll() is None and time.monotonic() < deadline:
            try:
                with OPENER.open(f"http://{url_host}:{port}/health", timeout=2) as response:
                    if response.status == 200:
                        return
            except urllib.error.HTTPError as error:
                error.close()
            except OSError:
                pass
            time.sleep(0.1)
        self.fail(f"Server did not become ready on {host}:{port} (rc={proc.poll()}):\n{log_path.read_text()}")

    def test_default_bind_and_start_script(self):
        self.assertTrue(os.access(START_SH, os.X_OK), "start.sh must be executable")
        self.assertIn("torch.distributed.run", START_SH.read_text())
        bound = []

        class StopAfterBind(Exception):
            pass

        def fake_server(address, max_context, **kwargs):
            bound.append((address, max_context))
            raise StopAfterBind()

        with (patch.object(sys, "argv", ["serve", "--model", "unused"]),
              patch.dict(os.environ, {"RANK": "0", "WORLD_SIZE": "1", "LOCAL_RANK": "0"}),
              patch.object(serve.torch.cuda, "is_available", return_value=False),
              patch.object(serve, "Server", side_effect=fake_server)):
            with self.assertRaises(StopAfterBind):
                serve.main()
        self.assertEqual(bound, [(("0.0.0.0", 8000), 65536)])

    def test_start_sh_two_rank_real_engine_and_mtp_match_single_rank(self):
        root = Path(tempfile.mkdtemp(prefix="serve-real-", dir=os.environ.get("TEST_ARTIFACTS")))
        make_bf16_checkpoint_with_tokenizer(root)
        single = Engine(str(root), 0, 1, "cpu", 32)
        expected = single.generate("one assistant", 6)
        single.close()

        for engine_spec in ("starter.engine:Engine", "starter.mtp_engine:MTPEngine"):
            with self.subTest(engine=engine_spec):
                port, proc, log_path = self.launch(root, engine_spec, via_start_sh=True, nproc=2)
                self.wait_ready("127.0.0.1", port, proc, log_path)
                self.assertEqual(post(port, "one assistant", 6), (200, {"choices": [{"text": expected}]}))
                proc.terminate()
                proc.wait(timeout=30)

    def test_health_idle_validation_and_ipv6(self):
        root = Path(tempfile.mkdtemp(prefix="serve-ctrl-", dir=os.environ.get("TEST_ARTIFACTS")))
        port, proc, log_path = self.launch(root, "tests.test_serve:ControlledEngine", host="::1", nproc=2)
        self.wait_ready("::1", port, proc, log_path)

        with OPENER.open(f"http://[::1]:{port}/health", timeout=2) as response:
            self.assertEqual(response.status, 200)
            self.assertEqual(response.headers.get("X-Worker-Idle"), "1")
        self.assertEqual(post(port, "hello", 8, "[::1]"), (200, {"choices": [{"text": "HELLO:8"}]}))

        # Invalid payload and engine ValueError both return HTTP 400 and keep serving.
        for bad_body in (b'{"prompt": 123}', b'{"prompt": "", "max_tokens": 4}'):
            req = urllib.request.Request(f"http://[::1]:{port}/v1/completions", data=bad_body,
                                         headers={"Content-Type": "application/json"})
            with self.assertRaises(urllib.error.HTTPError) as err:
                OPENER.open(req, timeout=5)
            self.assertEqual(err.exception.code, 400)
            err.exception.close()

        # Dropped in-flight generation reports X-Worker-Idle: 0 until finished, and serializes queued work.
        with ThreadPoolExecutor(2) as clients:
            conn = http.client.HTTPConnection("::1", port, timeout=5)
            conn.request("POST", "/v1/completions",
                         body=json.dumps({"model": "IQuest-Q1", "prompt": "hold", "max_tokens": 8}).encode(),
                         headers={"Content-Type": "application/json"})
            try:
                deadline = time.monotonic() + 5
                while time.monotonic() < deadline:
                    with OPENER.open(f"http://[::1]:{port}/health", timeout=2) as response:
                        if response.headers.get("X-Worker-Idle") == "0":
                            break
                    time.sleep(0.02)
                else:
                    self.fail("X-Worker-Idle never became 0 during in-flight generation")
                conn.close()
                queued = clients.submit(post, port, "next", 4, "[::1]")
                with OPENER.open(f"http://[::1]:{port}/health", timeout=2) as response:
                    self.assertEqual((response.status, response.headers.get("X-Worker-Idle")), (200, "0"))
            finally:
                (root / "release").touch()
            self.assertEqual(queued.result(), (200, {"choices": [{"text": "NEXT:4"}]}))

        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            with OPENER.open(f"http://[::1]:{port}/health", timeout=2) as response:
                if response.headers.get("X-Worker-Idle") == "1":
                    break
            time.sleep(0.02)
        else:
            self.fail("X-Worker-Idle did not return to 1")
        proc.terminate()
        proc.wait(timeout=30)

    def test_api_key_flag_and_env_protect_completions(self):
        for label, launch_kwargs, secret in (
            ("cli", {"api_key": "cli-secret-key"}, "cli-secret-key"),
            ("env", {"extra_env": {"API_KEY": "env-secret-key"}}, "env-secret-key"),
        ):
            with self.subTest(mode=label):
                root = Path(tempfile.mkdtemp(prefix=f"serve-auth-{label}-", dir=os.environ.get("TEST_ARTIFACTS")))
                port, proc, log_path = self.launch(
                    root, "tests.test_serve:ControlledEngine", nproc=1, **launch_kwargs
                )
                self.wait_ready("127.0.0.1", port, proc, log_path)

                for bad_key in (None, "wrong-key", "\xe9"):
                    with self.assertRaises(urllib.error.HTTPError) as err:
                        post(port, "hello", 8, api_key=bad_key)
                    self.assertEqual(err.exception.code, 401)
                    err.exception.close()

                self.assertEqual(post(port, "hello", 8, api_key=secret), (200, {"choices": [{"text": "HELLO:8"}]}))
                proc.terminate()
                proc.wait(timeout=30)

    def test_occupied_port_fails_before_loading_engine(self):
        root = Path(tempfile.mkdtemp(prefix="serve-busy-", dir=os.environ.get("TEST_ARTIFACTS")))
        with socket.socket() as blocker:
            blocker.bind(("127.0.0.1", 0))
            blocker.listen(1)
            port = blocker.getsockname()[1]
            _, proc, log_path = self.launch(root, "tests.test_serve:ControlledEngine", port=port, nproc=2)
            self.assertNotEqual(proc.wait(timeout=30), 0)
        self.assertIn("address already in use", log_path.read_text().lower())
        self.assertFalse((root / "rank-0.pid").exists(), "rank 0 loaded engine despite occupied HTTP port")

    def test_sighup_during_init_and_sigterm_while_serving_stop_all_ranks(self):
        root = Path(tempfile.mkdtemp(prefix="serve-sighup-", dir=os.environ.get("TEST_ARTIFACTS")))
        (root / "init_sleep").write_text("30")
        port, proc, _ = self.launch(
            root, "tests.test_serve:ControlledEngine", nproc=2, start_new_session=True,
            preexec_fn=lambda: signal.signal(signal.SIGHUP, signal.SIG_DFL),
        )
        deadline = time.monotonic() + 20
        while not ((root / "rank-0.pid").exists() and (root / "rank-1.pid").exists()) and time.monotonic() < deadline:
            self.assertIsNone(proc.poll())
            time.sleep(0.05)
        pids = [int((root / f"rank-{r}.pid").read_text()) for r in (0, 1)]
        # During initialization, the port is already claimed: /health returns 503 and a second launch fails fast.
        with self.assertRaises(urllib.error.HTTPError) as health_err:
            OPENER.open(f"http://127.0.0.1:{port}/health", timeout=2)
        self.assertEqual(health_err.exception.code, 503)
        self.assertEqual(health_err.exception.headers.get("X-Worker-Idle"), "0")
        health_err.exception.close()

        root_dup = Path(tempfile.mkdtemp(prefix="serve-overlap-", dir=os.environ.get("TEST_ARTIFACTS")))
        _, dup_proc, dup_log = self.launch(root_dup, "tests.test_serve:ControlledEngine", port=port, nproc=2)
        self.assertNotEqual(dup_proc.wait(timeout=20), 0)
        self.assertIn("address already in use", dup_log.read_text().lower())
        self.assertFalse((root_dup / "rank-0.pid").exists())

        os.killpg(os.getpgid(proc.pid), signal.SIGHUP)
        self.assertNotEqual(proc.wait(timeout=20), 0)
        deadline = time.monotonic() + 5
        for pid in pids:
            while time.monotonic() < deadline:
                try:
                    os.kill(pid, 0)
                except ProcessLookupError:
                    break
                time.sleep(0.02)
            else:
                os.kill(pid, signal.SIGKILL)
                self.fail(f"rank PID {pid} survived SIGHUP during initialization")

        # SIGTERM while serving cleanly stops all ranks with zero surviving worker processes.
        root2 = Path(tempfile.mkdtemp(prefix="serve-term-", dir=os.environ.get("TEST_ARTIFACTS")))
        port2, proc2, log2 = self.launch(root2, "tests.test_serve:ControlledEngine", nproc=2, start_new_session=True)
        self.wait_ready("127.0.0.1", port2, proc2, log2)
        pids2 = [int((root2 / f"rank-{r}.pid").read_text()) for r in (0, 1)]
        self.assertEqual(post(port2, "ok", 8), (200, {"choices": [{"text": "OK:8"}]}))
        os.killpg(os.getpgid(proc2.pid), signal.SIGTERM)
        proc2.wait(timeout=20)
        deadline = time.monotonic() + 5
        for pid in pids2:
            while time.monotonic() < deadline:
                try:
                    os.kill(pid, 0)
                except ProcessLookupError:
                    break
                time.sleep(0.02)
            else:
                os.kill(pid, signal.SIGKILL)
                self.fail(f"rank PID {pid} survived SIGTERM")

    def test_sigterm_during_active_generation_stops_without_sigkill(self):
        root = Path(tempfile.mkdtemp(prefix="serve-busy-term-", dir=os.environ.get("TEST_ARTIFACTS")))
        port, proc, log_path = self.launch(root, "tests.test_serve:ControlledEngine", nproc=2, via_start_sh=True)
        self.wait_ready("127.0.0.1", port, proc, log_path)
        pids = [int((root / f"rank-{r}.pid").read_text()) for r in (0, 1)]
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
        self.addCleanup(conn.close)
        conn.request("POST", "/v1/completions",
                     body=json.dumps({"model": "IQuest-Q1", "prompt": "hold", "max_tokens": 8}).encode(),
                     headers={"Content-Type": "application/json"})
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            with OPENER.open(f"http://127.0.0.1:{port}/health", timeout=2) as response:
                if response.headers.get("X-Worker-Idle") == "0":
                    break
            time.sleep(0.02)
        else:
            self.fail("X-Worker-Idle never became 0 during active generation")
        proc.terminate()
        self.assertNotEqual(proc.wait(timeout=5), 0)
        self.assertNotIn("forcefully exiting via 9", log_path.read_text())
        deadline = time.monotonic() + 5
        for pid in pids:
            while time.monotonic() < deadline:
                try:
                    os.kill(pid, 0)
                except ProcessLookupError:
                    break
                time.sleep(0.02)
            else:
                os.kill(pid, signal.SIGKILL)
                self.fail(f"rank PID {pid} survived SIGTERM during active generation")


if __name__ == "__main__":
    unittest.main()
