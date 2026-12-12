"""OpenAI-compatible HTTP server (`GET /health`, `POST /v1/completions`) run directly under torchrun."""

import argparse
from concurrent.futures import Future
from datetime import timedelta
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import importlib
import json
import os
import queue
import secrets
import socket
import threading

import torch
import torch.distributed as dist

MAX_NEW_TOKENS = 32768
MAX_CONTEXT = 65536
MAX_BODY_BYTES = 16 * 1024 * 1024
NCCL_TIMEOUT = timedelta(hours=3)
# Periodic no-op broadcasts keep idle ranks from hitting the NCCL watchdog.
IDLE_HEARTBEAT_SECONDS = 60


def synchronize(engine, device):
    engine.synchronize()
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    dist.barrier()
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def parse_request(body, max_context=MAX_CONTEXT):
    request = json.loads(body)
    if not isinstance(request, dict):
        raise ValueError("Request must be a JSON object")
    prompt = request.get("prompt")
    if not isinstance(prompt, str):
        raise ValueError("Prompt must be a string")
    max_tokens = request.get("max_tokens", min(MAX_NEW_TOKENS, max_context - 1))
    if type(max_tokens) is not int or not 0 < max_tokens < max_context:
        raise ValueError("max_tokens must be an integer between 1 and max_context - 1")
    return prompt, max_tokens


class Server(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self, address, max_context=MAX_CONTEXT, api_key=None):
        self.address_family = socket.getaddrinfo(*address, type=socket.SOCK_STREAM)[0][0]
        super().__init__(address, Handler)
        self.max_context = max_context
        self.api_key = api_key
        self.pending = queue.Queue()
        self.lock = threading.Lock()
        self.active_generations = 0
        self.ready = False


class Handler(BaseHTTPRequestHandler):
    def reply(self, status, value, headers=()):
        payload = json.dumps(value, ensure_ascii=False, allow_nan=False).encode("utf-8")
        try:
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            for name, header_value in headers:
                self.send_header(name, header_value)
            self.end_headers()
            self.wfile.write(payload)
        except (BrokenPipeError, ConnectionResetError):
            # Expected when the grader drops an in-flight request at the deadline.
            pass

    def do_GET(self):
        if self.path != "/health":
            self.send_error(404)
            return
        with self.server.lock:
            ready = self.server.ready
            idle = ready and self.server.active_generations == 0
        self.reply(200 if ready else 503, {"ready": ready},
                   headers=(("X-Worker-Idle", "1" if idle else "0"),))

    def _authorized(self):
        if not self.server.api_key:
            return True
        return secrets.compare_digest(
            self.headers.get("Authorization", "").encode("utf-8"),
            f"Bearer {self.server.api_key}".encode("utf-8"),
        )

    def do_POST(self):
        if self.path != "/v1/completions":
            self.send_error(404)
            return
        if not self._authorized():
            self.send_error(401, explain="Unauthorized")
            return
        try:
            length = int(self.headers["Content-Length"])
            if not 0 <= length <= MAX_BODY_BYTES:
                raise ValueError("Invalid request size")
            prompt, max_tokens = parse_request(self.rfile.read(length), self.server.max_context)
        except (TypeError, ValueError, RecursionError) as error:
            self.send_error(400, explain=str(error))
            return
        future = Future()
        with self.server.lock:
            if not self.server.ready:
                self.send_error(503, explain="Service not ready")
                return
            self.server.active_generations += 1
            self.server.pending.put((prompt, max_tokens, future))
        try:
            text = future.result()
        except ValueError as error:
            self.send_error(400, explain=str(error))
            return
        finally:
            with self.server.lock:
                self.server.active_generations -= 1
        self.reply(200, {"choices": [{"text": text}]})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, help="Fixed original BF16 checkpoint and tokenizer directory")
    parser.add_argument("--host", default="0.0.0.0", help="HTTP bind address (default: 0.0.0.0)")
    parser.add_argument("--port", default=8000, type=int, help="HTTP bind port (default: 8000)")
    parser.add_argument("--engine", default="starter.engine:Engine")
    parser.add_argument("--max-context", default=MAX_CONTEXT, type=int)
    parser.add_argument("--api-key", default=os.environ.get("API_KEY"),
                        help="Optional Bearer API key required on POST /v1/completions (or set API_KEY)")
    args = parser.parse_args()
    if args.max_context < 2:
        raise ValueError("max_context must be at least 2")
    api_key = args.api_key or None

    rank = int(os.environ.get("RANK", "0"))
    world = int(os.environ.get("WORLD_SIZE", "1"))
    local = int(os.environ.get("LOCAL_RANK", "0"))
    use_cuda = torch.cuda.is_available()
    if use_cuda:
        torch.cuda.set_device(local)
        device = torch.device("cuda", local)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    else:
        device = torch.device("cpu")

    server = None
    engine = None
    pg_ready = False
    try:
        if rank == 0:
            server = Server((args.host, args.port), args.max_context, api_key=api_key)
            threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.2}, daemon=True).start()
        dist.init_process_group("nccl" if use_cuda else "gloo", timeout=NCCL_TIMEOUT)
        pg_ready = True
        module, name = args.engine.split(":", 1)
        engine = getattr(importlib.import_module(module), name)(
            model_path=args.model, rank=rank, world_size=world, device=device, max_context=args.max_context)
        synchronize(engine, device)

        if rank == 0:
            with server.lock:
                server.ready = True
            print(f"Serving on {args.host}:{args.port}", flush=True)

        while True:
            future = None
            if rank == 0:
                try:
                    prompt, max_tokens, future = server.pending.get(timeout=IDLE_HEARTBEAT_SECONDS)
                    command = {"op": "generate", "prompt": prompt, "max_tokens": max_tokens}
                except queue.Empty:
                    command = {"op": "noop"}
                message = [command]
            else:
                message = [None]
            dist.broadcast_object_list(message, src=0, device=device)
            command = message[0]
            if command["op"] == "noop":
                continue
            try:
                text = engine.generate(command["prompt"], command["max_tokens"])
            except ValueError as error:
                if rank == 0:
                    future.set_exception(error)
                continue
            synchronize(engine, device)
            if rank == 0:
                future.set_result(text)
    finally:
        if server is not None:
            server.shutdown()
            server.server_close()
        if engine is not None:
            engine.close()
        if pg_ready:
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
