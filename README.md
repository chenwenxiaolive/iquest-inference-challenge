# IQuest-Q1 inference challenge

Build an OpenAI-compatible HTTP inference service for **up to two concurrent
requests on one 8×H200 machine** listening on `0.0.0.0:8000` (`GET /health`
and `POST /v1/completions`), launched via `./start.sh --model <dir>`.

Full rules, fixed parameters, scoring and the three prohibitions live in
[docs/problem-statement.zh-CN.md](docs/problem-statement.zh-CN.md). You may
freely modify or replace `start.sh`, `starter/`, and dependencies.

| Path | Purpose |
| --- | --- |
| `start.sh` | Uniform entrypoint: `./start.sh --model <dir>` listening on `0.0.0.0:8000` (editable) |
| `starter/` | Reference 8×GPU PyTorch implementation (`serve.py`, `engine.py`, `model.py`, `mtp_engine.py`, `mtp.py`) — freely editable or replaceable |
| `docs/problem-statement.zh-CN.md` | Competition rules, fixed parameters, HTTP contract, scoring and submission guide |
| `tests/` | Reference CPU tests for `starter/` |

## Quickstart

```bash
cd iquest-inference-challenge
uv sync --locked
./start.sh --model /path/to/assets/IQuest-Q1
```

Pass `--engine starter.mtp_engine:MTPEngine` to try the reference MTP starter
(requires `mtp/` under `--model`), and pass `--api-key <key>` (or set `API_KEY`)
to require `Authorization: Bearer <key>` on `POST /v1/completions` during live
leaderboard runs. You may also replace `start.sh` and `starter/` with any
OpenAI-compatible HTTP server implementing `GET /health` (HTTP `200`) and
`POST /v1/completions` (`model: "IQuest-Q1"`) listening on `0.0.0.0:8000`.

## Test your service with `curl`

```bash
# Readiness check (expects HTTP 200; optional X-Worker-Idle: 1|0)
curl -i http://127.0.0.1:8000/health

# Single completion check (pre-rendered with the official chat template; add -H 'Authorization: Bearer <key>' if enabled)
curl -X POST http://127.0.0.1:8000/v1/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "IQuest-Q1",
    "prompt": "<|iquest_user|>What is 2 + 2?\n\nPut your final answer as a single integer in \\boxed{}.<|iquest_end|><|iquest_assistant|><think>",
    "max_tokens": 128
  }'
```

## Live leaderboard trigger

Live leaderboard: <https://siflow-changliu.siflow.cn/siflow/changliu/65a3a7ed71/iquest-inference-leaderboard2/v1/8090/>

Once your service listens on `0.0.0.0:8000` (with your assigned `API_KEY`, which is your machine login password), get your service IP from the last line of `cat /etc/hosts` on the GPU machine and pass it when triggering a run:

```bash
cat /etc/hosts   # use the IP on the last line as <your-ip>

curl -X POST https://siflow-changliu.siflow.cn/siflow/changliu/65a3a7ed71/iquest-inference-leaderboard2/v1/8090/runs \
  -H 'Authorization: Bearer <api_key>' \
  -H 'Content-Type: application/json' \
  -d '{"address": "<your-ip>", "port": 8000}'   # 202 {"run": "<id>"}

curl -H 'Authorization: Bearer <api_key>' \
  https://siflow-changliu.siflow.cn/siflow/changliu/65a3a7ed71/iquest-inference-leaderboard2/v1/8090/runs/<id>   # poll until state is "posted" or "invalid"
```

## Reference starter tests

```bash
mkdir -p /path/to/test-artifacts
TEST_ARTIFACTS=/path/to/test-artifacts OMP_NUM_THREADS=1 \
  uv run --locked python -B -m unittest discover -s tests -v
```

The reference starter's model algebra and checkpoint layout are adapted from
OpenRT; see [NOTICE](NOTICE) for attribution. Model and dataset licenses are
separate from this repository's Apache-2.0 code license.
