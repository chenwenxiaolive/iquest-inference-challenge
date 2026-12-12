#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# PyTorch torchrun (torch/distributed/elastic/multiprocessing/api.py) overrides SIG_IGN on SIGHUP; preserve nohup.
PYTHONSAFEPATH=1 PYTHONPATH="${ROOT}${PYTHONPATH:+:${PYTHONPATH}}" \
  exec uv run --project "$ROOT" --locked python -c '
import signal, sys
from torch.distributed.run import main
if signal.getsignal(signal.SIGHUP) == signal.SIG_IGN:
    _sig = signal.signal
    signal.signal = lambda s, h: signal.SIG_IGN if s == signal.SIGHUP else _sig(s, h)
sys.exit(main())
' --standalone --nproc_per_node="${NPROC:-8}" -m starter.serve "$@"
