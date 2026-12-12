"""Reference BF16 starter with chunked prefill and greedy decoding.

Contestants may modify or replace any part of starter/ and start.sh, as long as
the service obeys the OpenAI-compatible HTTP contract and competition rules.
"""

import torch
from transformers import AutoTokenizer

from starter.model import Model

STOP_TOKEN_IDS = (0,)


class Engine:
    def __init__(self, model_path, rank, world_size, device, max_context):
        self.device, self.rank = device, rank
        self.tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True, trust_remote_code=False)
        self.model = Model(model_path, rank, world_size, device, max_context)

    def synchronize(self):
        if torch.device(self.device).type == "cuda":
            torch.cuda.synchronize(self.device)

    def close(self):
        if torch.device(self.device).type == "cuda":
            self.synchronize()
        self.model = None

    def generate(self, prompt, max_new_tokens, stop_token_ids=STOP_TOKEN_IDS):
        self.model.reset()
        tokens = self.tokenizer.encode(prompt, add_special_tokens=False)
        if not tokens or max_new_tokens < 1 or len(tokens) + max_new_tokens > self.model.max_context:
            raise ValueError("Prompt must be non-empty and fit within starter context capacity")
        # Bounded prefill chunks prevent quadratic attention allocation on long prompts.
        for offset in range(0, len(tokens), 256):
            logits = self.model.forward(tokens[offset:offset + 256])
        output = []
        for _ in range(max_new_tokens):
            token = int(logits.argmax().item())
            output.append(token)
            if token in stop_token_ids:
                break
            if len(output) < max_new_tokens:
                logits = self.model.forward([token])
        self.model.reset()
        if self.rank == 0:
            return self.tokenizer.decode(output, skip_special_tokens=True, clean_up_tokenization_spaces=False)
