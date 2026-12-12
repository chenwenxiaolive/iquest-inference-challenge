"""Readable greedy speculation with the official BF16 recursive MTP draft."""

from pathlib import Path

import torch

from starter.engine import Engine, STOP_TOKEN_IDS
from starter.mtp import DraftModel


@torch.inference_mode()
def generate_tokens(target, draft, prompt, max_new_tokens, stop_token_ids):
    """Verify a draft block, keep its matching prefix, and rebuild only committed KV."""
    target.reset()
    draft.reset()
    try:
        if not prompt or max_new_tokens < 1 or len(prompt) + max_new_tokens > min(target.max_context, draft.max_context):
            raise ValueError("Prompt plus generation budget exceeds starter context capacity")
        hidden = torch.cat([target.forward_hidden(prompt[i:i + 256])
                            for i in range(0, len(prompt), 256)])
        current = int(target.project(hidden[-1:]).argmax().item())
        output = [current]
        if current in stop_token_ids or len(output) == max_new_tokens:
            return output
        paired = prompt[1:] + [current]
        for i in range(0, len(prompt), 256):
            draft_hidden = draft.forward_hidden(paired[i:i + 256], hidden[i:i + 256])
        draft_hidden = draft_hidden[-1:]
        while len(output) < max_new_tokens:
            base = target.position
            remaining = max_new_tokens - len(output)
            count = min(draft.num_draft_slots, remaining)
            proposals = []
            for i in range(count):
                token = int(draft.project(draft_hidden).argmax().item())
                proposals.append(token)
                if token in stop_token_ids or i + 1 == count:
                    break
                draft_hidden = draft.forward_hidden([token], draft_hidden)
            verified = target.forward_hidden([current] + proposals)
            choices = target.project(verified).argmax(-1).tolist()
            accepted = 0
            while accepted < len(proposals) and proposals[accepted] == choices[accepted]:
                accepted += 1
            emitted = proposals[:accepted] + [choices[accepted]]
            for token in emitted[:remaining]:
                output.append(token)
                if token in stop_token_ids:
                    return output
            if len(output) == max_new_tokens:
                return output
            # The final emitted correction/bonus is the next iteration's input.
            # Discard every draft-recursive entry, even accepted ones: the next
            # base history uses target teacher states, not speculative states.
            target.truncate(base + accepted + 1)
            draft.truncate(base)
            draft_hidden = draft.forward_hidden(emitted, verified[:accepted + 1])[-1:]
            current = emitted[-1]
    finally:
        target.reset()
        draft.reset()


class MTPEngine(Engine):
    def __init__(self, model_path, rank, world_size, device, max_context):
        super().__init__(model_path, rank, world_size, device, max_context)
        self.draft = DraftModel(Path(model_path) / "mtp", self.model.config,
                                rank, world_size, device, max_context)

    def close(self):
        super().close()
        self.draft = None

    def generate(self, prompt, max_new_tokens, stop_token_ids=STOP_TOKEN_IDS):
        tokens = self.tokenizer.encode(prompt, add_special_tokens=False)
        if not tokens or max_new_tokens < 1 or len(tokens) + max_new_tokens > self.model.max_context:
            raise ValueError("Prompt must be non-empty and fit within starter context capacity")
        output = generate_tokens(self.model, self.draft, tokens, max_new_tokens, stop_token_ids)
        if self.rank == 0:
            return self.tokenizer.decode(output, skip_special_tokens=True, clean_up_tokenization_spaces=False)
