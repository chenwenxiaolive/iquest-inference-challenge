import os
import json
from pathlib import Path
import tempfile
import unittest

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from safetensors.torch import load_file, save_file
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import PreTrainedTokenizerFast

from starter.engine import Engine
from starter.model import Model
from starter.mtp import DraftModel
from starter.mtp_engine import MTPEngine, generate_tokens
from tests.fixtures import make_checkpoint, make_draft_checkpoint


def draft_tp_rank(rank, directory, init_file):
    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method="file://" + init_file, rank=rank, world_size=2)
    try:
        config = json.loads((Path(directory) / "config.json").read_text())
        hidden = torch.randn(6, 8, generator=torch.Generator().manual_seed(71))
        draft = DraftModel(Path(directory) / "mtp", config, rank, 2, "cpu", 32, torch.float32)
        reference = DraftModel(Path(directory) / "mtp", config, device="cpu", max_context=32, dtype=torch.float32)
        actual = draft.forward_hidden([1, 2, 3, 4, 5, 6], hidden)
        expected = reference.forward_hidden([1, 2, 3, 4, 5, 6], hidden)
        torch.testing.assert_close(actual, expected, atol=2e-5, rtol=2e-5)
        torch.testing.assert_close(draft.project(actual), reference.project(expected), atol=2e-5, rtol=2e-5)
    finally:
        dist.destroy_process_group()


class ScriptedTarget:
    """Prefix-dependent oracle: 1 -> 2 -> 3 -> 4 -> 5 -> 6 -> 7 -> 1."""
    max_context = 512

    def reset(self):
        self.tokens = []

    @property
    def position(self):
        return len(self.tokens)

    def truncate(self, position):
        self.tokens = self.tokens[:position]

    def forward_hidden(self, tokens):
        self.tokens.extend(tokens)
        return torch.tensor(tokens).reshape(-1, 1)

    def project(self, hidden):
        return torch.nn.functional.one_hot((hidden[:, 0].long() % 7) + 1, 8).float()


class ScriptedDraft(ScriptedTarget):
    num_draft_slots = 3

    def __init__(self, mode, target=None):
        self.mode, self.target = mode, target

    def forward_hidden(self, tokens, previous_hidden):
        # Teacher refresh must pair every committed hidden with its next token.
        if self.mode == "raise":
            raise RuntimeError("Injected draft failure")
        if self.target is not None and self.position + len(tokens) <= self.target.position:
            expected = torch.tensor(self.target.tokens[self.position:self.position + len(tokens)]).reshape(-1, 1)
            torch.testing.assert_close(previous_hidden, expected)
            assert tokens == ((expected[:, 0] % 7) + 1).tolist()
        return super().forward_hidden(tokens)

    def project(self, hidden):
        if self.mode == "reject":
            return torch.nn.functional.one_hot(torch.zeros(len(hidden), dtype=torch.long), 8).float()
        output = super().project(hidden)
        if self.mode == "partial":
            output[hidden[:, 0] == 4] = torch.nn.functional.one_hot(torch.tensor(0), 8).float()
        return output


class MTPTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.temp = tempfile.TemporaryDirectory(dir=os.environ["TEST_ARTIFACTS"])
        self.config = make_checkpoint(self.temp.name)
        make_draft_checkpoint(self.temp.name, self.config)

    def tearDown(self):
        self.temp.cleanup()

    def test_speculation_matches_target_greedy_across_rejections(self):
        target = Model(self.temp.name, device="cpu", max_context=32, dtype=torch.float32)
        draft = DraftModel(self.temp.name + "/mtp", self.config, device="cpu",
                           max_context=32, dtype=torch.float32)
        prompt = [1, 2, 3, 4, 5]
        logits = target.forward(prompt)
        expected = []
        for _ in range(16):
            expected.append(int(logits.argmax()))
            logits = target.forward(expected[-1:])
        actual = generate_tokens(target, draft, prompt, 16, ())
        self.assertEqual(actual, expected)
        # A second request must not retain target or speculative draft state.
        self.assertEqual(generate_tokens(target, draft, prompt, 16, ()), expected)

    def test_draft_chunking_and_rewind_match_fresh_history(self):
        def fresh():
            return DraftModel(self.temp.name + "/mtp", self.config, device="cpu", max_context=32, dtype=torch.float32)
        hidden = torch.randn(6, 8, generator=torch.Generator().manual_seed(7))
        draft = fresh()
        expected = draft.forward_hidden([1, 2, 3, 4, 5, 6], hidden)
        draft.reset()
        first = draft.forward_hidden([1, 2], hidden[:2])
        second = draft.forward_hidden([3, 4, 5, 6], hidden[2:])
        torch.testing.assert_close(torch.cat((first, second)), expected, atol=2e-5, rtol=2e-5)
        draft.truncate(2)
        actual = draft.forward_hidden([7, 8, 9, 10], hidden[2:] * 2)
        oracle = fresh().forward_hidden([1, 2, 7, 8, 9, 10], torch.cat((hidden[:2], hidden[2:] * 2)))
        torch.testing.assert_close(actual, oracle[2:], atol=2e-5, rtol=2e-5)

    def test_draft_tensor_parallel_matches_unsharded(self):
        mp.spawn(draft_tp_rank, args=(self.temp.name, str(Path(self.temp.name) / "gloo")), nprocs=2, join=True)

    def test_pairing_checks_more_than_shapes(self):
        altered = dict(self.config, first_layer_ffn_out_scale=0.123)
        with self.assertRaisesRegex(ValueError, "target_config"):
            DraftModel(self.temp.name + "/mtp", altered, device="cpu", max_context=32, dtype=torch.float32)

    def test_accept_reject_bonus_eos_and_exact_budget(self):
        for mode in ("accept", "reject", "partial"):
            for budget in (1, 2, 3, 4, 5, 12):
                for stops in ((), (2,), (4,), (5,), (7,)):
                    with self.subTest(mode=mode, budget=budget, stops=stops):
                        expected = []
                        for i in range(budget):
                            token = (i + 1) % 7 + 1
                            expected.append(token)
                            if token in stops:
                                break
                        target = ScriptedTarget()
                        draft = ScriptedDraft(mode, target)
                        self.assertEqual(generate_tokens(target, draft, [1], budget, stops), expected)
                        self.assertEqual((target.position, draft.position), (0, 0))

    def test_errors_clear_both_caches(self):
        target, draft = ScriptedTarget(), ScriptedDraft("raise")
        with self.assertRaisesRegex(RuntimeError, "Injected"):
            generate_tokens(target, draft, [1], 8, ())
        self.assertEqual((target.position, draft.position), (0, 0))
        with self.assertRaisesRegex(ValueError, "context"):
            generate_tokens(target, draft, [1], 512, ())
        self.assertEqual((target.position, draft.position), (0, 0))

    def test_bf16_matches_official_recursive_layer_reference(self):
        # Golden from upstream IQuestQ1RecursiveLayer/InnerLayer.forward at
        # 1f305c04f6d63b936e118e5aa4a9eb6b20e38a32, using independent SDPA and
        # per-token expert sums. Includes position zero and the draft window edge.
        path = Path(self.temp.name) / "mtp/model.safetensors"
        save_file({key: value.bfloat16() for key, value in load_file(path).items()}, path)
        hidden = torch.randn(6, 8, generator=torch.Generator().manual_seed(7)).bfloat16()
        expected = torch.tensor([
            [0.2314453125, -1.3984375, -0.75390625, -1.125, 2.65625, -0.796875, -0.75, -0.3203125],
            [-0.09033203125, 0.0810546875, 0.003997802734375, -0.62109375, -1.7421875, 0.953125, -1.9765625, 0.41015625],
            [-1.328125, 0.06982421875, -0.37109375, -1.15625, 2.828125, -0.3203125, 0.64453125, 0.65234375],
            [-0.2109375, -2.0625, -2.359375, 0.87109375, 0.87109375, -0.1923828125, -0.296875, -0.37109375],
            [-1.609375, 0.0869140625, 0.8125, -1.046875, 0.435546875, -1.4765625, 0.7421875, 0.8828125],
            [0.63671875, 0.6796875, -0.67578125, -0.671875, 2.640625, -1.1796875, 0.8125, 0.796875],
        ], dtype=torch.bfloat16)
        draft = DraftModel(path.parent, self.config, device="cpu", max_context=32)
        torch.testing.assert_close(draft.forward_hidden([1, 2, 3, 4, 5, 6], hidden), expected, atol=0, rtol=0)
        draft.reset()
        logits = draft.forward([1, 2, 3, 4, 5, 6], hidden)
        expected_logits = torch.nn.functional.linear(expected[-1].float(), draft.head)
        torch.testing.assert_close(logits, expected_logits, atol=0, rtol=0)
        self.assertEqual(draft.position, 6)

    def test_engine_uses_fixed_tokenization_and_returns_valid_result(self):
        for path in Path(self.temp.name).rglob("*.safetensors"):
            save_file({key: value.bfloat16() for key, value in load_file(path).items()}, path)
        tokenizer = Tokenizer(models.WordLevel({"[UNK]": 0, "one": 1, "assistant": 2}, unk_token="[UNK]"))
        tokenizer.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
        tokenizer = PreTrainedTokenizerFast(tokenizer_object=tokenizer, unk_token="[UNK]",
            chat_template="{{ messages[0]['content'] }}{% if add_generation_prompt %} assistant{% endif %}")
        tokenizer.save_pretrained(self.temp.name)
        engine = MTPEngine(self.temp.name, 0, 1, "cpu", 32)
        target_engine = Engine(self.temp.name, 0, 1, "cpu", 32)
        expected = target_engine.generate("one assistant", 8, (15,))
        actual = engine.generate("one assistant", 8, (15,))
        self.assertIsInstance(actual, str)
        self.assertEqual(actual, expected)
        self.assertEqual(engine.generate("one assistant", 8, (15,)), actual)
        engine.close()
        target_engine.close()

    def test_prefill_crosses_chunk_boundary_and_fills_context(self):
        target = ScriptedTarget()
        draft = ScriptedDraft("accept", target)
        prompt = [(i % 7) + 1 for i in range(260)]
        expected = [((260 + i) % 7) + 1 for i in range(252)]
        self.assertEqual(generate_tokens(target, draft, prompt, 252, ()), expected)


if __name__ == "__main__":
    unittest.main()
