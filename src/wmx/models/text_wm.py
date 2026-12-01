"""Qwen text world model for Sokoban: a causal LM fine-tuned with LoRA on (board, action) -> (next board, reward,
done) text. The runner works on int grids (envs.sokoban.to_grid), so `predict` converts grid -> text -> grid.

  predict(x, a, decode) -> (x2, r_hat, done_hat, bad)   bad = the generated text was not a well-formed outcome;
                                                       x2 = x on those rows (never repaired; the runner ends them)
  nll(x, a, x2, r, done) -> mean per-token NLL of the true outcome text (fine-tuning loss / validation)
Capacity P is the base model's parameter count; the trainable LoRA parameter count is logged as P_lora.
"""
import torch

from wmx.envs.sokoban import ACTIONS, from_grid, to_grid, valid

LORA_TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


def prompt(board: str, a: int) -> str:
    return f"Board:\n{board}\nAction: {ACTIONS[a]}\nNext:\n"


def outcome(board: str, r: float, done: bool) -> str:
    return f"{board}\nReward: {r:.1f}\nDone: {int(done)}\n"


def parse_outcome(text: str, size: int) -> tuple[str | None, float, bool]:
    """Inverse of `outcome`; (None, 0, True) if the text is not a well-formed outcome."""
    lines = text.split("\n")
    try:
        board, r, done = "\n".join(lines[:size]), float(lines[size].removeprefix("Reward: ")), lines[size + 1]
    except (IndexError, ValueError):
        return None, 0.0, True
    if not valid(board, size) or done not in ("Done: 0", "Done: 1"):
        return None, 0.0, True
    return board, r, done == "Done: 1"


class TextWorldModel(torch.nn.Module):
    def __init__(self, base: str, size: int, lora_rank: int, lora_alpha: int, gen_batch: int, device: torch.device,
                 adapter: str | None = None):
        """base: Hugging Face id (e.g. Qwen/Qwen2.5-0.5B); adapter: a saved LoRA dir (frozen use) or None (new LoRA).
        Weights stay float32 (the Titan X has no bfloat16). VERIFY: Qwen has no pad token; eos pads and is masked."""
        from peft import LoraConfig, PeftModel, get_peft_model      # heavy imports, only for Sokoban runs
        from transformers import AutoModelForCausalLM, AutoTokenizer
        super().__init__()
        self.tok = AutoTokenizer.from_pretrained(base)
        lm = AutoModelForCausalLM.from_pretrained(base, torch_dtype=torch.float32)
        self.P = sum(p.numel() for p in lm.parameters())
        self.lm = (PeftModel.from_pretrained(lm, adapter) if adapter else
                   get_peft_model(lm, LoraConfig(r=lora_rank, lora_alpha=lora_alpha, lora_dropout=0.0,
                                                 target_modules=LORA_TARGETS, task_type="CAUSAL_LM"))).to(device)
        self.P_lora = sum(p.numel() for n, p in self.lm.named_parameters() if "lora_" in n)
        self.size, self.gen_batch, self.device = size, gen_batch, device
        self.max_new = size * (size + 1) + 32                         # >= one token per board char + reward/done

    def lora_tensors(self) -> list[torch.Tensor]:
        """The trained weights (base weights are the fixed pretrained checkpoint): what the frozen check hashes."""
        return [p for n, p in self.lm.named_parameters() if "lora_" in n]

    def _texts(self, x, a, x2=None, r=None, done=None):
        P = [prompt(from_grid(g.cpu().numpy()), int(u)) for g, u in zip(x, a)]
        T = None if x2 is None else [outcome(from_grid(g.cpu().numpy()), float(v), bool(d))
                                     for g, v, d in zip(x2, r, done)]
        return P, T

    def nll(self, x, a, x2, r, done) -> torch.Tensor:
        """Mean per-token NLL of the outcome text (+ eos) given the prompt; prompt tokens are masked."""
        P, T = self._texts(x, a, x2, r, done)
        p, t = self.tok(P, add_special_tokens=False)["input_ids"], self.tok(T, add_special_tokens=False)["input_ids"]
        seqs, pad = [u + v + [self.tok.eos_token_id] for u, v in zip(p, t)], self.tok.eos_token_id
        L = max(map(len, seqs))
        ids = torch.tensor([s + [pad] * (L - len(s)) for s in seqs], device=self.device)
        mask = torch.tensor([[1] * len(s) + [0] * (L - len(s)) for s in seqs], device=self.device)
        lab = torch.tensor([[-100] * len(u) + s[len(u):] + [-100] * (L - len(s)) for u, s in zip(p, seqs)],
                           device=self.device)
        return self.lm(input_ids=ids, attention_mask=mask, labels=lab).loss

    @torch.no_grad()
    def predict(self, x, a, decode: str, gen=None):
        """Next grids, reward, done (0/1 float) and the unparseable mask, generated in chunks of gen_batch.
        decode: argmax = greedy, sample = temperature-1 sampling (seeded by the global torch RNG)."""
        out = [o for i in range(0, len(x), self.gen_batch) for o in self._gen(x[i:i + self.gen_batch],
                                                                             a[i:i + self.gen_batch], decode)]
        bad = torch.tensor([b is None for b, _, _ in out], device=x.device)
        x2 = torch.stack([torch.as_tensor(to_grid(b), device=x.device) if b is not None else g
                          for (b, _, _), g in zip(out, x)])
        r = torch.tensor([v for _, v, _ in out], device=x.device, dtype=torch.float)
        d = torch.tensor([float(dn) for _, _, dn in out], device=x.device)
        return x2, r, d, bad

    def _gen(self, x, a, decode):
        P, _ = self._texts(x, a)
        p = self.tok(P, add_special_tokens=False)["input_ids"]
        L, pad = max(map(len, p)), self.tok.eos_token_id
        ids = torch.tensor([[pad] * (L - len(s)) + s for s in p], device=self.device)     # left padding
        mask = torch.tensor([[0] * (L - len(s)) + [1] * len(s) for s in p], device=self.device)
        kw = dict(do_sample=True, temperature=1.0, top_k=0, top_p=1.0) if decode == "sample" else dict(do_sample=False)
        out = self.lm.generate(input_ids=ids, attention_mask=mask, max_new_tokens=self.max_new, pad_token_id=pad,
                               eos_token_id=pad, **kw)
        return [parse_outcome(t, self.size) for t in self.tok.batch_decode(out[:, L:], skip_special_tokens=True)]
