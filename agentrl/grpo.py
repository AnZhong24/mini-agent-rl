"""GRPO trainer (single GPU, fp32 master weights + bf16 autocast).

Pieces:
  * group-relative advantages (no value network)
  * token-level clipped policy-gradient loss, only on policy tokens (loss_mask)
  * optional k3 KL to a frozen reference model (off by default: kl_coef=0)
  * diagnostics: trainer-vs-vLLM logprob mismatch, clip fraction, grad norm
"""
import math
import random

import torch
import torch.nn.functional as F

from agentrl.agent_rollout import Trajectory


def group_advantages(rewards: list[float], group_size: int, scale_by_std: bool = True) -> list[float]:
    adv = []
    for g in range(0, len(rewards), group_size):
        rs = rewards[g:g + group_size]
        mean = sum(rs) / len(rs)
        std = math.sqrt(sum((r - mean) ** 2 for r in rs) / len(rs))
        adv.extend((r - mean) / (std + 1e-6) if scale_by_std else r - mean for r in rs)
    return adv


def token_logprobs(model, input_ids: torch.Tensor, attn: torch.Tensor) -> torch.Tensor:
    """log p(x_t | x_<t) for t >= 1; shape [B, L-1]."""
    with torch.autocast("cuda", dtype=torch.bfloat16):
        logits = model(input_ids=input_ids, attention_mask=attn, use_cache=False).logits[:, :-1]
    logits = logits.float()
    tgt = input_ids[:, 1:]
    return torch.gather(logits, -1, tgt.unsqueeze(-1)).squeeze(-1) - torch.logsumexp(logits, -1)


class GRPOTrainer:
    def __init__(self, model_name: str, device: str = "cuda:1", lr: float = 1e-6,
                 micro_batch_size: int = 4, num_minibatches: int = 2, clip_low: float = 0.2,
                 clip_high: float = 0.28, kl_coef: float = 0.0, max_grad_norm: float = 1.0,
                 gradient_checkpointing: bool = True):
        from transformers import AutoModelForCausalLM

        self.device = torch.device(device)
        self.model = AutoModelForCausalLM.from_pretrained(model_name, dtype=torch.float32).to(self.device)
        if gradient_checkpointing:
            self.model.gradient_checkpointing_enable()
        self.model.config.use_cache = False
        self.opt = torch.optim.AdamW(self.model.parameters(), lr=lr, betas=(0.9, 0.999),
                                     weight_decay=0.0, fused=True)
        self.ref = None
        if kl_coef > 0:
            self.ref = AutoModelForCausalLM.from_pretrained(model_name, dtype=torch.bfloat16).to(self.device).eval()
            self.ref.requires_grad_(False)
        self.mbs, self.num_minibatches = micro_batch_size, num_minibatches
        self.clip_low, self.clip_high, self.kl_coef = clip_low, clip_high, kl_coef
        self.max_grad_norm = max_grad_norm
        self.pad_id = self.model.config.eos_token_id if isinstance(self.model.config.eos_token_id, int) else 0

    # ------------------------------------------------------------ batching
    def _collate(self, items: list[dict]) -> dict:
        L = max(len(x["ids"]) for x in items)
        B = len(items)
        ids = torch.full((B, L), self.pad_id, dtype=torch.long)
        attn = torch.zeros((B, L), dtype=torch.long)
        mask = torch.zeros((B, L - 1), dtype=torch.float32)  # aligned with targets x_1..x_{L-1}
        adv = torch.zeros((B, 1), dtype=torch.float32)
        rlp = torch.zeros((B, L - 1), dtype=torch.float32)
        for i, x in enumerate(items):
            n, p = len(x["ids"]), x["prompt_len"]
            ids[i, :n] = torch.tensor(x["ids"])
            attn[i, :n] = 1
            mask[i, p - 1:n - 1] = torch.tensor(x["loss_mask"], dtype=torch.float32)
            rlp[i, p - 1:n - 1] = torch.tensor(x["rollout_lp"])
            adv[i, 0] = x["adv"]
        d = {"ids": ids, "attn": attn, "mask": mask, "adv": adv, "rollout_lp": rlp}
        return {k: v.to(self.device, non_blocking=True) for k, v in d.items()}

    def _micro_batches(self, items: list[dict]) -> list[dict]:
        # Sort by length so each micro-batch has similar lengths -> less padding.
        items = sorted(items, key=lambda x: len(x["ids"]))
        return [self._collate(items[i:i + self.mbs]) for i in range(0, len(items), self.mbs)]

    # ------------------------------------------------------------- one step
    def step(self, trajs: list[Trajectory], group_size: int, timer) -> dict:
        rewards = [t.reward for t in trajs]
        advs = group_advantages(rewards, group_size)
        items = [{"ids": t.prompt_ids + t.response_ids, "prompt_len": len(t.prompt_ids),
                  "loss_mask": t.loss_mask, "rollout_lp": t.rollout_logprobs, "adv": a}
                 for t, a in zip(trajs, advs) if abs(a) > 1e-8 and sum(t.loss_mask) > 0]
        stats = {"train_samples": len(items), "skipped_zero_adv": len(trajs) - len(items)}
        if not items:
            return stats

        random.shuffle(items)
        minibatches = [items[i::self.num_minibatches] for i in range(self.num_minibatches)]
        minibatches = [mb for mb in minibatches if mb]
        mbs = [self._micro_batches(mb) for mb in minibatches]

        # old logprobs (policy before this step's updates) + reference logprobs
        self.model.eval()
        with timer("old_logprob"), torch.no_grad():
            mismatch, n_tok = 0.0, 0.0
            for micro in (m for mb in mbs for m in mb):
                micro["old_lp"] = token_logprobs(self.model, micro["ids"], micro["attn"])
                mismatch += ((micro["old_lp"] - micro["rollout_lp"]).abs() * micro["mask"]).sum().item()
                n_tok += micro["mask"].sum().item()
                if self.ref is not None:
                    micro["ref_lp"] = token_logprobs(self.ref, micro["ids"], micro["attn"])
        stats["logprob_mismatch_abs"] = mismatch / max(n_tok, 1)
        stats["train_tokens"] = n_tok

        self.model.train()
        clip_frac, losses, grad_norms, kls = 0.0, [], [], []
        with timer("train"):
            for mb in mbs:
                tokens = sum(m["mask"].sum() for m in mb)  # token-level normalisation
                self.opt.zero_grad(set_to_none=True)
                mb_loss = 0.0
                for m in mb:
                    lp = token_logprobs(self.model, m["ids"], m["attn"])
                    ratio = torch.exp(lp - m["old_lp"])
                    pg1 = ratio * m["adv"]
                    pg2 = torch.clamp(ratio, 1 - self.clip_low, 1 + self.clip_high) * m["adv"]
                    per_tok = -torch.min(pg1, pg2)
                    if self.ref is not None:
                        d = m["ref_lp"] - lp
                        kl = torch.exp(d) - d - 1  # k3 estimator
                        per_tok = per_tok + self.kl_coef * kl
                        kls.append(((kl * m["mask"]).sum() / m["mask"].sum().clamp(min=1)).item())
                    loss = (per_tok * m["mask"]).sum() / tokens
                    loss.backward()
                    mb_loss += loss.item()
                    clip_frac += (((pg2 < pg1).float()) * m["mask"]).sum().item()
                gn = torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.max_grad_norm)
                self.opt.step()
                losses.append(mb_loss)
                grad_norms.append(gn.item())
        stats.update(loss=sum(losses) / len(losses), grad_norm=sum(grad_norms) / len(grad_norms),
                     clip_frac=clip_frac / max(n_tok, 1), optimizer_steps=len(mbs))
        if kls:
            stats["kl"] = sum(kls) / len(kls)
        return stats

    # ------------------------------------------------------------ weights
    def export_weights(self) -> list:
        """bf16 copies of all parameters with HF names (what vLLM's load_weights expects)."""
        return [(n, p.detach().to(torch.bfloat16)) for n, p in self.model.named_parameters()]

    def state(self) -> dict:
        return {"model": self.model.state_dict(), "opt": self.opt.state_dict()}

    def load_state(self, s: dict) -> None:
        self.model.load_state_dict(s["model"])
        self.opt.load_state_dict(s["opt"])
