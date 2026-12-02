"""Train the GPT:  python train.py

Defaults are sized for a 4 GB GPU (~10.7M parameters). If you run out of GPU
memory, lower --batch-size (and raise --grad-accum to compensate).
"""
import argparse
import contextlib
import math
import time
from pathlib import Path

import torch

from model.gpt import GPT, GPTConfig
from model.tokenizer import CharTokenizer

ROOT = Path(__file__).parent


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default=str(ROOT / "data" / "input.txt"))
    p.add_argument("--out", default=str(ROOT / "out"))
    p.add_argument("--device", default=None, help="cuda or cpu (default: auto)")
    p.add_argument("--block-size", type=int, default=256)
    p.add_argument("--n-layer", type=int, default=6)
    p.add_argument("--n-head", type=int, default=6)
    p.add_argument("--n-embd", type=int, default=384)
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--grad-accum", type=int, default=4, help="effective batch = batch-size x this")
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--max-iters", type=int, default=3000)
    p.add_argument("--eval-every", type=int, default=250)
    p.add_argument("--seed", type=int, default=1337)
    return p.parse_args()


def main():
    a = parse_args()
    torch.manual_seed(a.seed)
    device = a.device or ("cuda" if torch.cuda.is_available() else "cpu")
    use_cuda = device == "cuda"
    out = Path(a.out)
    out.mkdir(exist_ok=True)

    text = Path(a.data).read_text(encoding="utf-8")
    tok = CharTokenizer.from_text(text)
    tok.save(out / "tokenizer.json")
    data = torch.tensor(tok.encode(text), dtype=torch.long)
    split = int(0.9 * len(data))
    splits = {"train": data[:split], "val": data[split:]}
    print(f"device={device}  chars={len(text):,}  vocab={tok.vocab_size}")

    cfg = GPTConfig(vocab_size=tok.vocab_size, block_size=a.block_size, n_layer=a.n_layer,
                    n_head=a.n_head, n_embd=a.n_embd, dropout=a.dropout)
    model = GPT(cfg).to(device)
    print(f"parameters: {model.num_params() / 1e6:.2f}M")

    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, betas=(0.9, 0.95), weight_decay=0.1)
    amp_dtype = torch.bfloat16 if (use_cuda and torch.cuda.is_bf16_supported()) else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=use_cuda and amp_dtype == torch.float16)

    def autocast():
        return torch.autocast("cuda", dtype=amp_dtype) if use_cuda else contextlib.nullcontext()

    def get_batch(name):
        d = splits[name]
        ix = torch.randint(len(d) - a.block_size - 1, (a.batch_size,))
        x = torch.stack([d[i:i + a.block_size] for i in ix])
        y = torch.stack([d[i + 1:i + a.block_size + 1] for i in ix])  # targets: shifted by one
        return x.to(device), y.to(device)

    @torch.no_grad()
    def estimate_loss(n=20):
        model.eval()
        result = {}
        for name in splits:
            losses = []
            for _ in range(n):
                x, y = get_batch(name)
                with autocast():
                    _, loss = model(x, y)
                losses.append(loss.item())
            result[name] = sum(losses) / len(losses)
        model.train()
        return result

    def get_lr(it, warmup=100):
        if it < warmup:
            return a.lr * (it + 1) / warmup
        progress = (it - warmup) / max(1, a.max_iters - warmup)
        return a.lr * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * progress)))  # cosine to 10%

    best_val, t0, last_loss = float("inf"), time.time(), float("nan")
    model.train()
    for it in range(a.max_iters + 1):
        for g in opt.param_groups:
            g["lr"] = get_lr(it)

        if it % a.eval_every == 0:
            losses = estimate_loss()
            print(f"iter {it:5d} | train {losses['train']:.3f} | val {losses['val']:.3f} "
                  f"| {time.time() - t0:.0f}s")
            if losses["val"] < best_val:
                best_val = losses["val"]
                torch.save({"model": model.state_dict(), "config": cfg.__dict__,
                            "chars": tok.chars, "iter": it, "val_loss": best_val},
                           out / "ckpt.pt")
        if it == a.max_iters:
            break

        opt.zero_grad(set_to_none=True)
        for _ in range(a.grad_accum):
            x, y = get_batch("train")
            with autocast():
                _, loss = model(x, y)
            scaler.scale(loss / a.grad_accum).backward()
            last_loss = loss.item()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()

    print(f"Done. Best val loss {best_val:.3f}. Checkpoint: {out / 'ckpt.pt'}")


if __name__ == "__main__":
    main()
