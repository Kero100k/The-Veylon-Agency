"""Generate text from the trained model:  python sample.py --prompt "ROMEO:" """
import argparse
from pathlib import Path

import torch

from model.gpt import GPT, GPTConfig
from model.tokenizer import CharTokenizer

ROOT = Path(__file__).parent
p = argparse.ArgumentParser()
p.add_argument("--ckpt", default=str(ROOT / "out" / "ckpt.pt"))
p.add_argument("--prompt", default="\n")
p.add_argument("--tokens", type=int, default=400)
p.add_argument("--temperature", type=float, default=0.8)
p.add_argument("--top-k", type=int, default=40)
a = p.parse_args()

device = "cuda" if torch.cuda.is_available() else "cpu"
ckpt = torch.load(a.ckpt, map_location=device)
tok = CharTokenizer(ckpt["chars"])
model = GPT(GPTConfig(**ckpt["config"])).to(device)
model.load_state_dict(ckpt["model"])
model.eval()

ids = tok.encode(a.prompt, skip_unknown=True) or [0]
idx = torch.tensor([ids], dtype=torch.long, device=device)
out = model.generate(idx, a.tokens, temperature=a.temperature, top_k=a.top_k)
print(tok.decode(out[0].tolist()))
