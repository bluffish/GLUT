"""Wall-clock speculative decoding benchmark on GPU (batch 1, sampling at T=1,
which is what alpha measures). Target Qwen3-1.7B bf16; drafters: exact 0.6B bf16,
2-bit GPTQ g128 (dequantized to bf16: same speed as exact, see note), LUT.
Uses HF assisted generation with a constant number of draft tokens gamma."""
import os, sys, time, json, torch, torch.nn.functional as F
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import lib
from transformers import AutoModelForCausalLM

dev = "cuda"
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "out")
NP, PLEN, NEW = int(os.environ.get("NP", 8)), 128, int(os.environ.get("NEW", 128))
GAMMAS = [int(g) for g in os.environ.get("GAMMAS", "1,2,3,4,6").split(",")]
ids = torch.load(f"{lib.DATA}/val_ids.pt")[:NP, :PLEN]


def fast_forward(self, x):       # gather only C rows per token from a cached fp16 table
    sh = x.shape
    codes = self.encode(x.float())
    if not hasattr(self, "Wc"):
        self.Wc = (self.Tq.float() * self.s[:, None, None]).reshape(self.C * self.K, self.m).half()
        self.off = torch.arange(self.C, device=codes.device) * self.K
    y = F.embedding_bag(codes + self.off, self.Wc, mode="sum").float() * self.r
    if self.bias is not None:
        y = y + self.bias
    return y.reshape(*sh[:-1], self.m).to(x.dtype)


def load_lut(path):
    sd, meta = torch.load(path), torch.load(path + ".meta")
    m = AutoModelForCausalLM.from_pretrained(lib.DRAFT, dtype=torch.float32)
    for n, (C, K, L, mo, bits, had, hb, hs) in meta.items():
        p, a = n.rsplit(".", 1)
        mod = lib.LUTLinear(torch.zeros(C, K, L), torch.zeros(C, K, mo), bits=bits,
                            bias=torch.zeros(mo) if hb else None, in_scale=torch.zeros(C * L) if hs else None, had_block=had)
        setattr(m.get_submodule(p), a, mod)
    m.load_state_dict(sd, strict=True)
    m = m.to(dev, torch.bfloat16)
    for mod in m.modules():
        if isinstance(mod, lib.LUTLinear):
            for b in ("P", "r", "s", "bias", "in_scale"):
                if getattr(mod, b) is not None:
                    setattr(mod, b, getattr(mod, b).float())
    lib.LUTLinear.forward = fast_forward
    return m.eval()


def load_plain(sd_path=None):
    m = AutoModelForCausalLM.from_pretrained(lib.DRAFT, dtype=torch.bfloat16)
    if sd_path:
        m.load_state_dict({k: v.to(torch.bfloat16) for k, v in torch.load(sd_path).items()})
    return m.to(dev).eval()


GEN = dict(do_sample=True, temperature=1.0, top_k=0, top_p=1.0, min_new_tokens=NEW, max_new_tokens=NEW)


@torch.no_grad()
def run(target, draft=None, gamma=None, seed=0):
    torch.manual_seed(seed)
    kw = dict(GEN)
    if draft is not None:
        draft.generation_config.num_assistant_tokens = gamma
        draft.generation_config.num_assistant_tokens_schedule = "constant"
        draft.generation_config.assistant_confidence_threshold = 0.0
        kw["assistant_model"] = draft
    ntok, tt = 0, 0.0
    for i in range(NP):
        x = ids[i:i + 1].to(dev)
        torch.cuda.synchronize(); t = time.perf_counter()
        out = target.generate(x, attention_mask=torch.ones_like(x), **kw)
        torch.cuda.synchronize(); tt += time.perf_counter() - t
        ntok += out.shape[1] - x.shape[1]
    return ntok / tt


@torch.no_grad()
def step_ms(model, n=50):        # one-token decode latency with a 128-token KV cache
    x = ids[:1].to(dev)
    o = model(x, use_cache=True); pkv = o.past_key_values
    t1 = o.logits[:, -1:].argmax(-1)
    for _ in range(5):
        model(t1, past_key_values=pkv, use_cache=True); pkv.crop(PLEN)
    torch.cuda.synchronize(); t = time.perf_counter()
    for _ in range(n):
        model(t1, past_key_values=pkv, use_cache=True); pkv.crop(PLEN)
    torch.cuda.synchronize()
    return 1000 * (time.perf_counter() - t) / n


target = AutoModelForCausalLM.from_pretrained(lib.TARGET, dtype=torch.bfloat16).to(dev).eval()
res = {"gpu": torch.cuda.get_device_name(), "NP": NP, "NEW": NEW}
run(target)  # warmup
res["target_alone_tok_s"] = run(target)
res["step_ms"] = {"target": step_ms(target)}
print(json.dumps(res), flush=True)
drafters = {"exact 0.6B": lambda: load_plain(),
            "GPTQ2 g128": lambda: load_plain(f"{OUT}/gptq2_g128.pt"),
            "LUT": lambda: load_lut(f"{OUT}/lut.pt")}
ONLY = os.environ.get("ONLY")
for name, mk in drafters.items():
    if ONLY and name not in ONLY.split(","):
        continue
    try:
        d = mk()
    except Exception as e:
        print(name, "load failed", repr(e), flush=True); continue
    res["step_ms"][name] = step_ms(d)
    run(target, d, 2)  # warmup
    res[name] = {g: run(target, d, g) for g in GAMMAS}
    print(name, json.dumps(res[name]), "step_ms", res["step_ms"][name], flush=True)
    del d; torch.cuda.empty_cache()
json.dump(res, open(f"{OUT}/spec_bench_{os.environ.get('TAG', 'all')}.json", "w"), indent=1)
print(json.dumps(res, indent=1))
