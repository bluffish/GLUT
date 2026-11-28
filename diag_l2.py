"""Diagnose layer-2 massive-activation drift: convert layers 0-2 with drafter.build, then compare
the converted and exact residual streams after layer 2 on calibration sequences, per token."""
import torch, lib, importlib.util, sys, json
HP = sys.argv[1] if len(sys.argv) > 1 else "{}"
import os; os.environ["GLUT_HP"] = HP
model = lib.load_draft()
projs = lib.projections(model); names = [n for n in projs if int(n.split(".layers.")[1].split(".")[0]) <= 2]
shapes = {n: (projs[n].in_features, projs[n].out_features) for n in names}; del projs
calib = torch.load(f"{lib.DATA}/calib_ids.pt")
sp = importlib.util.spec_from_file_location("drafter", "drafter.py"); d = importlib.util.module_from_spec(sp); sp.loader.exec_module(d)
d.HOLD = 0
ctx = dict(budget=lib.BUDGET, storage_cap=lib.STORAGE_CAP, names=names, shapes=shapes, load_target=None, fp16_bytes=1)
for n, spec in d.build(model, calib, ctx): lib.install(model, n, spec)
import gc; gc.collect(); exact = lib.load_draft()
class Stop(Exception): pass
def h_after(m, li, ids):
    out = []
    def f(mod, i, o):
        out.append((o[0] if isinstance(o, tuple) else o).float()); raise Stop
    hk = m.model.layers[li].register_forward_hook(f)
    try:
        with torch.no_grad(): m.model(ids, use_cache=False)
    except Stop: pass
    hk.remove(); return out[0]
ids = calib[:8]
for li in (1, 2, 3):
    he, hc = h_after(exact, li, ids), h_after(model, li, ids)
    en, cn = he.norm(dim=-1), hc.norm(dim=-1); err = (hc - he).norm(dim=-1)
    m = torch.ones_like(en, dtype=torch.bool); m[:, 0] = False
    med = en[m].median()
    big_e = (en > 20 * med) & m; big_c = (cn > 20 * med) & m
    print(f"layer {li}: median |h| {med:.1f}, pos0 |h| exact {en[:,0].mean():.0f} conv {cn[:,0].mean():.0f}; non-pos0 tokens with massive |h|: exact {big_e.sum().item()} conv {big_c.sum().item()}; "
          f"rel err non-pos0 {((err[m]**2).sum()/(en[m]**2).sum()).item():.4f}; top non-pos0 errs {err[m].topk(5).values.round().tolist()}", flush=True)
    if li == 2:
        idx = (err * m).flatten().topk(8).indices
        for k in idx.tolist():
            s, p = divmod(k, ids.shape[1])
            print(f"   seq {s} pos {p} tok {ids[s,p].item()} |h_exact| {en[s,p]:.0f} |h_conv| {cn[s,p]:.0f} err {err[s,p]:.0f}")
