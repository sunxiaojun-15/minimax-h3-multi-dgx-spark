"""Four ranks on the ring, the pair fabric of minimax_sp/sp_comm.py, without ComfyUI or a model.
Checks the relayed all-to-all, the gather and the broadcast element by element, then times the all-to-all
at the size one H3 attention exchange has.  python ring_pairs_check.py --rank R --master ADDR [--port P]"""
import argparse, importlib.util, os, time
from datetime import timedelta
import torch, torch.distributed as dist

ap = argparse.ArgumentParser()
ap.add_argument("--rank", type=int, required=True)
ap.add_argument("--master", required=True)
ap.add_argument("--port", type=int, default=29700)
a = ap.parse_args()
here = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location(
    "sp_comm", os.path.join(here, "..", "comfyui_nodes", "minimax-h3-sp", "minimax_sp", "sp_comm.py"))
sp_comm = importlib.util.module_from_spec(spec); spec.loader.exec_module(sp_comm)

W, r = 4, a.rank
dist.init_process_group("gloo", init_method=f"tcp://{a.master}:{a.port}", rank=r, world_size=W, timeout=timedelta(seconds=120))
torch.cuda.set_device(0)
dev = torch.device("cuda", 0)
ring = sp_comm.RingPairs(r, W, timedelta(seconds=120))
print(f"rank {r}: cables up", flush=True)
bad = []


def block(src, dst, n):
    return src * 10**9 + dst * 10**8 + torch.arange(n, dtype=torch.int64, device=dev)


for name, sizes in (
        ("uniform", [[6] * W for _ in range(W)]),
        ("odd", [[(3 * s + 5 * d + 1) % 11 + 1 for d in range(W)] for s in range(W)]),
        ("with zeros", [[0 if (s + d) % 3 == 0 else 7 + s for d in range(W)] for s in range(W)]),
        ("large", [[1000003 + 17 * s + d for d in range(W)] for s in range(W)])):
    inp = torch.cat([block(r, d, sizes[r][d]) for d in range(W)])
    want = torch.cat([block(s, r, sizes[s][r]) for s in range(W)])
    for mode in (False, True):
        out = torch.full_like(want, -1)
        w = ring.relay_all_to_all(out, inp, sizes, async_op=mode)
        if mode:
            w.wait()
        if not torch.equal(out, want):
            bad.append(f"all-to-all {name} async={mode}")

buf = torch.arange(5, dtype=torch.float32, device=dev) + 10 * r
out = torch.empty(W * 5, dtype=torch.float32, device=dev)
sp_comm.all_gather_into_tensor(out, buf, ring)
if not torch.equal(out, torch.cat([torch.arange(5, dtype=torch.float32, device=dev) + 10 * s for s in range(W)])):
    bad.append("gather")

for src in range(W):
    for dt in (torch.float32, torch.bfloat16, torch.int64, torch.bool):
        shape = (3, 5, 7)
        ref = (torch.arange(105, device=dev).view(shape) + src)
        ref = (ref % 2 == 0) if dt is torch.bool else ref.to(dt)
        t = ref.clone() if r == src else torch.zeros(shape, dtype=dt, device=dev)
        sp_comm.broadcast(t, src, ring)
        if not torch.equal(t, ref):
            bad.append(f"broadcast src={src} {dt}")
print(f"rank {r}: correctness {'ok' if not bad else 'FAILED: ' + ', '.join(bad)}", flush=True)

# one Ulysses-4 exchange of H3 at 1376x768, 124 frames: 19200 rows, 56 heads, 128 wide, bf16
rows, width = 19200 // W, 56 * 128 // W
sizes = [[rows * width] * W for _ in range(W)]
inp = torch.full((W * rows * width,), float(r), dtype=torch.bfloat16, device=dev)
out = torch.empty_like(inp)
for _ in range(3):
    ring.relay_all_to_all(out, inp, sizes)
torch.cuda.synchronize()
t = time.perf_counter()
for _ in range(10):
    ring.relay_all_to_all(out, inp, sizes)
torch.cuda.synchronize()
dt = (time.perf_counter() - t) / 10
print(f"rank {r}: all-to-all of {inp.numel() * 2 / 2**20:.0f} MiB a rank: {dt * 1e3:.1f} ms", flush=True)
ring.destroy()
print(f"rank {r}: done", flush=True)
os._exit(1 if bad else 0)
