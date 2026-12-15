"""Tensor transport between ranks.

Two or three ranks, or MINIMAX_SP_FABRIC=ring4: one NCCL group over all ranks, as before.
Four ranks on a switchless ring (the default for world 4): no four-rank NCCL communicator at all.
Stock NCCL wants a connection between opposite ranks, which have no cable between them, and its
point-to-point send/recv fails here. So each cable gets its own two-rank NCCL group, and every
transfer is an all_to_all_single on one of those; what is meant for the opposite rank goes
through a neighbour. Ranks are in ring order: the neighbours of r are r-1 and r+1.
"""

import os
import tempfile

import torch
import torch.distributed as dist


def fabric(world):
    return os.environ.get("MINIMAX_SP_FABRIC", "pairs" if world == 4 else "group")


def open_tensor_group(rank, world, timeout):
    if world == 4 and fabric(world) == "pairs":
        return RingPairs(rank, world, timeout)
    return dist.new_group(backend="nccl", timeout=timeout)


def destroy(group):
    if isinstance(group, RingPairs):
        group.destroy()
    else:
        dist.destroy_process_group(group)


def broadcast(tensor, src, group):
    if isinstance(group, RingPairs):
        group.broadcast(tensor, src)
    else:
        dist.broadcast(tensor, src=src, group=group)


def all_gather_into_tensor(out, buf, group):
    if isinstance(group, RingPairs):
        group.all_gather(out, buf)
    else:
        dist.all_gather_into_tensor(out, buf, group=group)


def _prefix(sizes):
    out, s = [], 0
    for n in sizes:
        out.append(s)
        s += n
    return out


def _graph_file(directory, toward, comm_rank):
    """Pin a pair group's channels to the ports of its own cable (NCCL_IB_HCA order: f0, f1, twin f0, twin f1;
    f0 and its twin lead to the next rank, f1 and its twin to the previous one, unless the environment says otherwise)."""
    devs = [int(d) for d in os.environ.get(
        "MINIMAX_SP_RING_NEXT_DEVS" if toward == "next" else "MINIMAX_SP_RING_PREV_DEVS",
        "0,2" if toward == "next" else "1,3").split(",")]
    ch = "".join('    <channel><net dev="%d"/><gpu dev="0" rank="%d"/><net dev="%d"/></channel>\n'
                 % (devs[k % len(devs)], comm_rank, devs[k % len(devs)]) for k in range(4))
    xml = '<graphs version="1">\n'
    for gid, pat in (("0", "4"), ("1", "3")):
        xml += ('  <graph id="%s" pattern="%s" crossnic="1" nchannels="4" speedintra="12" speedinter="12" '
                'latencyinter="0" typeintra="LOC" typeinter="P2C" samechannels="1">\n%s  </graph>\n' % (gid, pat, ch))
    for gid, pat in (("4", "6"), ("2", "3"), ("3", "5")):
        xml += ('  <graph id="%s" pattern="%s" crossnic="0" nchannels="0" speedintra="0" speedinter="0" '
                'latencyinter="0" typeintra="LOC" typeinter="LOC" samechannels="0"/>\n' % (gid, pat))
    path = os.path.join(directory, "graph-%s.xml" % toward)
    with open(path, "w") as f:
        f.write(xml + "</graphs>\n")
    return path


class RingPairs:
    """The four cables of the ring as four two-rank NCCL groups."""

    def __init__(self, rank, world, timeout):
        if world != 4:
            raise ValueError(f"the pair fabric is for world=4, got {world}")
        self.rank, self.world = rank, world
        self.left, self.right, self.opp = (rank - 1) % 4, (rank + 1) % 4, (rank + 2) % 4
        # every rank makes every group, in the same order; cable e joins rank e and e+1
        groups = [dist.new_group(ranks=sorted([e, (e + 1) % 4]), backend="nccl", timeout=timeout) for e in range(4)]
        self._all = groups
        self._pair = {self.right: (groups[rank], sorted([rank, self.right]).index(rank)),
                      self.left: (groups[self.left], sorted([rank, self.left]).index(rank))}
        self._tmp = tempfile.mkdtemp(prefix="minimax-sp-ring-")
        dev = torch.device("cuda", torch.cuda.current_device())
        # The first transfer on a group makes its communicator, and the graph file is read then.
        # The lower cable first on both of its ends, so two ranks never wait on each other's other cable.
        pin = os.environ.get("MINIMAX_SP_RING_GRAPH", "1") != "0"
        saved = os.environ.get("NCCL_GRAPH_FILE")
        for e in range(4):
            peer, toward = (self.right, "next") if e == rank else (self.left, "prev") if e == self.left else (None, None)
            if peer is None:
                continue
            if pin:
                os.environ["NCCL_GRAPH_FILE"] = _graph_file(self._tmp, toward, self._pair[peer][1])
            probe = torch.full((8,), float(rank), device=dev)
            got = torch.empty(8, device=dev)
            self._xchg(peer, probe, got).wait()
            if got[0].item() != float(peer):
                raise RuntimeError(f"ring cable to rank {peer} returned {got[0].item()}, expected {peer}")
        if pin:
            if saved is None:
                os.environ.pop("NCCL_GRAPH_FILE", None)
            else:
                os.environ["NCCL_GRAPH_FILE"] = saved

    def destroy(self):
        for g in self._all:
            try:
                dist.destroy_process_group(g)
            except Exception:
                pass
        self._all = []

    def _xchg(self, peer, send, recv):
        """Send `send` to a neighbour and receive `recv` from it, either may be None. Both ends call this
        in the same order on their shared cable. Returns a work to wait on, or None when there is nothing to move."""
        ref = send if send is not None else recv
        ns = send.numel() if send is not None else 0
        nr = recv.numel() if recv is not None else 0
        if ns == 0 and nr == 0:
            return None
        group, me = self._pair[peer]
        inp = send if ns else torch.empty(0, dtype=ref.dtype, device=ref.device)
        out = recv if nr else torch.empty(0, dtype=ref.dtype, device=ref.device)
        in_split, out_split = [0, 0], [0, 0]
        in_split[1 - me], out_split[1 - me] = ns, nr
        return dist.all_to_all_single(out, inp, output_split_sizes=out_split, input_split_sizes=in_split,
                                      group=group, async_op=True)

    # ---- all-to-all with relay through the neighbours

    def relay_all_to_all(self, out, inp, sizes, async_op=False):
        """sizes[src][dst] elements go from src to dst; inp holds this rank's blocks in destination order,
        out receives blocks in source order. Same result as all_to_all_single on a four-rank group."""
        work = _Relay(self, out, inp, sizes)
        if async_op:
            return work
        work.wait()
        return None

    def all_gather(self, out, buf):
        n = buf.numel()
        flat = buf.contiguous().view(-1)
        self.relay_all_to_all(out.view(-1), flat.repeat(self.world), [[n] * self.world for _ in range(self.world)])

    # ---- one rank to all

    def broadcast(self, tensor, src):
        if tensor.numel() == 0:
            return
        if not tensor.is_contiguous():
            raise ValueError("ring broadcast needs a contiguous tensor")
        flat = tensor.view(-1)
        d = (self.rank - src) % 4
        if d == 0:
            works = [self._xchg(self.right, flat, None), self._xchg(self.left, flat, None)]
        elif d == 1:      # next to the source on its right: also hands it on to the rank opposite the source
            self._xchg(self.left, None, flat).wait()
            works = [self._xchg(self.right, flat, None)]
        elif d == 3:
            works = [self._xchg(self.right, None, flat)]
        else:
            works = [self._xchg(self.left, None, flat)]
        for w in works:
            w.wait()


class _Relay:
    """One relayed all-to-all. Stage 1 is on the wire as soon as this exists; stage 2 forwards what stage 1
    brought in, on the other cable (another NCCL stream), so it is issued in wait() after stage 1 has landed."""

    def __init__(self, ring, out, inp, sizes):
        r, left, right, opp = ring.rank, ring.left, ring.right, ring.opp
        in_off = _prefix([sizes[r][j] for j in range(4)])
        out_off = _prefix([sizes[j][r] for j in range(4)])

        def iblk(j):
            return inp[in_off[j]:in_off[j] + sizes[r][j]]

        def oblk(j):
            return out[out_off[j]:out_off[j] + sizes[j][r]]

        oblk(r).copy_(iblk(r))
        h_mine = sizes[r][opp] // 2            # mine for the opposite rank: first half by the right, the rest by the left
        h_lr = sizes[left][right] // 2         # left -> right, first half comes to me, to hand on to the right
        n_rl = sizes[right][left]
        h_rl = n_rl // 2                       # right -> left, second half comes to me, to hand on to the left
        h_or = sizes[opp][r] // 2              # opposite -> me: first half from the left, the rest from the right
        self.relay_a = torch.empty(h_lr, dtype=inp.dtype, device=inp.device)
        self.relay_b = torch.empty(n_rl - h_rl, dtype=inp.dtype, device=inp.device)
        mine_opp, self.from_opp, self.h_or = iblk(opp), oblk(opp), h_or
        self.ring, self.keep = ring, (inp, out)
        # per cable, both ends: the direct blocks, then the relayed ones, then stage 2
        self.works = [w for w in (
            ring._xchg(right, iblk(right), oblk(right)),
            ring._xchg(right, mine_opp[:h_mine], self.relay_b),
            ring._xchg(left, iblk(left), oblk(left)),
            ring._xchg(left, mine_opp[h_mine:], self.relay_a),
        ) if w is not None]
        self.done = False

    def wait(self):
        if self.done:
            return True
        for w in self.works:
            w.wait()
        ring = self.ring
        stage2 = [w for w in (
            ring._xchg(ring.right, self.relay_a, self.from_opp[self.h_or:]),
            ring._xchg(ring.left, self.relay_b, self.from_opp[:self.h_or]),
        ) if w is not None]
        for w in stage2:
            w.wait()
        self.works, self.keep, self.relay_a, self.relay_b, self.done = [], None, None, None, True
        return True
