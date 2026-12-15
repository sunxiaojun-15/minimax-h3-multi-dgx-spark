"""Rank-0 side of the MiniMax-H3 Ulysses sequence-parallel group（2 台版、2026-10-28 に 4 台の輪にも対応）.

4 台（world=4）は rank を輪の順（0=head、以下輪をたどって 1, 2, 3）に並べ、TCPStore と gloo は 4 台全部が届く
管理用 LAN（master_addr＝head の管理用 LAN の IP）で開く。all-to-all は ring_a2a の中継つき版。

Rank 0 is the ComfyUI process itself (head). Ranks 1..P-1 are worker processes on
other hosts, started by hand with sp_worker.py; they hold only the DiT and do nothing
but sequence-parallel forwards. The head opens a TCPStore at master_addr:master_port
and waits (MINIMAX_SP_STARTUP_TIMEOUT) for the workers to join.

Per step, rank 0 broadcasts a small metadata dict over the Gloo control group and
the input tensors over a dedicated NCCL group, then all ranks run the identical
sp_forward. State is sent every step on purpose: no cross-step caching means no
cache-invalidation class of bugs.

buqi 版からの変更: 子プロセスの spawn をやめ、起動情報（重みの道・dtype・ComfyUI の実行引数・
attention backend）を gloo で worker に送る。LoRA の patch はバイト列で送る（sp_patches）。
"""

import atexit
import json
import logging
import os
import time
from datetime import timedelta

import torch
import torch.distributed as dist

import comfy.model_management
from comfy.cli_args import args as comfy_args

from . import sp_forward as spf
from . import sp_comm
from . import sp_patches as patch_sync

REF_META_KEYS = ("kind", "latent_h", "latent_w", "latent_t", "ref_audio_t")
TO_WORKER_OPTIONS = ("minimax_h3_sigma_shift_video", "minimax_h3_sigma_shift_audio", "prefetch_dynamic_vbars")
RUNTIME_KEYS = ("force_fp16", "fp16_unet", "fp32_unet", "bf16_unet", "disable_dynamic_vram",
                "disable_comfy_compiler", "disable_cuda_graphs", "use_pytorch_cross_attention",
                "use_ck_attention", "disable_triton_backend", "highvram", "lowvram", "reserve_vram",
                "vram_headroom", "disable_nvml_pressure", "disable_pinned_memory", "fast_disk")

_GROUPS = {}
CONFIG_KEY = "minimax_sp/config"


def positive_timeout(name, default):
    value = os.environ.get(name, str(default))
    try:
        seconds = int(value)
    except ValueError as exc:
        raise ValueError(f"{name} must be a positive integer number of seconds, got {value!r}") from exc
    if seconds <= 0:
        raise ValueError(f"{name} must be a positive integer number of seconds, got {value!r}")
    return timedelta(seconds=seconds)


def tensor_meta(t):
    if t is None:
        return None
    return {"shape": list(t.shape), "dtype": str(t.dtype).replace("torch.", "")}


def forward_tensor_metadata(meta):
    tensors = [meta["video"], meta["audio"], meta["timestep"], meta["context"], meta["tags"]]
    tensors += meta["cond_video"]
    tensors += meta["cond_audio"]
    tensors += [meta["sample_sigmas"], meta["denoise_mask"], meta["audio_denoise_mask"]]
    return tensors


def forward_status(meta, ready=True, error=None):
    metadata = forward_tensor_metadata(meta)
    status = {
        "ready": ready,
        "operation_id": meta["operation_id"],
        "tensor_count": sum(item is not None for item in metadata),
        "tensor_metadata": metadata,
    }
    if error is not None:
        status["error"] = str(error)
    return status


def validate_forward_status(expected, replies):
    problems = []
    for rank, reply in enumerate(replies):
        if not isinstance(reply, dict):
            problems.append(f"rank {rank} returned {reply!r}")
            continue
        if reply.get("ready") is not True:
            problems.append(f"rank {rank} is not ready: {reply.get('error', reply)!r}")
            continue
        for key in ("operation_id", "tensor_count", "tensor_metadata"):
            if reply.get(key) != expected[key]:
                problems.append(f"rank {rank} {key} differs")
    if problems:
        raise RuntimeError("MiniMax SP forward control-plane mismatch before tensor collectives: " + "; ".join(problems))


def validate_operation_id(operation_id, previous):
    expected = previous + 1
    if operation_id != expected:
        raise RuntimeError(f"MiniMax SP worker expected operation_id {expected}, got {operation_id}")


def startup_probe(rank, world, tensor_pg, device):
    try:
        reduced = torch.tensor([rank + 1], dtype=torch.float32, device=device)
        if not isinstance(tensor_pg, sp_comm.RingPairs):   # the pair fabric checked each cable when it opened
            dist.all_reduce(reduced, group=tensor_pg)
        else:
            reduced.fill_(world * (world + 1) / 2)
        expected_sum = world * (world + 1) / 2
        if reduced.item() != expected_sum:
            raise RuntimeError(f"all_reduce returned {reduced.item()}, expected {expected_sum}")

        source = torch.arange(world, dtype=torch.int64, device=device) + rank * world
        received = torch.empty_like(source)
        if world == 4:   # 4 台の輪：向かいの台とは直接つながらないので、中継つき all-to-all で確かめる
            from .ring_a2a import relay_all_to_all
            relay_all_to_all(received, source, [[1] * world for _ in range(world)], rank, tensor_pg)
        else:
            dist.all_to_all_single(received, source, group=tensor_pg)
        expected = torch.arange(world, dtype=torch.int64, device=device) * world + rank
        if not torch.equal(received, expected):
            raise RuntimeError(f"all_to_all_single returned {received.tolist()}, expected {expected.tolist()}")
    except Exception as exc:
        raise RuntimeError(
            "MiniMax SP NCCL startup probe failed; check NCCL_IB_HCA/NCCL_SOCKET_IFNAME on both hosts "
            f"and NCCL logs (set NCCL_DEBUG=INFO): {exc}") from exc


def alloc_from_meta(meta, device):
    if meta is None:
        return None
    return torch.empty(meta["shape"], dtype=getattr(torch, meta["dtype"]), device=device)


def build_meta(x, timestep, context, transformer_options, payload):
    payload = payload or {}
    cond_v = payload.get("cond_video_latents", []) or []
    cond_a = payload.get("cond_audio_latents", []) or []
    tags = payload.get("text_token_tags")
    return {
        "op": "forward",
        "video": tensor_meta(x[0]),
        "audio": tensor_meta(x[1]),
        "timestep": tensor_meta(timestep),
        "context": tensor_meta(context),
        "tags": tensor_meta(tags),
        "cond_video": [tensor_meta(t) for t in cond_v],
        "cond_audio": [tensor_meta(t) for t in cond_a],
        "sample_sigmas": tensor_meta(transformer_options.get("sample_sigmas")),
        "keyframes": [{"resolved_frame_index": kf["resolved_frame_index"]}
                      for kf in (payload.get("keyframes") or [])] or None,
        "refs": [{k: r[k] for k in REF_META_KEYS if k in r}
                 for r in (payload.get("refs") or [])] or None,
        "frame_count": payload.get("frame_count"),
        "seed": payload.get("seed", 0),
        "visual_cond_noise_aug": payload.get("visual_cond_noise_aug", spf.VISUAL_COND_TIMESTEP),
        "audio_cond_noise_aug": payload.get("audio_cond_noise_aug", spf.AUDIO_COND_TIMESTEP),
        "options": {k: transformer_options[k] for k in TO_WORKER_OPTIONS if k in transformer_options},
        "attention_override": spf.attention_override_name(transformer_options),
        "layout": payload.get("layout") or spf.PackedLayout(
            context.shape[1], x[0].shape[2], (x[0].shape[3]+1)//2*2,
            (x[0].shape[4]+1)//2*2, x[1].shape[-1],
            keyframes=payload.get("keyframes"), refs=payload.get("refs")),
    }


def payload_from_meta(meta, tensors):
    p = {
        "layout": meta["layout"],
        "seed": meta["seed"],
        "visual_cond_noise_aug": meta["visual_cond_noise_aug"],
        "audio_cond_noise_aug": meta["audio_cond_noise_aug"],
    }
    if meta["keyframes"]:
        p["keyframes"] = meta["keyframes"]
    if meta["refs"]:
        p["refs"] = meta["refs"]
    if meta["frame_count"] is not None:
        p["frame_count"] = meta["frame_count"]
    if tensors["tags"] is not None:
        p["text_token_tags"] = tensors["tags"]
    if tensors["cond_video"]:
        p["cond_video_latents"] = tensors["cond_video"]
    if tensors["cond_audio"]:
        p["cond_audio_latents"] = tensors["cond_audio"]
    return p


def ordered_tensors(x, timestep, context, transformer_options, payload):
    payload = payload or {}
    out = [x[0], x[1], timestep, context, payload.get("text_token_tags")]
    out += list(payload.get("cond_video_latents", []) or [])
    out += list(payload.get("cond_audio_latents", []) or [])
    out.append(transformer_options.get("sample_sigmas"))
    return out


def runtime_options():
    out = {}
    for k in RUNTIME_KEYS:
        if hasattr(comfy_args, k):
            out[k] = getattr(comfy_args, k)
    return out


class SPGroup:
    def __init__(self, world, unet_name, weight_dtype, master_addr, master_port, unet_path):
        if dist.is_initialized():
            raise RuntimeError("MiniMax SP cannot adopt an existing process group; use a separate ComfyUI process")
        self.world = world
        self.unet_name = unet_name
        self.n_forward = 0
        self.operation_id = 0
        self.patch_uuid = None
        self.patches_ready = False
        self.verify_pending = False
        self.control_pg = None
        self.tensor_pg = None
        self.store = None
        self._owns_default_pg = False
        self.startup_timeout = positive_timeout("MINIMAX_SP_STARTUP_TIMEOUT", 300)
        self.collective_timeout = positive_timeout("MINIMAX_SP_COLLECTIVE_TIMEOUT", 120)
        try:
            self._start(world, unet_name, weight_dtype, master_addr, master_port, unet_path)
        except (Exception, comfy.model_management.InterruptProcessingException):
            self.destroy()
            raise

    def _start(self, world, unet_name, weight_dtype, master_addr, master_port, unet_path):
        os.environ.setdefault("TORCH_NCCL_ASYNC_ERROR_HANDLING", "1")
        os.environ.setdefault("TORCH_NCCL_BLOCKING_WAIT", "1")
        logging.info(f"[minimax_sp] opening TCPStore {master_addr}:{master_port}, waiting up to "
                     f"{int(self.startup_timeout.total_seconds())}s for {world - 1} remote worker(s)")
        # A fresh store avoids reusing stale rendezvous keys after cancellation.
        self.store = dist.TCPStore(master_addr, int(master_port), world, True,
                                   timeout=self.startup_timeout, wait_for_workers=False)
        # 起動情報は gloo より先に TCPStore の鍵で渡す（worker は CUDA に触る前に読める）
        config = {"unet_path": unet_path, "unet_name": unet_name,
                  "weight_dtype": weight_dtype, "runtime": runtime_options(),
                  "startup_timeout": int(self.startup_timeout.total_seconds()),
                  "collective_timeout": int(self.collective_timeout.total_seconds())}
        self.store.set(CONFIG_KEY, json.dumps(config).encode("utf-8"))
        dist.init_process_group("gloo", store=self.store, rank=0, world_size=world,
                                timeout=self.startup_timeout)
        self._owns_default_pg = True
        self.control_pg = dist.group.WORLD
        self.tensor_pg = sp_comm.open_tensor_group(0, world, self.collective_timeout)
        logging.info("[minimax_sp] process groups up, waiting for workers to load weights...")
        loaded = [None] * world
        dist.all_gather_object(loaded, {"loaded": True}, group=self.control_pg)
        if any(reply != {"loaded": True} for reply in loaded):
            raise RuntimeError(f"MiniMax SP worker load failed: {loaded}")
        self._startup_probe()
        logging.info(f"[minimax_sp] all {world} ranks ready")
        atexit.register(self.shutdown)

    def _startup_probe(self):
        startup_probe(0, self.world, self.tensor_pg, torch.device("cuda", torch.cuda.current_device()))

    def check_alive(self):
        # 別ホストの worker は poll できない。落ちていれば次の集合通信が timeout で失敗する。
        return

    def sync_patches(self, patcher):
        self.patches_ready = False
        self.check_alive()
        version = patch_sync.patch_version(patcher)
        try:
            dist.broadcast_object_list([{"op": "prepare", "memory_required": patch_sync.memory_budget(patcher),
                                         "version": version}], src=0, group=self.control_pg)
            ready = [None] * self.world
            dist.all_gather_object(ready, {"ready": True}, group=self.control_pg)
            if any(reply != {"ready": True} for reply in ready):
                raise RuntimeError(f"MiniMax SP worker preparation failed: {ready}")
            if version != self.patch_uuid:
                t0 = time.perf_counter()
                with patch_sync.export_patches(patcher) as manifest:
                    dist.broadcast_object_list([manifest.message()], src=0, group=self.control_pg)
                    replies = [None] * self.world
                    dist.all_gather_object(replies, manifest.ready(0), group=self.control_pg)
                    patch_sync.validate_replies(manifest, replies, self.world)
                    size = len(manifest.blob)
                self.patch_uuid = version
                self.verify_pending = os.environ.get("MINIMAX_SP_VERIFY") == "1"
                logging.info("[minimax_sp] all ranks acknowledged %d patched keys, %.1f MB, sha256=%s, %.1fs",
                             len(manifest.keys), size / 2**20, manifest.sha256, time.perf_counter() - t0)
            self.patches_ready = True
        except (Exception, comfy.model_management.InterruptProcessingException):
            self.destroy()
            raise

    def forward(self, dit, x, timestep, context, transformer_options, payload,
                denoise_mask=None, audio_denoise_mask=None):
        self.check_alive()
        if not self.patches_ready:
            raise RuntimeError("MiniMax SP denoise prohibited: patches have not been acknowledged")
        spf.validate_transformer_options(transformer_options)
        profile = os.environ.get("MINIMAX_SP_PROFILE")
        try:
            t_disp = time.perf_counter()
            meta = build_meta(x, timestep, context, transformer_options, payload)
            meta["operation_id"] = self.operation_id + 1
            meta["denoise_mask"] = tensor_meta(denoise_mask)
            meta["audio_denoise_mask"] = tensor_meta(audio_denoise_mask)
            dist.broadcast_object_list([meta], src=0, group=self.control_pg)
            expected = forward_status(meta)
            replies = [None] * self.world
            dist.all_gather_object(replies, expected, group=self.control_pg)
            validate_forward_status(expected, replies)
            self.operation_id = meta["operation_id"]
            t_meta = time.perf_counter()
            device = x[0].device
            if transformer_options.get("sample_sigmas") is not None:
                transformer_options["sample_sigmas"] = transformer_options["sample_sigmas"].to(device)
            for t in [*ordered_tensors(x, timestep, context, transformer_options, payload), denoise_mask, audio_denoise_mask]:
                if t is not None:
                    sp_comm.broadcast(t.to(device).contiguous(), 0, self.tensor_pg)
            if profile:
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            out = spf.sp_forward(dit, x, timestep, context, transformer_options, payload,
                                 0, self.world, self.tensor_pg, denoise_mask, audio_denoise_mask)
            if self.verify_pending:
                # Verification only: compare the actual loaded ranks to native H3 before accepting a step.
                reference = type(dit)._forward(dit, x, timestep, context, transformer_options.copy(),
                                                minimax_payload=payload, denoise_mask=denoise_mask,
                                                audio_denoise_mask=audio_denoise_mask)
                for label, actual, expected in zip(("video", "audio"), out, reference):
                    delta = (actual.float() - expected.float()).abs().max().item()
                    relative = delta / max(expected.float().abs().max().item(), 1e-12)
                    logging.info("[minimax_sp][verify] %s max_abs=%.8g relative=%.8g", label, delta, relative)
                    if not torch.isfinite(actual).all() or not torch.isfinite(expected).all() or relative > 1e-3:
                        raise RuntimeError(f"[minimax_sp] {label} differs from native H3: relative={relative}")
                self.verify_pending = False
            if profile:
                torch.cuda.synchronize()
                logging.info(f"[minimax_sp][profile] step {self.n_forward}: "
                             f"meta_bcast={1000 * (t_meta - t_disp):.1f}ms "
                             f"tensor_bcast={1000 * (t0 - t_meta):.1f}ms "
                             f"sp_forward={1000 * (time.perf_counter() - t0):.1f}ms")
                self.n_forward += 1
            return out
        except comfy.model_management.InterruptProcessingException:
            logging.info("[minimax_sp] forward cancelled; rebuilding the group on the next prompt")
            self.destroy()
            raise
        except Exception as exc:
            logging.error("[minimax_sp] forward failed; rebuilding the group on the next prompt: %s", exc)
            self.destroy()
            raise

    def destroy(self):
        # Do not broadcast shutdown into a failed collective.
        self.patches_ready = False
        atexit.unregister(self.shutdown)
        tensor_pg = getattr(self, "tensor_pg", None)
        control_pg = getattr(self, "control_pg", None)
        owns_default = getattr(self, "_owns_default_pg", False)
        initialized = dist.is_initialized()
        try:
            if initialized and tensor_pg is not None:
                sp_comm.destroy(tensor_pg)
        finally:
            self.tensor_pg = None
            try:
                if initialized and owns_default and control_pg is not None:
                    dist.destroy_process_group(control_pg)
            finally:
                self.control_pg = None
                self._owns_default_pg = False
                self.store = None
                for key, group in list(_GROUPS.items()):
                    if group is self:
                        del _GROUPS[key]

    def shutdown(self):
        if self.control_pg is None:
            return
        try:
            dist.broadcast_object_list([{"op": "shutdown"}], src=0, group=self.control_pg)
        except Exception:
            pass
        self.destroy()


def active_group():
    """The SP group currently running, if any. Only one exists per process."""
    return next(iter(_GROUPS.values()), None)


def get_group(world, unet_name, weight_dtype, master_addr, master_port, unet_path=None):
    key = (world, unet_name, weight_dtype, master_addr, int(master_port))
    if key not in _GROUPS:
        if _GROUPS:
            raise RuntimeError("[minimax_sp] a different SP group is already running; restart ComfyUI "
                               f"to change it (active: {list(_GROUPS)[0]})")
        if unet_path is None:
            raise ValueError("[minimax_sp] unet_path must be provided for a new SP group")
        _GROUPS[key] = SPGroup(world, unet_name, weight_dtype, master_addr, master_port, unet_path)
    return _GROUPS[key]
