# Copyright (c) 2025-2026 SandAI. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Static-shape context parallelism: one dist-attn runtime for every mask of a shape, for CUDA graphs.

A dist-attn runtime built for a mask (``magi_attn_flex_key``) has metadata that depends on that mask:
the FFA ranges of the host and the remote stage, how many remote K/V tokens a rank fetches and the
group-cast splits that fetch them. A CUDA graph bakes all of that in, so a graph captured with one
mask cannot replay another. ``StaticCPRuntime`` turns every per-mask quantity into data:

* Its runtime is the plan of a FULL mask, so its remote K/V buffer holds every remote token. With the
  all-to-all-v group cast every remote token is also sent, with fixed splits (worst-case traffic,
  ``(cp - 1) / cp`` of K and V per call). With native group collectives
  (``MAGI_ATTENTION_NATIVE_GRPCOLL=1``) a rank sends only the tokens the mask needs: which ones is
  per-mask device data (``is_token_in_rank``, ``num_tokens_per_rank``) the kernels read on the GPU,
  and the received tokens land in the fixed buffer in source-rank order.
* The FFA range tables of both stages have a fixed capacity (``max_ranges``), padded with empty
  ``[0, 0]`` ranges, and the flags derived from the ranges are fixed to values right for any ranges
  (no stage is skipped, the forward reduces atomically). The ranges may cover the same q rows several
  times in one stage, so the forward runs in FFA's deterministic mode: the same inputs give the same
  bits on every call, as with the per-mask plan.
* ``prepare`` plans a mask on the host without communication: the dispatch solver picks every rank's
  chunks (the same chunks ``magi_attn_flex_key`` would give it), and ``static_cp_ranges`` cuts the mask
  into FFA ranges over this rank's chunks (host stage) and over the remote K/V buffer (remote stage).
* ``load`` copies a mask's metadata into the runtime. ``calc_attn`` loads before the forward and before
  the backward, so several masks can be in flight on one runtime (a pipeline), except while a CUDA
  graph is being captured: the replayer then loads before each forward and each backward replay.

Example::

    rt = StaticCPRuntime(total_seqlen, num_heads_q=..., num_heads_kv=..., head_dim=..., cp_group=group)
    position_ids, meta = rt.prepare(q_ranges, k_ranges, attn_mask_type)  # host, per microbatch
    local_q = global_q[position_ids]  # (and k, v): this rank's tokens, in this local order
    out, attn_meta = rt.calc_attn(local_q, local_k, local_v, meta, softmax_scale=scale)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
import torch.distributed as dist

from magi_attention import env
from magi_attention.common import AttnForwardMeta, AttnRanges
from magi_attention.common.enum import AttnMaskType, MagiAttentionKernelBackend
from magi_attention.config import DispatchConfig, DistAttnConfig, OverlapConfig
from magi_attention.dist_attn_runtime_mgr import (
    DistAttnRuntimeMgr,
    init_dist_attn_runtime_mgr,
)
from magi_attention.meta._make_dispatch_meta import make_dispatch_meta_from_qk_ranges
from magi_attention.utils import wrap_to_list

# FFA reads up to this many rows past the end of a ranges tensor before checking the count (upstream
# fwd tile scheduler); the tables keep that many zero rows after them.
_RANGES_SLACK_ROWS = 32
_STAGES = ("host", "remote")


@dataclass(frozen=True)
class StaticCPMeta:
    """One mask for a ``StaticCPRuntime``: ``ranges[s]`` are stage s's (host, remote) FFA ranges, rows
    ``(q_start, q_end, k_start, k_end, mask_type)`` padded with zeros to the runtime's capacity. With
    native group collectives also what this rank sends: ``is_token_in_rank`` (per split-alignment unit
    of local tokens, per rank) and ``num_tokens_per_rank`` (units)."""

    ranges: torch.Tensor  # [2, max_ranges, 5] int32
    num_ranges: tuple[int, int]
    is_token_in_rank: torch.Tensor | None = None  # [local_units, cp_size] bool
    num_tokens_per_rank: torch.Tensor | None = None  # [cp_size] int32
    num_remote_tokens: int = 0  # remote K/V tokens this rank receives for the mask


class StaticCPRuntime:
    """One dist-attn runtime for every mask of a shape; see the module docstring.

    Args:
        total_seqlen: the sequence length (q and k are the same source); a multiple of
            ``cp_size * chunk_size`` (no padding).
        num_heads_q, num_heads_kv, head_dim: the attention shape.
        cp_group: the context-parallel group (two ranks or more, intranode, overlap degree 1).
        max_ranges: the capacity of each stage's FFA range table.
        chunk_size: the dispatch chunk; capped like ``magi_attn_flex_key`` caps it
            (``MAGI_ATTENTION_MIN_CHUNKS_PER_RANK``). Defaults to that cap.
        dispatch_config: the dispatch algorithm (``MinHeapDispatchAlg`` by default, as in the key API).

    The group collective follows ``MAGI_ATTENTION_NATIVE_GRPCOLL`` like any runtime: the all-to-all-v
    group cast always moves every remote token; native group collectives move only the tokens the mask
    needs (into a receive buffer sized for every remote token), driven by per-mask device tensors.
    """

    def __init__(
        self,
        total_seqlen: int,
        *,
        num_heads_q: int,
        num_heads_kv: int,
        head_dim: int,
        cp_group: dist.ProcessGroup,
        max_ranges: int = 256,
        chunk_size: int | None = None,
        dispatch_config: DispatchConfig | None = None,
    ) -> None:
        if env.comm.is_hierarchical_comm_enable() or env.comm.is_qo_comm_enable():
            raise NotImplementedError(
                "StaticCPRuntime supports neither hierarchical nor qo communication"
            )
        backend = env.general.kernel_backend()
        if backend is not MagiAttentionKernelBackend.FFA:
            # a mask lives in the FFA range tables; the other backends read the AttnArg's ranges,
            # which stay the full mask's, so they would silently attend everything
            raise NotImplementedError(
                "StaticCPRuntime holds a mask in the FFA range tables, which the "
                f"{backend.value} backend does not read"
            )
        if env.general.is_range_merge_enable():
            # range merging gives the AttnArg merged range tables with their own extra keys, which
            # the static tables below replace
            raise NotImplementedError(
                "StaticCPRuntime holds its own FFA range tables: unset MAGI_ATTENTION_RANGE_MERGE"
            )
        self.native = env.comm.is_native_grpcoll_enable()
        self.total_seqlen = total_seqlen
        self.cp_size = dist.get_world_size(cp_group)
        self.cp_rank = dist.get_rank(cp_group)
        if self.cp_size == 1:
            raise NotImplementedError(
                "StaticCPRuntime needs a cp group of two ranks or more: at cp 1 there is no remote "
                "stage to make static, and the dispatch meta takes a shortcut with one chunk"
            )
        if self.native and self.cp_size > 8:
            raise NotImplementedError(
                "StaticCPRuntime's native group collectives are intranode only"
            )
        self.max_ranges = max_ranges
        self.num_heads_kv, self.head_dim = num_heads_kv, head_dim
        self.device = torch.device("cuda", torch.cuda.current_device())
        auto_chunk = -(
            -total_seqlen // (env.general.min_chunks_per_rank() * self.cp_size)
        )
        self.chunk_size = (
            min(auto_chunk, chunk_size) if chunk_size is not None else auto_chunk
        )
        if total_seqlen % (self.cp_size * self.chunk_size) != 0:
            raise ValueError(
                f"total_seqlen {total_seqlen} must be a multiple of cp_size * chunk_size "
                f"= {self.cp_size} * {self.chunk_size}"
            )
        self.local_seqlen = total_seqlen // self.cp_size
        base = dispatch_config or DispatchConfig()
        self.dispatch_config = DispatchConfig(
            chunk_size=self.chunk_size, uneven_shard=False, alg=base.alg
        )
        # The full mask. Built straight from the runtime-manager factory: no key, nothing in the
        # runtime cache that another plan could pick up.
        self.runtime_mgr: DistAttnRuntimeMgr = init_dist_attn_runtime_mgr(
            q_ranges=AttnRanges.from_ranges([[0, total_seqlen]]),
            k_ranges=AttnRanges.from_ranges([[0, total_seqlen]]),
            attn_mask_type=[AttnMaskType.FULL],
            total_seqlen_q=total_seqlen,
            total_seqlen_k=total_seqlen,
            num_heads_q=num_heads_q,
            num_heads_kv=num_heads_kv,
            head_dim=head_dim,
            chunk_size=self.chunk_size,
            cp_group=cp_group,
            dist_attn_config=DistAttnConfig(
                dispatch_config=self.dispatch_config,
                overlap_config=OverlapConfig(degree=1),
            ),
        )
        runtime = self.runtime_mgr.dist_attn_runtime
        if runtime.overlap_degree != 1 or runtime.is_asymmetric_kv:
            raise NotImplementedError(
                f"StaticCPRuntime needs overlap degree 1 and symmetric K/V (got overlap "
                f"{runtime.overlap_degree}, asymmetric {runtime.is_asymmetric_kv})"
            )
        self._kv_arg = runtime.comm_meta.kv_group_collective_args_list[0]
        self.unit = 1
        if self.native:
            # Native group cast: send units of `split_alignment` tokens; the receive buffer stays
            # sized for every remote token, and arrives in source-rank order, each source's tokens in
            # its local order (the identity post-permutation below; checked in _remote_layout).
            self.unit = self._kv_arg.split_alignment
            if self.chunk_size % self.unit != 0:
                raise ValueError(
                    f"chunk_size {self.chunk_size} must be a multiple of the native split alignment {self.unit}"
                )
            cast = self._kv_arg.to_group_cast_args()
            self._native_meta = cast["native_group_cast_meta_dict"]
            self._native_handles = cast["native_grpcoll_handle_dict"]
            # the buffer is filled up to the mask's own count only
            runtime.zero_init_remote_kv = True
            post_perm_idx = self._native_meta["post_perm_idx"]
            post_perm_idx.copy_(
                torch.arange(post_perm_idx.numel(), device=post_perm_idx.device)
            )
        elif not runtime.concat_kv:
            raise NotImplementedError("StaticCPRuntime's a2a-v path needs fused K/V")
        self._remote_src, self._remote_row = self._remote_layout()
        self._tables: list[dict[str, torch.Tensor]] = []
        calc = runtime.calc_meta
        for arg in (calc.local_attn_arg, calc.remote_attn_args_list[0]):
            table = {
                "q_ranges": self._zeros(max_ranges, 2),
                "k_ranges": self._zeros(max_ranges, 2),
                "attn_type_map": self._zeros(max_ranges),
            }
            arg.ffa_fwd_args_dict = dict(table)
            arg.ffa_bwd_args_dict = dict(table)
            arg.skip_attn_fwd = arg.skip_attn_bwd = False
            arg.disable_fwd_atomic_reduction = False
            # the full mask's k ranges may be non-overlapping and sorted while a mask's are not
            arg.disable_bwd_dkv_atomic_reduction = False
            self._tables.append(table)
        # several ranges of a stage can write the same q rows: reduce them in a fixed order
        runtime.deterministic_fwd = True

    def _zeros(self, rows: int, *shape: int) -> torch.Tensor:
        """Zero int32 rows inside a buffer with ``_RANGES_SLACK_ROWS`` zero rows after them."""
        buf = torch.zeros(
            rows + _RANGES_SLACK_ROWS, *shape, dtype=torch.int32, device=self.device
        )
        return buf[:rows]

    def _remote_layout(self) -> tuple[np.ndarray, np.ndarray]:
        """(source rank, source local row) of every row of the full mask's remote K/V buffer, found by
        casting row ids once. a2a-v: every remote row exactly once, in any order. Native: in
        source-rank order, each source's rows in local order (what ``prepare`` assumes).
        """
        n = self.local_seqlen
        runtime = self.runtime_mgr.dist_attn_runtime
        ids = self.cp_rank * n + torch.arange(n, device=self.device)
        if self.native:
            # K/V-shaped bf16 rows (the kernels' alignment), the id in base-256 digits: bf16 holds
            # integers exactly only up to 256, so two digits would stop being exact at 65792 and
            # the check below would fail on a long sequence. Three reach 2**24.
            if self.head_dim < 3:
                raise NotImplementedError(
                    f"StaticCPRuntime's native layout check needs head_dim >= 3, got {self.head_dim}"
                )
            kv = torch.zeros(
                n,
                self.num_heads_kv,
                self.head_dim,
                dtype=torch.bfloat16,
                device=self.device,
            )
            kv[:, 0, 0] = (ids // 65536).to(torch.bfloat16)
            kv[:, 0, 1] = (ids // 256 % 256).to(torch.bfloat16)
            kv[:, 0, 2] = (ids % 256).to(torch.bfloat16)
            work, buffer = runtime._fetch_remote_kv(local_kv=(kv, kv), overlap_stage=0)
            received_k = work.wait_post_process(buffer)[0]
            k_ids = (
                received_k[:, 0, 0].float() * 65536
                + received_k[:, 0, 1].float() * 256
                + received_k[:, 0, 2].float()
            ).long()
        else:
            fused = ids.to(torch.float32).view(n, 1, 1)
            work, buffer = runtime._fetch_remote_kv(
                local_kv=torch.cat([fused, fused]), overlap_stage=0
            )
            received = work.wait_post_process(buffer)
            k_ids = received[: received.shape[0] // 2].view(-1).long()
        k_ids = k_ids.cpu().numpy()
        expected = np.array(
            [
                s * n + r
                for s in range(self.cp_size)
                if s != self.cp_rank
                for r in range(n)
            ]
        )
        found = k_ids if self.native else np.sort(k_ids)
        if not np.array_equal(found, expected):
            raise RuntimeError(
                "the full mask's remote K/V buffer is not every remote row once"
                + (" in source-rank, local order" if self.native else "")
            )
        return k_ids // n, k_ids % n

    def prepare(
        self,
        q_ranges: AttnRanges | list[list[int]],
        k_ranges: AttnRanges | list[list[int]],
        attn_mask_type: AttnMaskType | str | list[AttnMaskType | str],
    ) -> tuple[torch.Tensor, StaticCPMeta]:
        """Plan a mask (full and causal blocks) on the host, without communication. Returns this rank's
        global token positions (int64, host, in the local order the inputs must be in) and the mask's
        metadata (on this device). Every rank of the CP group calls it with the same mask.
        """
        q_ranges = (
            q_ranges
            if isinstance(q_ranges, AttnRanges)
            else AttnRanges.from_ranges(q_ranges)
        )
        k_ranges = (
            k_ranges
            if isinstance(k_ranges, AttnRanges)
            else AttnRanges.from_ranges(k_ranges)
        )
        types = [
            AttnMaskType(t)
            for t in wrap_to_list(attn_mask_type, broadcast_to_length=q_ranges.size)
        ]
        if any(t not in (AttnMaskType.FULL, AttnMaskType.CAUSAL) for t in types):
            raise NotImplementedError(
                "StaticCPRuntime plans full and causal blocks only"
            )
        blocks = np.array(
            [
                (q.start, q.end, k.start, k.end, int(t == AttnMaskType.CAUSAL))
                for q, k, t in zip(q_ranges, k_ranges, types)
            ],
            dtype=np.int64,
        ).reshape(-1, 5)
        dispatch_meta_q, _ = make_dispatch_meta_from_qk_ranges(
            q_ranges=q_ranges,
            k_ranges=k_ranges,
            attn_mask_type=types,
            total_seqlen_q=self.total_seqlen,
            total_seqlen_k=self.total_seqlen,
            chunk_size=self.chunk_size,
            cp_size=self.cp_size,
            cp_rank=self.cp_rank,
            dispatch_config=self.dispatch_config,
            is_same_source=True,
            is_q_permutable=True,
            is_k_permutable=True,
        )
        # the meta's own chunk size, not ours: the solver is free to express its partitions in
        # another one (its cp1 shortcut makes the whole sequence one chunk)
        chunk = dispatch_meta_q.chunk_size
        chunk_starts = [
            np.asarray(p, dtype=np.int64) * chunk for p in dispatch_meta_q.partitions
        ]
        positions = np.stack(
            [
                np.repeat(cs, chunk) + np.tile(np.arange(chunk), len(cs))
                for cs in chunk_starts
            ]
        )  # [cp, local]: local row -> global position
        host_segments = [
            (i * chunk, int(start), chunk)
            for i, start in enumerate(chunk_starts[self.cp_rank])
        ]
        native = {}
        if self.native:
            # which units of local rows each rank's queries need, then this rank's receive layout:
            # sources in rank order, each source's needed units in its local order
            units = self.local_seqlen // self.unit
            needed = np.stack(
                [self._keys_needed(blocks, positions[r]) for r in range(self.cp_size)]
            )  # [cp (reader), T]
            unit_needed = (
                needed[:, positions]
                .reshape(self.cp_size, self.cp_size, units, self.unit)
                .any(-1)
            )  # [reader, source, unit]
            for r in range(self.cp_size):
                unit_needed[r, r] = False
            is_token_in_rank = unit_needed[:, self.cp_rank, :].T  # [unit, reader]
            rows = [
                (
                    s,
                    np.repeat(
                        np.flatnonzero(unit_needed[self.cp_rank, s]) * self.unit,
                        self.unit,
                    )
                    + np.tile(
                        np.arange(self.unit), int(unit_needed[self.cp_rank, s].sum())
                    ),
                )
                for s in range(self.cp_size)
                if s != self.cp_rank
            ]
            remote_positions = np.concatenate(
                [positions[s][r] for s, r in rows] or [np.zeros(0, dtype=np.int64)]
            )
            native = {
                "is_token_in_rank": torch.from_numpy(
                    np.ascontiguousarray(is_token_in_rank)
                ).to(self.device),
                "num_tokens_per_rank": torch.from_numpy(
                    is_token_in_rank.sum(0).astype(np.int32)
                ).to(self.device),
                "num_remote_tokens": int(remote_positions.size),
            }
        else:
            remote_positions = positions[self._remote_src, self._remote_row]
        remote_segments = _segments(remote_positions)
        tables = (
            static_cp_ranges(blocks, host_segments, host_segments),
            static_cp_ranges(blocks, host_segments, remote_segments),
        )
        host = torch.zeros(2, self.max_ranges, 5, dtype=torch.int32)
        for stage, rows_ in enumerate(tables):
            if len(rows_) > self.max_ranges:
                raise ValueError(
                    f"the {_STAGES[stage]} stage of this mask needs {len(rows_)} FFA ranges, "
                    f"the StaticCPRuntime holds {self.max_ranges}: raise max_ranges"
                )
            if rows_:
                host[stage, : len(rows_)] = torch.tensor(rows_, dtype=torch.int32)
        meta = StaticCPMeta(
            host.to(self.device), (len(tables[0]), len(tables[1])), **native
        )
        return torch.from_numpy(positions[self.cp_rank]), meta

    def _keys_needed(
        self, blocks: np.ndarray, reader_positions: np.ndarray
    ) -> np.ndarray:
        """Which global keys the queries at ``reader_positions`` attend to under ``blocks``."""
        needed = np.zeros(self.total_seqlen, dtype=bool)
        sorted_pos = np.sort(reader_positions)
        for qs, qe, ks, ke, kind in blocks.tolist():
            i = int(np.searchsorted(sorted_pos, qe)) - 1
            if i < 0 or sorted_pos[i] < qs:
                continue  # no query of the reader in this block
            hi = ke if kind == 0 else min(ke, int(sorted_pos[i]) + ke - qe + 1)
            if hi > ks:
                needed[ks:hi] = True
        return needed

    def load(self, meta: StaticCPMeta) -> None:
        """Make the runtime hold ``meta`` (copies on the current stream)."""
        for stage, table in enumerate(self._tables):
            rows = meta.ranges[stage]
            table["q_ranges"].copy_(rows[:, 0:2])
            table["k_ranges"].copy_(rows[:, 2:4])
            table["attn_type_map"].copy_(rows[:, 4])
        if self.native:
            assert (
                meta.is_token_in_rank is not None
                and meta.num_tokens_per_rank is not None
            )
            self._native_meta["is_token_in_rank"].copy_(meta.is_token_in_rank)
            self._native_meta["num_tokens_per_rank"].copy_(meta.num_tokens_per_rank)

    def calc_attn(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        meta: StaticCPMeta,
        softmax_scale: float | None = None,
        softcap: float = 0.0,
    ) -> tuple[torch.Tensor, AttnForwardMeta]:
        """Attention of this rank's tokens (``prepare``'s order) under ``meta``'s mask. Loads ``meta``
        before the forward and before the backward, unless a CUDA graph is being captured.
        """
        capturing = torch.cuda.is_current_stream_capturing()
        if not capturing:
            self.load(meta)
        if self.native:
            # No cached layout: the group cast recomputes it from the loaded tensors (on the GPU). The
            # backward's group reduce needs this call's handle, restored by _LoadBeforeBackward.
            self._native_handles["group_cast"] = None
        out, attn_meta = self.runtime_mgr.calc_attn(
            q, k, v, softmax_scale=softmax_scale, softcap=softcap
        )
        if not capturing and out.requires_grad:
            handle = self._native_handles["group_cast"] if self.native else None
            out = _LoadBeforeBackward.apply(out, self, meta, handle)
        return out, attn_meta


class _LoadBeforeBackward(torch.autograd.Function):
    """Identity on the attention output whose backward makes the runtime hold the call's mask (and,
    native, its group-cast handle) right before the attention backward runs."""

    @staticmethod
    def forward(
        ctx: Any,
        out: torch.Tensor,
        runtime: StaticCPRuntime,
        meta: StaticCPMeta,
        handle: Any,
    ) -> torch.Tensor:
        ctx.runtime, ctx.meta, ctx.handle = runtime, meta, handle
        return out.view_as(out)

    @staticmethod
    def backward(ctx: Any, grad: torch.Tensor) -> tuple[torch.Tensor, None, None, None]:
        ctx.runtime.load(ctx.meta)
        if ctx.runtime.native:
            # both keys: the backward's group reduce reads "group_reduce" out of this one dict, and
            # with the tail reduce hidden no group cast runs before it to rewrite it
            ctx.runtime._native_handles["group_cast"] = ctx.handle
            ctx.runtime._native_handles["group_reduce"] = ctx.handle
        return grad, None, None, None


def _segments(positions: np.ndarray) -> list[tuple[int, int, int]]:
    """(base, start, length) runs of rows whose global positions are consecutive."""
    if positions.size == 0:
        return []
    breaks = np.flatnonzero(np.diff(positions) != 1) + 1
    starts = np.concatenate([[0], breaks])
    ends = np.concatenate([breaks, [positions.size]])
    return [(int(a), int(positions[a]), int(b - a)) for a, b in zip(starts, ends)]


def static_cp_ranges(
    blocks: np.ndarray,
    q_segments: list[tuple[int, int, int]],
    k_segments: list[tuple[int, int, int]],
) -> list[tuple[int, int, int, int, int]]:
    """FFA ranges ``(q_start, q_end, k_start, k_end, type)`` of a mask restricted to query segments x
    key segments; ``blocks`` rows are ``(q_start, q_end, k_start, k_end, type)``, type 0 full, 1 causal.

    A segment ``(base, start, length)`` is ``length`` rows contiguous both in the tensor the kernel
    reads (from row ``base``) and in the sequence (from position ``start``). Causal is bottom-right
    aligned as in FFA (query q sees keys up to ``q + k_end - q_end``): a causal block cut to a segment
    pair splits into rows that see no key there (dropped), a causal diagonal and rows that see the
    whole key segment (full). Every (query, key) pair of the mask lands in exactly one range.

    The pieces are then merged in the kernel's coordinates (``_merge_ranges``), so that a query row
    is in as few ranges as the mask allows: e.g. one causal document gives one range per run of
    query rows, not one per (query chunk, key chunk) pair.
    """
    return _merge_ranges(_cut_ranges(blocks, q_segments, k_segments))


def _cut_ranges(
    blocks: np.ndarray,
    q_segments: list[tuple[int, int, int]],
    k_segments: list[tuple[int, int, int]],
) -> list[tuple[int, int, int, int, int]]:
    """``static_cp_ranges`` before merging: per block and segment pair."""
    out: list[tuple[int, int, int, int, int]] = []
    rows = blocks.tolist()
    for q_base, q_start, q_len in q_segments:
        q_end = q_start + q_len
        mine = [b for b in rows if b[0] < q_end and b[1] > q_start]
        for k_base, k_start, k_len in k_segments:
            k_end = k_start + k_len
            for qs, qe, ks, ke, kind in mine:
                a, b = max(qs, q_start), min(qe, q_end)
                lo, hi = max(ks, k_start), min(ke, k_end)
                if lo >= hi:
                    continue
                if kind == 0:
                    out.append(
                        (
                            q_base + a - q_start,
                            q_base + b - q_start,
                            k_base + lo - k_start,
                            k_base + hi - k_start,
                            0,
                        )
                    )
                    continue
                shift = ke - qe  # query q sees keys <= q + shift
                # the first row that sees a key of this segment
                first = max(a, lo - shift)
                if first >= b:
                    continue
                # the diagonal ends at the row that sees exactly the whole segment; rows after it
                # see the whole segment too, and beyond it (full)
                full_from = max(first, min(b, hi - shift))
                if first < full_from:
                    out.append(
                        (
                            q_base + first - q_start,
                            q_base + full_from - q_start,
                            k_base + lo - k_start,
                            k_base + full_from + shift - k_start,
                            1,
                        )
                    )
                if full_from < b:
                    out.append(
                        (
                            q_base + full_from - q_start,
                            q_base + b - q_start,
                            k_base + lo - k_start,
                            k_base + hi - k_start,
                            0,
                        )
                    )
    return out


def _merge_ranges(
    ranges: list[tuple[int, int, int, int, int]],
) -> list[tuple[int, int, int, int, int]]:
    """The same (query, key) pairs in fewer ranges. Ranges must not share a pair, and every row of a
    causal range must see at least one of its keys (true of ``_cut_ranges``).

    A range is, per query row q, the keys ``[k_start, f(q))`` with f flat (full) or rising by one per
    row (causal). The ranges are cut at every query boundary of any range; then, per query run,
    ranges with adjacent keys merge (full + full is full, full + causal is causal: every causal row
    sees the full keys before it); then runs merge down the rows when the key start is the same and
    f goes on with the same slope.
    """
    if not ranges:
        return []
    cuts = sorted({r[0] for r in ranges} | {r[1] for r in ranges})
    index = {c: i for i, c in enumerate(cuts)}
    # per elementary query run: [k_start, f at the run's last row, type]
    runs: dict[int, list[list[int]]] = {}
    for qs, qe, ks, ke, kind in ranges:
        for i in range(index[qs], index[qe]):
            end = cuts[i + 1]
            runs.setdefault(i, []).append([ks, ke - (qe - end) if kind else ke, kind])
    out: list[tuple[int, int, int, int, int]] = []
    # open_[k_start] = [q_start, q_end, f(q_end - 1), slope]; slope None while one row tall
    open_: dict[int, list] = {}
    prev_end = None
    for i in sorted(runs):
        a, b = cuts[i], cuts[i + 1]
        # one row tall, causal is full: the row sees every key of the range
        pieces = sorted([ks, ke, kind if b - a > 1 else 0] for ks, ke, kind in runs[i])
        merged = [pieces[0]]
        for ks, ke, kind in pieces[1:]:
            last = merged[-1]
            if last[1] == ks and last[2] == 0:
                last[1], last[2] = ke, kind
            else:
                merged.append([ks, ke, kind])
        nxt: dict[int, list] = {}
        for ks, ke, kind in merged:
            slope = None if b - a == 1 else kind
            first = ke - (b - 1 - a) if kind else ke  # f(a)
            run = open_.pop(ks, None) if prev_end == a else None
            if run is not None:
                s = run[3] if run[3] is not None else slope
                step = first - run[2]
                if (s is None and step in (0, 1)) or (
                    s is not None and step == s and slope in (None, s)
                ):
                    nxt[ks] = [run[0], b, ke, step if s is None else s]
                    continue
                open_[ks] = run
            nxt[ks] = [a, b, ke, slope]
        for ks, (qa, qb, ke, slope) in open_.items():
            out.append((qa, qb, ks, ke, 1 if slope == 1 else 0))
        open_, prev_end = nxt, b
    for ks, (qa, qb, ke, slope) in open_.items():
        out.append((qa, qb, ks, ke, 1 if slope == 1 else 0))
    out.sort()
    return out
