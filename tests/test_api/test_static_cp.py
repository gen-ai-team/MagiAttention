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

"""StaticCPRuntime: the range planner against dense masks, and the runtime against the key API's
per-mask plans (same tokens, same attention), with masks in flight together and under CUDA graphs."""

import gc
import os
import random
import unittest

import numpy as np
import torch
import torch.distributed as dist
from torch.testing._internal.common_distributed import skip_if_lt_x_gpu
from torch.testing._internal.common_utils import run_tests

from magi_attention.api import calc_attn, get_position_ids, magi_attn_flex_key
from magi_attention.api.static_cp import StaticCPRuntime, static_cp_ranges
from magi_attention.common.ranges import AttnRanges
from magi_attention.config import DispatchConfig, DistAttnConfig
from magi_attention.testing.dist_common import DistTestBase, with_comms

# ---------------------------------------------------------------- planner (CPU)

_T, _CHUNK = 256, 16


def _dense(blocks, n=_T):
    """mask[q, k] counts for (q_start, q_end, k_start, k_end, type) rows; causal is bottom-right aligned."""
    mask = np.zeros((n, n), dtype=np.int64)
    for qs, qe, ks, ke, kind in blocks:
        for q in range(qs, qe):
            hi = ke if kind == 0 else min(ke, q + ke - qe + 1)
            if hi > ks:
                mask[q, ks:hi] += 1
    return mask


def _coverage(ranges, q_pos, k_pos, n=_T):
    cov = np.zeros((n, n), dtype=np.int64)
    for qs, qe, ks, ke, kind in ranges:
        assert qs < qe and ks < ke
        for q in range(qs, qe):
            hi = ke if kind == 0 else min(ke, q + ke - qe + 1)
            if hi > ks:
                cov[q_pos[q], k_pos[ks:hi]] += 1
    return cov


def _segments(pos):
    breaks = np.flatnonzero(np.diff(pos) != 1) + 1
    starts = np.concatenate([[0], breaks])
    ends = np.concatenate([breaks, [pos.size]])
    return [(int(a), int(pos[a]), int(b - a)) for a, b in zip(starts, ends)]


def _random_blocks(rng):
    blocks, s = [], 0
    while s < _T:
        n = int(min(_T - s, rng.integers(5, 90)))
        r = rng.random()
        if r < 0.3 and s > 0:
            blocks.append((s, s + n, int(rng.integers(0, s + 1)), s + n, 0))
        elif r < 0.45 and n > 4:
            blocks.append((s, s + n, s + int(rng.integers(1, n)), s + n, 1))
        elif r < 0.6 and s + n < _T:
            # keys running past the queries: a causal block with a non-zero FFA diagonal shift
            blocks.append((s, s + n, s, min(_T, s + n + int(rng.integers(1, 17))), 1))
        else:
            blocks.append((s, s + n, s, s + n, 1))
        s += n
    return blocks


class TestStaticCPRanges(unittest.TestCase):
    def test_every_pair_of_the_mask_in_exactly_one_range(self):
        for cp in (2, 4):
            for seed in range(6):
                rng = np.random.default_rng(seed)
                blocks = _random_blocks(rng)
                mask = _dense(blocks)
                per_rank = np.split(rng.permutation(_T // _CHUNK), cp)
                pos = [
                    np.concatenate([np.arange(c * _CHUNK, (c + 1) * _CHUNK) for c in p])
                    for p in per_rank
                ]
                arr = np.asarray(blocks, dtype=np.int64)
                for rank in range(cp):
                    remote = np.concatenate(
                        [
                            np.concatenate(
                                [
                                    pos[s][i * _CHUNK : (i + 1) * _CHUNK]
                                    for i in rng.permutation(len(per_rank[s]))
                                ]
                            )
                            for s in range(cp)
                            if s != rank
                        ]
                    )
                    host = _segments(pos[rank])
                    cov = _coverage(
                        static_cp_ranges(arr, host, host), pos[rank], pos[rank]
                    ) + _coverage(
                        static_cp_ranges(arr, host, _segments(remote)),
                        pos[rank],
                        remote,
                    )
                    np.testing.assert_array_equal(cov[pos[rank]], mask[pos[rank]])
                    self.assertLessEqual(cov.max(), 1)

    def test_rows_without_keys_are_dropped(self):
        ranges = static_cp_ranges(
            np.array([(0, 64, 40, 64, 1)]), [(0, 0, 64)], [(0, 0, 64)]
        )
        self.assertEqual(ranges, [(40, 64, 40, 64, 1)])

    def test_merged_to_one_range_per_query_row_on_the_host(self):
        # a rank's chunks in sequence order: every query row is in one host range, and one causal
        # document is one range
        for blocks in ([(0, _T, 0, _T, 1)], [(0, 100, 0, 100, 1), (100, _T, 0, _T, 0)]):
            pos = np.concatenate(
                [np.arange(c * _CHUNK, (c + 1) * _CHUNK) for c in (1, 2, 5, 6, 11)]
            )
            host = [(i * _CHUNK, int(pos[i * _CHUNK]), _CHUNK) for i in range(5)]
            ranges = static_cp_ranges(np.asarray(blocks), host, host)
            depth = np.zeros(pos.size, dtype=np.int64)
            for qs, qe, *_ in ranges:
                depth[qs:qe] += 1
            self.assertEqual(depth.max(), 1, ranges)
            if len(blocks) == 1:
                self.assertEqual(len(ranges), 1, ranges)


# ---------------------------------------------------------------- runtime (GPU)

T, HQ, HKV, D = 8192, 8, 2, 128
SCALE = D**-0.5


def _masks():
    out = []
    for seed in range(3):
        rnd = random.Random(seed)
        docs, s = [], 0
        while s < T:
            n = min(T - s, rnd.randint(200, 3000))
            docs.append((s, s + n, s, s + n, 1))
            s += n
        out.append(docs)
        omni, s = [], 0
        while s < T:
            t = min(T - s, rnd.randint(200, 1500))
            omni.append((s, s + t, s, s + t, 1))
            s += t
            if s < T:
                v = min(T - s, rnd.randint(500, 2500))
                omni.append((s, s + v, s - t, s + v, 0))
                s += v
        out.append(omni)
    out.append([(0, T, 0, T, 1)])
    return out


def _rel(a, b):
    return ((a.float() - b.float()).norm() / b.float().norm().clamp_min(1e-12)).item()


def _split(blocks):
    q = [[b[0], b[1]] for b in blocks]
    k = [[b[2], b[3]] for b in blocks]
    t = ["causal" if b[4] else "full" for b in blocks]
    return q, k, t


class TestStaticCPRuntime(DistTestBase):
    @property
    def world_size(self) -> int:
        return 4

    def _globals(self):
        g = torch.Generator(device="cuda").manual_seed(
            0
        )  # the same global tensors on every rank
        q = torch.randn(T, HQ, D, device="cuda", dtype=torch.bfloat16, generator=g)
        k = torch.randn(T, HKV, D, device="cuda", dtype=torch.bfloat16, generator=g)
        v = torch.randn(T, HKV, D, device="cuda", dtype=torch.bfloat16, generator=g)
        go = torch.randn(T, HQ, D, device="cuda", dtype=torch.bfloat16, generator=g)
        return q, k, v, go

    @staticmethod
    def _attend(fn, q, k, v, go):
        q, k, v = (x.detach().clone().requires_grad_() for x in (q, k, v))
        out, meta = fn(q, k, v)
        out.backward(go)
        return out.detach(), meta.lse.detach(), q.grad, k.grad, v.grad

    @skip_if_lt_x_gpu(4)
    @with_comms
    def test_matches_the_key_api_in_flight_and_in_a_graph(self):
        self._check(native=False)

    @skip_if_lt_x_gpu(4)
    @with_comms
    def test_native_grpcoll_sends_only_needed_tokens(self):
        self._check(native=True)

    def _check(self, native):
        os.environ["MAGI_ATTENTION_NATIVE_GRPCOLL"] = "1" if native else "0"
        group = dist.new_group(list(range(self.world_size)), backend="nccl")
        qg, kg, vg, gog = self._globals()
        rt = StaticCPRuntime(
            T,
            num_heads_q=HQ,
            num_heads_kv=HKV,
            head_dim=D,
            cp_group=group,
            max_ranges=256,
        )
        prepared = []
        for blocks in _masks():
            q_r, k_r, types = _split(blocks)
            pos, meta = rt.prepare(q_r, k_r, types)
            key = magi_attn_flex_key(
                q_ranges=AttnRanges.from_ranges(q_r),
                k_ranges=AttnRanges.from_ranges(k_r),
                attn_mask_type=types,
                total_seqlen_q=T,
                total_seqlen_k=T,
                num_heads_q=HQ,
                num_heads_kv=HKV,
                head_dim=D,
                pad_size=0,
                cp_group_or_mesh=group,
                dist_attn_config=DistAttnConfig(
                    dispatch_config=DispatchConfig(chunk_size=rt.chunk_size)
                ),
            )
            key_pos = get_position_ids(key).cpu()
            self.assertTrue(
                torch.equal(pos.sort().values, key_pos.sort().values),
                "other tokens than the key API",
            )
            pos_d, key_d = pos.cuda(), key_pos.cuda()
            static = self._attend(
                lambda q, k, v, meta=meta: rt.calc_attn(
                    q, k, v, meta, softmax_scale=SCALE
                ),
                *(x.index_select(0, pos_d) for x in (qg, kg, vg)),
                gog.index_select(0, pos_d),
            )
            ref = self._attend(
                lambda q, k, v, key=key: calc_attn(q, k, v, key, softmax_scale=SCALE),
                *(x.index_select(0, key_d) for x in (qg, kg, vg)),
                gog.index_select(0, key_d),
            )
            inv = torch.empty(T, dtype=torch.long, device="cuda")
            inv[key_d] = torch.arange(key_d.numel(), device="cuda")
            ref = tuple(t.index_select(0, inv[pos_d]) for t in ref)
            for name, a, b, tol in zip(
                ("out", "lse", "dq", "dk", "dv"),
                static,
                ref,
                (1e-2, 1e-5, 2e-2, 2e-2, 2e-2),
            ):
                self.assertLess(_rel(a, b), tol, f"{len(blocks)}-block mask: {name}")
            again = self._attend(
                lambda q, k, v, meta=meta: rt.calc_attn(
                    q, k, v, meta, softmax_scale=SCALE
                ),
                *(x.index_select(0, pos_d) for x in (qg, kg, vg)),
                gog.index_select(0, pos_d),
            )
            for name, a, b in zip(("out", "lse"), static, again):
                self.assertTrue(
                    torch.equal(a, b),
                    f"{len(blocks)}-block mask: {name} not bitwise repeatable",
                )
            prepared.append((pos_d, meta, static))
            full_volume = (self.world_size - 1) * T // self.world_size
            if native:
                self.assertLessEqual(meta.num_remote_tokens, full_volume)
                # packed documents need far from every remote token (a visual span over a causal
                # prefix, or one long document, may need all of them)
                if len(blocks) > 1 and all(b[4] == 1 for b in blocks):
                    self.assertLess(meta.num_remote_tokens, full_volume)

        # masks in flight together: forward A, forward B, backward B, backward A
        (pos_a, meta_a, alone_a), (pos_b, meta_b, alone_b) = prepared[0], prepared[1]
        ins_a = [
            x.index_select(0, pos_a).detach().clone().requires_grad_()
            for x in (qg, kg, vg)
        ]
        ins_b = [
            x.index_select(0, pos_b).detach().clone().requires_grad_()
            for x in (qg, kg, vg)
        ]
        out_a, _ = rt.calc_attn(*ins_a, meta_a, softmax_scale=SCALE)
        out_b, _ = rt.calc_attn(*ins_b, meta_b, softmax_scale=SCALE)
        out_b.backward(gog.index_select(0, pos_b))
        out_a.backward(gog.index_select(0, pos_a))
        for ins, alone in ((ins_a, alone_a), (ins_b, alone_b)):
            for name, x, ref in zip(("dq", "dk", "dv"), ins, alone[2:]):
                self.assertLess(_rel(x.grad, ref), 1e-2, f"in flight: {name}")

        # CUDA graph: fwd + bwd captured once, replayed for every mask
        class Attention(torch.nn.Module):
            def forward(self, q, k, v):
                return rt.calc_attn(q, k, v, prepared[0][1], softmax_scale=SCALE)[0]

        rt.load(prepared[0][1])
        sample = tuple(
            x.index_select(0, prepared[0][0]).detach().clone().requires_grad_()
            for x in (qg, kg, vg)
        )
        graphed = torch.cuda.make_graphed_callables(
            Attention(), sample, num_warmup_iters=3
        )
        for pos_d, meta, eager in prepared:
            ins = [
                x.index_select(0, pos_d).detach().clone().requires_grad_()
                for x in (qg, kg, vg)
            ]
            rt.load(meta)
            out = graphed(*ins)
            rt.load(meta)  # before every backward replay
            out.backward(gog.index_select(0, pos_d))
            for name, a, b in zip(
                ("out", "dq", "dk", "dv"),
                (out.detach(), *(x.grad for x in ins)),
                (eager[0], *eager[2:]),
            ):
                self.assertLess(_rel(a, b), 1e-2, f"graph replay: {name}")
        # NCCL's teardown hangs while a graph that captured its collectives is alive: free it first.
        del graphed, out, ins
        gc.collect()
        torch.cuda.synchronize()


if __name__ == "__main__":
    run_tests()
