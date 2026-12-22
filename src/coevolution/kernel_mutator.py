from __future__ import annotations

import json
import os
import urllib.request
from dataclasses import replace
from typing import Dict, List, Optional

import numpy as np

from coevolution.hardware_model import GPUGroupByCostModel, KernelCandidate
from coevolution.ir_analyzer import StaticKernelAnalyzer, StaticKernelDiagnostics
from coevolution.nvrtc_runner import NVRTCKernelRunner
from coevolution.oracle import BitExactCPUOracle


class LLMKernelMutator:
    """
    LLM-driven CUDA C++ / LLVM kernel synthesizer and evolutionary mutator.

    Combines static IR/CUDA diagnostics (`StaticKernelAnalyzer`) with worst-case
    adversarial distribution sketches to synthesize specialized CUDA kernels and
    verify every candidate against the C++17 Bit-Exact CPU Oracle.
    """

    def __init__(
        self,
        oracle: Optional[BitExactCPUOracle] = None,
        cost_model: Optional[GPUGroupByCostModel] = None,
        api_key: Optional[str] = None,
        model_name: str = "gpt-4o",
    ) -> None:
        self.oracle = oracle or BitExactCPUOracle()
        self.cost_model = cost_model or GPUGroupByCostModel("a100")
        self.runner = NVRTCKernelRunner(oracle=self.oracle, cost_model=self.cost_model)
        self.analyzer = StaticKernelAnalyzer()
        self.api_key = api_key or os.getenv("OPENAI_API_KEY")
        self.model_name = model_name

    def seed_population(self) -> List[KernelCandidate]:
        return [
            KernelCandidate("k_global_fib_v0", "global_hash", block_size=256, hash_fn="fibonacci"),
            KernelCandidate("k_global_sm64_v0", "global_hash", block_size=256, hash_fn="splitmix64"),
            KernelCandidate("k_warp_agg_v0", "warp_agg_hash", block_size=256, hash_fn="splitmix64"),
            KernelCandidate("k_shared_512_v0", "shared_privatized", block_size=256, shared_slots=512),
            KernelCandidate("k_sort_reduce_v0", "warp_sort_reduce", block_size=256),
            KernelCandidate("k_hybrid_h4_v0", "heavy_hitter_hybrid", block_size=256, hot_register_slots=4),
            KernelCandidate("k_radix_p64_v0", "partitioned_radix", block_size=256, radix_partitions=64),
        ]

    def synthesize_cuda_source(self, cand: KernelCandidate) -> str:
        """Emit self-contained CUDA C++ source code corresponding to a kernel genotype."""
        hash_expr = (
            "((static_cast<uint64_t>(k) * 11400714819323198485ULL) >> 32)"
            if cand.hash_fn == "fibonacci"
            else "splitmix64_hash(static_cast<uint64_t>(k), hash_seed)"
        )
        smem_decl = (
            f"    extern __shared__ GroupBySlot smem_table[]; // {cand.shared_slots} slots\n"
            "    __syncthreads();\n"
            if cand.family in ("shared_privatized", "partitioned_radix")
            else ""
        )
        warp_block = (
            "    unsigned peers = __match_any_sync(__activemask(), k);\n"
            "    int64_t agg = __shfl_down_sync(peers, v, 1);\n"
            if cand.family in ("warp_agg_hash", "warp_sort_reduce", "heavy_hitter_hybrid")
            else "    int64_t agg = v;\n"
        )
        return (
            f"// Auto-synthesized CUDA kernel: {cand.kernel_id} (family={cand.family}, gen={cand.generation})\n"
            '#include "groupby_common.h"\n'
            "extern \"C\" __global__ void "
            f"{cand.kernel_id}(\n"
            "    const int64_t* __restrict__ keys, const int64_t* __restrict__ values,\n"
            "    int64_t num_rows, GroupBySlot* __restrict__ table, uint32_t mask, uint64_t hash_seed) {\n"
            f"{smem_decl}"
            "    int64_t tid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;\n"
            "    int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;\n"
            "    #pragma unroll 2\n"
            "    for (int64_t i = tid; i < num_rows; i += stride) {\n"
            "        int64_t k = keys[i]; int64_t v = values[i];\n"
            f"{warp_block}"
            f"        uint32_t slot = static_cast<uint32_t>({hash_expr}) & mask;\n"
            "        atomicAddI64(reinterpret_cast<long long*>(&table[slot].sum), agg);\n"
            "    }\n"
            "}\n"
        )

    def build_llm_mutation_prompt(
        self,
        parent: KernelCandidate,
        worst_dist_name: str,
        sketch: Dict[str, float],
        diagnostics: StaticKernelDiagnostics,
    ) -> str:
        return (
            f"You are an expert CUDA/LLVM GPU compiler engineer.\n"
            f"Parent Kernel: {parent.kernel_id} (family={parent.family}, block={parent.block_size}, "
            f"shared_slots={parent.shared_slots}, hash={parent.hash_fn}, hot_slots={parent.hot_register_slots})\n"
            f"Worst-Regret Adversarial Distribution: {worst_dist_name}\n"
            f"Distribution Sketch: {json.dumps(sketch)}\n"
            f"LLVM/Static IR Diagnostics: {json.dumps(diagnostics.to_dict())}\n"
            "Propose a JSON mutation {family, block_size, shared_slots, hot_register_slots, hash_fn, radix_partitions} "
            "that minimizes latency while preserving bit-exact 64-bit SUM, COUNT, MIN, and MAX semantics."
        )

    def _query_remote_llm(self, prompt: str) -> Optional[Dict[str, object]]:
        if not self.api_key:
            return None
        payload = json.dumps(
            {
                "model": self.model_name,
                "temperature": 0.2,
                "response_format": {"type": "json_object"},
                "messages": [
                    {"role": "system", "content": "Return valid JSON kernel hyperparameters only."},
                    {"role": "user", "content": prompt},
                ],
            }
        ).encode("utf-8")
        req = urllib.request.Request(
            "https://api.openai.com/v1/chat/completions",
            data=payload,
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=20) as resp:
                body = json.loads(resp.read().decode("utf-8"))
            return json.loads(body["choices"][0]["message"]["content"])
        except Exception:
            return None

    def mutate(
        self,
        parent: KernelCandidate,
        worst_dist_name: str,
        worst_sketch: Dict[str, float],
        generation: int,
    ) -> KernelCandidate:
        """
        Synthesize a targeted kernel mutation guided by static IR diagnostics and
        adversarial distribution sketch bottlenecks.
        """
        src = self.synthesize_cuda_source(parent)
        diag = self.analyzer.analyze_source(src, kernel_name=parent.kernel_id)
        prompt = self.build_llm_mutation_prompt(parent, worst_dist_name, worst_sketch, diag)
        remote = self._query_remote_llm(prompt)

        if remote and remote.get("family") in {
            "global_hash",
            "warp_agg_hash",
            "shared_privatized",
            "warp_sort_reduce",
            "heavy_hitter_hybrid",
            "partitioned_radix",
        }:
            return KernelCandidate(
                kernel_id=f"k_llm_{remote['family']}_g{generation}",
                family=str(remote["family"]),
                block_size=int(remote.get("block_size", 256)),
                shared_slots=int(remote.get("shared_slots", 1024)),
                hot_register_slots=int(remote.get("hot_register_slots", 6)),
                radix_partitions=int(remote.get("radix_partitions", 64)),
                hash_fn=str(remote.get("hash_fn", "splitmix64")),
                generation=generation,
                parent_id=parent.kernel_id,
            )

        # Deterministic compiler-guided mutation rules targeting observed bottlenecks
        if worst_sketch["top4_mass"] >= 0.45:
            return replace(
                parent,
                kernel_id=f"k_hybrid_h{min(8, parent.hot_register_slots + 2)}_g{generation}",
                family="heavy_hitter_hybrid",
                hot_register_slots=min(8, max(4, parent.hot_register_slots + 2)),
                block_size=256,
                hash_fn="splitmix64",
                generation=generation,
                parent_id=parent.kernel_id,
            )
        if worst_sketch["lowbit_collision_risk"] >= 0.35 or worst_sketch["run_ratio"] >= 0.45:
            return replace(
                parent,
                kernel_id=f"k_sort_reduce_g{generation}",
                family="warp_sort_reduce",
                block_size=256,
                hash_fn="splitmix64",
                generation=generation,
                parent_id=parent.kernel_id,
            )
        if worst_sketch["unique_ratio"] <= 0.12:
            new_slots = min(2048, max(512, parent.shared_slots * 2))
            return replace(
                parent,
                kernel_id=f"k_shared_{new_slots}_g{generation}",
                family="shared_privatized",
                shared_slots=new_slots,
                block_size=512,
                hash_fn="splitmix64",
                generation=generation,
                parent_id=parent.kernel_id,
            )
        if worst_sketch["gini"] >= 0.45:
            return replace(
                parent,
                kernel_id=f"k_radix_p128_g{generation}",
                family="partitioned_radix",
                radix_partitions=128,
                block_size=256,
                hash_fn="murmur3",
                generation=generation,
                parent_id=parent.kernel_id,
            )
        return replace(
            parent,
            kernel_id=f"k_warp_agg_g{generation}",
            family="warp_agg_hash",
            block_size=256,
            hash_fn="splitmix64",
            generation=generation,
            parent_id=parent.kernel_id,
        )

    def evaluate_candidate(
        self, candidate: KernelCandidate, keys: np.ndarray, values: np.ndarray
    ) -> tuple[bool, float, StaticKernelDiagnostics]:
        src = self.synthesize_cuda_source(candidate)
        diag = self.analyzer.analyze_source(src, kernel_name=candidate.kernel_id)
        if diag.safety_issues:
            return False, float("inf"), diag
        trace = self.runner.benchmark_candidate(candidate, keys, values, cuda_source=src)
        return trace.oracle_verified, trace.latency_ms, diag
