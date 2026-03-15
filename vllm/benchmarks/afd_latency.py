# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Benchmark the latency of AFD (Attention-FFN Disaggregation) mode.

This script measures TTFT, TPOT, and their breakdown by Attention/MoE/P2P.
"""

import argparse
import json
import multiprocessing as mp
import os
import threading
import time
from typing import Any

import numpy as np

from vllm.config.afd import AFDConfig
from vllm.engine.arg_utils import EngineArgs


class NVMLPowerMonitor:
    """Background thread that polls GPU power via NVML at a fixed interval."""

    def __init__(self, gpu_ids: list[int], interval_ms: float = 50.0):
        """
        gpu_ids: physical GPU indices to monitor (CUDA_VISIBLE_DEVICES-aware)
        interval_ms: polling interval in milliseconds
        """
        self.gpu_ids = gpu_ids
        self.interval_s = interval_ms / 1000.0
        self._records: list[tuple[float, dict[int, float]]] = []  # (timestamp, {gpu_id: watts})
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._poll, daemon=True)
        self._nvml_handles: dict[int, Any] = {}

    def start(self) -> None:
        try:
            import pynvml
            pynvml.nvmlInit()
            for gid in self.gpu_ids:
                self._nvml_handles[gid] = pynvml.nvmlDeviceGetHandleByIndex(gid)
        except Exception as e:
            print(f"Warning: NVML init failed, power monitoring disabled: {e}")
            return
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread.is_alive():
            self._thread.join(timeout=2.0)

    def _poll(self) -> None:
        import pynvml
        while not self._stop.is_set():
            ts = time.perf_counter()
            sample: dict[int, float] = {}
            for gid, handle in self._nvml_handles.items():
                try:
                    mw = pynvml.nvmlDeviceGetPowerUsage(handle)  # milliwatts
                    sample[gid] = mw / 1000.0  # convert to watts
                except Exception:
                    sample[gid] = 0.0
            self._records.append((ts, sample))
            time.sleep(self.interval_s)

    def avg_power_in_window(
        self, t_start: float, t_end: float, gpu_ids: list[int] | None = None
    ) -> dict[str, float]:
        """Return avg power (W) per GPU and total for samples within [t_start, t_end]."""
        ids = gpu_ids if gpu_ids is not None else self.gpu_ids
        window = [(ts, s) for ts, s in self._records if t_start <= ts <= t_end]
        if not window:
            return {str(gid): 0.0 for gid in ids} | {"total": 0.0}
        per_gpu = {gid: float(sum(s.get(gid, 0.0) for _, s in window) / len(window)) for gid in ids}
        return {str(gid): v for gid, v in per_gpu.items()} | {"total": float(sum(per_gpu.values()))}

    def clear(self) -> None:
        """Clear accumulated records (call before each iteration)."""
        self._records.clear()


from vllm.utils.argparse_utils import FlexibleArgumentParser


def add_cli_args(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    """Add AFD latency benchmark CLI arguments."""
    # Benchmark parameters
    parser.add_argument(
        "--input-len",
        type=int,
        default=128,
        help="Input sequence length",
    )
    parser.add_argument(
        "--output-len",
        type=int,
        default=128,
        help="Output sequence length",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=8,
        help="Batch size for benchmark",
    )
    parser.add_argument(
        "--num-iters-warmup",
        type=int,
        default=3,
        help="Number of warmup iterations",
    )
    parser.add_argument(
        "--num-iters",
        type=int,
        default=10,
        help="Number of benchmark iterations",
    )
    parser.add_argument(
        "--output-json",
        type=str,
        default=None,
        help="Path to save results as JSON",
    )

    # AFD specific parameters
    parser.add_argument(
        "--attention-gpu",
        type=str,
        default="0",
        help="GPU ID(s) for Attention server (e.g., '0' or '0,1')",
    )
    parser.add_argument(
        "--ffn-gpu",
        type=str,
        default="1",
        help="GPU ID(s) for FFN server (e.g., '1' or '2,3')",
    )
    parser.add_argument(
        "--afd-port",
        type=int,
        default=29500,
        help="Port for AFD P2P communication",
    )

    # Power monitoring
    parser.add_argument(
        "--power-monitor",
        action="store_true",
        default=False,
        help="Enable GPU power monitoring via NVML (requires pynvml)",
    )
    parser.add_argument(
        "--power-interval-ms",
        type=float,
        default=50.0,
        help="NVML polling interval in milliseconds (default: 50ms)",
    )

    # Add engine args
    parser = EngineArgs.add_cli_args(parser)
    parser.set_defaults(enable_prefix_caching=False)

    return parser


def run_ffn_server(
    model: str,
    ffn_gpu: str,
    afd_port: int,
    tp_size: int,
    ready_event: mp.Event,
    stop_event: mp.Event,
) -> None:
    """Run FFN server in a separate process."""
    os.environ["CUDA_VISIBLE_DEVICES"] = ffn_gpu

    from vllm.engine.arg_utils import AsyncEngineArgs
    from vllm.entrypoints.afd_ffn_server import AFDFFNServer

    # Build afd_config for FFN server
    num_gpus = len(ffn_gpu.split(","))
    afd_config_obj = AFDConfig(
        afd_role="ffn",
        afd_connector="p2pconnector",
        afd_host="127.0.0.1",
        afd_port=afd_port,
        num_afd_stages=2,
        afd_extra_config={"afd_size": f"{num_gpus}A{num_gpus}F"},
    )

    # Create a minimal args namespace
    class FFNArgs:
        pass

    args = FFNArgs()
    args.model = model
    args.tensor_parallel_size = tp_size
    args.enable_expert_parallel = True
    args.enforce_eager = True
    args.afd_config = afd_config_obj  # Pass AFDConfig object directly
    args.trust_remote_code = False
    args.dtype = "auto"
    args.max_model_len = None
    args.gpu_memory_utilization = 0.9

    try:
        from vllm.v1.executor.abstract import Executor

        server = AFDFFNServer(args)

        # Signal ready BEFORE executor init so main process can start attention server
        # The P2P connector init in executor requires both servers to connect
        ready_event.set()

        # Manually initialize executor (instead of calling server.start() which blocks forever)
        # This will call init_afd_connector() which needs attention server to be running
        executor_class = Executor.get_class(server.vllm_config)
        server.model_executor = executor_class(vllm_config=server.vllm_config)

        # Start FFN worker loops
        server.model_executor.collective_rpc("start_ffn_server_loop")

        # Wait for stop signal instead of blocking forever
        while not stop_event.is_set():
            time.sleep(0.1)

        # Graceful shutdown
        print("FFN server shutting down gracefully...")
        server.model_executor.collective_rpc("stop_ffn_server_loop")

    except Exception as e:
        print(f"FFN server error: {e}")
        ready_event.set()  # Signal ready even on error to unblock main process


def _parse_timing_stats(stats_list) -> dict:
    """Parse raw timing stats from collective_rpc into a flat breakdown dict."""
    if not stats_list:
        return {}
    stats = stats_list[0] if isinstance(stats_list, list) else stats_list
    send_attn_total    = sum(stats.get("send_attn_times", []))
    recv_ffn_total     = sum(stats.get("recv_ffn_times", []))
    prefill_send       = sum(stats.get("prefill_send_attn_times", []))
    prefill_recv       = sum(stats.get("prefill_recv_ffn_times", []))
    decode_send        = sum(stats.get("decode_send_attn_times", []))
    decode_recv        = sum(stats.get("decode_recv_ffn_times", []))
    prefill_attn_compute = sum(stats.get("prefill_attn_compute_times", []))
    decode_attn_compute  = sum(stats.get("decode_attn_compute_times", []))
    prefill_moe_compute  = sum(stats.get("prefill_moe_compute_times", []))
    decode_moe_compute   = sum(stats.get("decode_moe_compute_times", []))
    return {
        "send_attn_total": send_attn_total,
        "recv_ffn_total": recv_ffn_total,
        "p2p_total": send_attn_total + recv_ffn_total,
        "num_send_attn_calls": len(stats.get("send_attn_times", [])),
        "num_recv_ffn_calls": len(stats.get("recv_ffn_times", [])),
        "prefill_send": prefill_send,
        "prefill_recv": prefill_recv,
        "prefill_p2p_total": prefill_send + prefill_recv,
        "num_prefill_calls": len(stats.get("prefill_send_attn_times", [])),
        "decode_send": decode_send,
        "decode_recv": decode_recv,
        "decode_p2p_total": decode_send + decode_recv,
        "num_decode_calls": len(stats.get("decode_send_attn_times", [])),
        "prefill_attn_compute": prefill_attn_compute,
        "decode_attn_compute": decode_attn_compute,
        "prefill_moe_compute": prefill_moe_compute,
        "decode_moe_compute": decode_moe_compute,
        "num_prefill_attn_calls": len(stats.get("prefill_attn_compute_times", [])),
        "num_decode_attn_calls": len(stats.get("decode_attn_compute_times", [])),
    }


def run_attention_server(
    model: str,
    attention_gpu: str,
    afd_port: int,
    num_attn_gpus: int,
    cmd_queue: mp.Queue,
    result_queue: mp.Queue,
    ready_event: mp.Event,
    stop_event: mp.Event,
    bench_args: dict,
) -> None:
    """Run attention server subprocess using AsyncLLM with data_parallel_size."""
    import asyncio

    os.environ["CUDA_VISIBLE_DEVICES"] = attention_gpu

    from vllm import SamplingParams
    from vllm.engine.arg_utils import AsyncEngineArgs
    from vllm.v1.engine.async_llm import AsyncLLM

    afd_config = AFDConfig(
        afd_role="attention",
        afd_connector="p2pconnector",
        afd_host="127.0.0.1",
        afd_port=afd_port,
        num_afd_stages=2,
        afd_extra_config={"afd_size": f"{num_attn_gpus}A{num_attn_gpus}F"},
    )

    try:
        engine_args = AsyncEngineArgs(
            model=model,
            data_parallel_size=num_attn_gpus,
            enable_expert_parallel=True,
            enforce_eager=True,
            enable_dbo=True,
            dbo_prefill_token_threshold=12,
            dbo_decode_token_threshold=2,
            max_num_batched_tokens=65536,
            enable_prefix_caching=False,
            afd_config=afd_config,
            dtype=bench_args.get("dtype", "auto"),
            max_model_len=bench_args.get("max_model_len", None),
            gpu_memory_utilization=bench_args.get("gpu_memory_utilization", 0.9),
            trust_remote_code=bench_args.get("trust_remote_code", False),
        )
        engine = AsyncLLM.from_engine_args(engine_args)
    except Exception as e:
        print(f"Attention server init error: {e}")
        ready_event.set()
        return

    # Enable AFD timing
    afd_timing_enabled = False
    try:
        engine.engine_core.collective_rpc("enable_afd_timing", args=(True,))
        afd_timing_enabled = True
    except Exception as e:
        print(f"Warning: Could not enable AFD timing: {e}")

    ready_event.set()
    print("Attention server ready.")

    async def collect_final(gen):
        output = None
        async for output in gen:
            pass
        return output

    async def serve():
        req_id = 0
        while not stop_event.is_set():
            try:
                cmd = cmd_queue.get(timeout=0.1)
            except Exception:
                continue

            if cmd["type"] == "STOP":
                break

            elif cmd["type"] == "reset_timing":
                if afd_timing_enabled:
                    try:
                        engine.engine_core.collective_rpc("reset_afd_timing_stats")
                    except Exception:
                        pass
                result_queue.put({"type": "reset_timing_done"})

            elif cmd["type"] == "generate":
                prompts = cmd["prompts"]
                sp = SamplingParams(**cmd["sampling_params"])

                if afd_timing_enabled:
                    try:
                        engine.engine_core.collective_rpc("reset_afd_timing_stats")
                    except Exception:
                        pass

                start_time = time.perf_counter()
                tasks = [
                    collect_final(engine.generate(p, sp, request_id=f"r{req_id+i}"))
                    for i, p in enumerate(prompts)
                ]
                req_id += len(prompts)
                outputs = await asyncio.gather(*tasks)
                end_time = time.perf_counter()

                total_output_tokens = sum(
                    len(o.outputs[0].token_ids) for o in outputs if o is not None
                )

                timing_breakdown = {}
                if afd_timing_enabled:
                    try:
                        stats_list = engine.engine_core.collective_rpc("get_afd_timing_stats")
                        timing_breakdown = _parse_timing_stats(stats_list)
                    except Exception as e:
                        print(f"Warning: Could not get timing stats: {e}")

                result_queue.put({
                    "type": "generate_done",
                    "latency": end_time - start_time,
                    "output_tokens": total_output_tokens,
                    "timing_breakdown": timing_breakdown,
                    "start_time": start_time,
                    "end_time": end_time,
                })

    asyncio.run(serve())


def run_attention_benchmark(
    args: argparse.Namespace,
    afd_config_dict: dict,
    cmd_queue: mp.Queue,
    result_queue: mp.Queue,
) -> dict[str, Any]:
    """Benchmark controller: sends commands to attention server subprocess."""
    # dummy — attention_gpu is set inside the subprocess
    _ = afd_config_dict  # kept for signature compat

    # Setup power monitor in main process (monitors all GPUs)
    power_monitor: NVMLPowerMonitor | None = None
    all_gpu_ids: list[int] = []
    if getattr(args, "power_monitor", False):
        attn_ids = [int(x) for x in args.attention_gpu.split(",")]
        ffn_ids  = [int(x) for x in args.ffn_gpu.split(",")]
        all_gpu_ids = sorted(set(attn_ids + ffn_ids))
        power_monitor = NVMLPowerMonitor(
            gpu_ids=all_gpu_ids,
            interval_ms=getattr(args, "power_interval_ms", 50.0),
        )
        power_monitor.start()
        print(f"Power monitoring enabled on GPUs {all_gpu_ids} "
              f"(interval={getattr(args, 'power_interval_ms', 50.0):.0f}ms)")

    # num_hidden_layers: read from model config without loading the model
    from transformers import AutoConfig as HFAutoConfig
    from vllm import SamplingParams

    hf_cfg = HFAutoConfig.from_pretrained(args.model, trust_remote_code=False)
    num_hidden_layers = hf_cfg.num_hidden_layers

    required_len = args.input_len + args.output_len

    # Create sampling params
    sampling_params = SamplingParams(
        n=1,
        temperature=1.0,
        top_p=1.0,
        ignore_eos=True,
        max_tokens=args.output_len,
    )

    # Create dummy prompts
    np.random.seed(42)
    dummy_prompt_token_ids = np.random.randint(
        10000, size=(args.batch_size, args.input_len)
    )
    dummy_prompts = [
        {"prompt_token_ids": batch.tolist()}
        for batch in dummy_prompt_token_ids
    ]
    sampling_params_dict = {
        "n": 1, "temperature": 1.0, "top_p": 1.0,
        "ignore_eos": True, "max_tokens": args.output_len,
    }

    def run_iteration() -> tuple[float, int, dict, dict]:
        if power_monitor is not None:
            power_monitor.clear()

        cmd_queue.put({
            "type": "generate",
            "prompts": dummy_prompts,
            "sampling_params": sampling_params_dict,
        })
        res = result_queue.get(timeout=600)
        latency = res["latency"]
        output_tokens = res["output_tokens"]
        timing_breakdown = res["timing_breakdown"]
        start_time = res["start_time"]
        end_time = res["end_time"]

        power_stats: dict = {}
        if power_monitor is not None:
            iter_duration = end_time - start_time
            power_stats["iter"] = power_monitor.avg_power_in_window(
                start_time, end_time, all_gpu_ids)
            prefill_duration = (
                timing_breakdown.get("prefill_attn_compute", 0)
                + timing_breakdown.get("prefill_moe_compute", 0)
                + timing_breakdown.get("prefill_p2p_total", 0)
            )
            if prefill_duration > 0:
                power_stats["prefill"] = power_monitor.avg_power_in_window(
                    start_time, start_time + prefill_duration, all_gpu_ids)
            if prefill_duration > 0 and prefill_duration < iter_duration:
                power_stats["decode"] = power_monitor.avg_power_in_window(
                    start_time + prefill_duration, end_time, all_gpu_ids)

        return latency, output_tokens, timing_breakdown, power_stats

    # Warmup
    print(f"Warming up with {args.num_iters_warmup} iterations...")
    for i in range(args.num_iters_warmup):
        latency, _, _, _ = run_iteration()
        print(f"  Warmup {i+1}/{args.num_iters_warmup}: {latency:.3f}s")

    # Benchmark
    print(f"Running benchmark with {args.num_iters} iterations...")
    latencies = []
    total_output_tokens_list = []
    timing_breakdowns = []
    power_stats_list = []

    for i in range(args.num_iters):
        latency, output_tokens, breakdown, pstats = run_iteration()
        latencies.append(latency)
        total_output_tokens_list.append(output_tokens)
        timing_breakdowns.append(breakdown)
        power_stats_list.append(pstats)
        print(f"  Iter {i+1}/{args.num_iters}: {latency:.3f}s, {output_tokens} tokens")

    # Calculate statistics
    latencies = np.array(latencies)
    avg_output_tokens = np.mean(total_output_tokens_list)

    # Calculate breakdown statistics using REAL phase-specific timing data
    breakdown_stats = {}
    if timing_breakdowns and timing_breakdowns[0]:
        # Aggregate breakdown data across iterations
        p2p_totals = [b.get("p2p_total", 0) for b in timing_breakdowns]
        send_attn_totals = [b.get("send_attn_total", 0) for b in timing_breakdowns]
        recv_ffn_totals = [b.get("recv_ffn_total", 0) for b in timing_breakdowns]

        # Prefill phase timing (REAL data from P2P connector)
        prefill_p2p_totals = [b.get("prefill_p2p_total", 0) for b in timing_breakdowns]
        num_prefill_calls_list = [b.get("num_prefill_calls", 0) for b in timing_breakdowns]

        # Decode phase timing (REAL data from P2P connector)
        decode_p2p_totals = [b.get("decode_p2p_total", 0) for b in timing_breakdowns]
        num_decode_calls_list = [b.get("num_decode_calls", 0) for b in timing_breakdowns]

        # Compute timing (REAL data)
        prefill_attn_compute_totals = [b.get("prefill_attn_compute", 0) for b in timing_breakdowns]
        decode_attn_compute_totals = [b.get("decode_attn_compute", 0) for b in timing_breakdowns]
        prefill_moe_compute_totals = [b.get("prefill_moe_compute", 0) for b in timing_breakdowns]
        decode_moe_compute_totals = [b.get("decode_moe_compute", 0) for b in timing_breakdowns]

        avg_p2p_time = np.mean(p2p_totals)
        avg_send_attn_time = np.mean(send_attn_totals)
        avg_recv_ffn_time = np.mean(recv_ffn_totals)
        avg_total_time = np.mean(latencies)

        # Prefill stats (REAL measured data)
        avg_prefill_p2p = np.mean(prefill_p2p_totals)
        avg_prefill_attn = np.mean(prefill_attn_compute_totals)
        avg_prefill_moe = np.mean(prefill_moe_compute_totals)

        # Decode stats (REAL measured data)
        avg_decode_p2p = np.mean(decode_p2p_totals)
        avg_decode_attn = np.mean(decode_attn_compute_totals)
        avg_decode_moe = np.mean(decode_moe_compute_totals)
        avg_num_decode_calls = np.mean(num_decode_calls_list)

        # Calculate TTFT using REAL measured times
        # TTFT = prefill_attn + prefill_moe + prefill_p2p (all real measured)
        ttft_attn = avg_prefill_attn
        ttft_moe = avg_prefill_moe
        ttft_p2p = avg_prefill_p2p
        ttft_total = ttft_attn + ttft_moe + ttft_p2p

        # If we don't have MoE timing (FFN server side), estimate from total time
        if ttft_moe == 0 and ttft_attn > 0:
            # Estimate: total prefill time - attn - p2p = moe
            # Use P2P ratio to estimate prefill portion of total time
            if avg_p2p_time > 0:
                prefill_time_ratio = avg_prefill_p2p / avg_p2p_time
            else:
                prefill_time_ratio = args.input_len / (args.input_len + args.output_len)
            estimated_ttft = avg_total_time * prefill_time_ratio
            ttft_moe = max(0, estimated_ttft - ttft_attn - ttft_p2p)
            ttft_total = ttft_attn + ttft_moe + ttft_p2p

        # Calculate TPOT using REAL measured times
        num_decode_steps = avg_num_decode_calls / num_hidden_layers if num_hidden_layers > 0 else 0
        if num_decode_steps > 0:
            tpot_attn = avg_decode_attn / num_decode_steps
            tpot_moe = avg_decode_moe / num_decode_steps
            tpot_p2p = avg_decode_p2p / num_decode_steps
            tpot_total = tpot_attn + tpot_moe + tpot_p2p

            # If we don't have MoE timing, estimate
            if tpot_moe == 0 and tpot_attn > 0:
                if avg_p2p_time > 0:
                    decode_time_ratio = avg_decode_p2p / avg_p2p_time
                else:
                    decode_time_ratio = args.output_len / (args.input_len + args.output_len)
                estimated_decode_time = avg_total_time * decode_time_ratio
                tpot_total_est = estimated_decode_time / num_decode_steps
                tpot_moe = max(0, tpot_total_est - tpot_attn - tpot_p2p)
                tpot_total = tpot_attn + tpot_moe + tpot_p2p
        else:
            tpot_attn = 0
            tpot_moe = 0
            tpot_p2p = 0
            tpot_total = 0

        # Calculate ratios
        ttft_attn_ratio = ttft_attn / ttft_total if ttft_total > 0 else 0
        ttft_moe_ratio = ttft_moe / ttft_total if ttft_total > 0 else 0
        ttft_p2p_ratio = ttft_p2p / ttft_total if ttft_total > 0 else 0

        tpot_attn_ratio = tpot_attn / tpot_total if tpot_total > 0 else 0
        tpot_moe_ratio = tpot_moe / tpot_total if tpot_total > 0 else 0
        tpot_p2p_ratio = tpot_p2p / tpot_total if tpot_total > 0 else 0

        # Compute time (total - P2P)
        avg_compute_time = avg_total_time - avg_p2p_time

        breakdown_stats = {
            "ttft": {
                "total_ms": float(ttft_total * 1000),
                "attention_ms": float(ttft_attn * 1000),
                "moe_ms": float(ttft_moe * 1000),
                "p2p_ms": float(ttft_p2p * 1000),
                "attention_ratio": float(ttft_attn_ratio),
                "moe_ratio": float(ttft_moe_ratio),
                "p2p_ratio": float(ttft_p2p_ratio),
            },
            "tpot": {
                "total_ms": float(tpot_total * 1000),
                "attention_ms": float(tpot_attn * 1000),
                "moe_ms": float(tpot_moe * 1000),
                "p2p_ms": float(tpot_p2p * 1000),
                "attention_ratio": float(tpot_attn_ratio),
                "moe_ratio": float(tpot_moe_ratio),
                "p2p_ratio": float(tpot_p2p_ratio),
                "num_decode_steps": float(num_decode_steps),
            },
            "raw": {
                "avg_p2p_time_ms": float(avg_p2p_time * 1000),
                "avg_send_attn_time_ms": float(avg_send_attn_time * 1000),
                "avg_recv_ffn_time_ms": float(avg_recv_ffn_time * 1000),
                "avg_compute_time_ms": float(avg_compute_time * 1000),
                "num_hidden_layers": num_hidden_layers,
                # Prefill phase breakdown
                "prefill_p2p_ms": float(avg_prefill_p2p * 1000),
                "prefill_send_ms": float(np.mean([b.get("prefill_send", 0) for b in timing_breakdowns]) * 1000),
                "prefill_recv_ms": float(np.mean([b.get("prefill_recv", 0) for b in timing_breakdowns]) * 1000),
                "prefill_attn_ms": float(avg_prefill_attn * 1000),
                "prefill_moe_ms": float(avg_prefill_moe * 1000),
                # Decode phase breakdown
                "decode_p2p_total_ms": float(avg_decode_p2p * 1000),
                "decode_send_total_ms": float(np.mean([b.get("decode_send", 0) for b in timing_breakdowns]) * 1000),
                "decode_recv_total_ms": float(np.mean([b.get("decode_recv", 0) for b in timing_breakdowns]) * 1000),
                "decode_attn_total_ms": float(avg_decode_attn * 1000),
                "decode_moe_total_ms": float(avg_decode_moe * 1000),
                "avg_num_decode_calls": float(avg_num_decode_calls),
            }
        }

    # TTFT and TPOT calculation
    if breakdown_stats:
        avg_ttft = breakdown_stats["ttft"]["total_ms"] / 1000
        avg_tpot = breakdown_stats["tpot"]["total_ms"]
    else:
        # Fallback to simple estimation
        avg_ttft = np.mean(latencies) / args.output_len
        avg_tpot = np.mean(latencies) / avg_output_tokens * 1000

    # Aggregate power stats across iterations
    power_results: dict = {}
    if power_monitor is not None and power_stats_list and power_stats_list[0]:
        def _avg_phase(phase: str) -> dict[str, float]:
            samples = [p[phase] for p in power_stats_list if phase in p]
            if not samples:
                return {}
            keys = samples[0].keys()
            return {k: float(sum(s[k] for s in samples) / len(samples)) for k in keys}

        power_results = {
            "iter":    _avg_phase("iter"),
            "prefill": _avg_phase("prefill"),
            "decode":  _avg_phase("decode"),
        }
        power_monitor.stop()

    results = {
        "config": {
            "model": args.model,
            "batch_size": args.batch_size,
            "input_len": args.input_len,
            "output_len": args.output_len,
            "attention_gpu": args.attention_gpu,
            "ffn_gpu": args.ffn_gpu,
            "num_iters": args.num_iters,
            "num_hidden_layers": num_hidden_layers,
        },
        "latency": {
            "mean": float(np.mean(latencies)),
            "median": float(np.median(latencies)),
            "std": float(np.std(latencies)),
            "p50": float(np.percentile(latencies, 50)),
            "p90": float(np.percentile(latencies, 90)),
            "p99": float(np.percentile(latencies, 99)),
        },
        "ttft_ms": {
            "mean": float(avg_ttft * 1000) if not breakdown_stats else breakdown_stats["ttft"]["total_ms"],
        },
        "tpot_ms": {
            "mean": float(avg_tpot),
        },
        "throughput": {
            "tokens_per_second": float(avg_output_tokens / np.mean(latencies)),
        },
        "breakdown": breakdown_stats,
        "power": power_results,
    }

    return results


def print_results(results: dict[str, Any]) -> None:
    """Print benchmark results in a formatted way."""
    config = results["config"]
    latency = results["latency"]
    breakdown = results.get("breakdown", {})

    print("\n" + "=" * 60)
    print("         AFD Latency Benchmark Results")
    print("=" * 60)
    print(f"Model: {config['model']}")
    print(f"Batch Size: {config['batch_size']}")
    print(f"Input Length: {config['input_len']}")
    print(f"Output Length: {config['output_len']}")
    print(f"AFD Config: Attention GPU {config['attention_gpu']}, FFN GPU {config['ffn_gpu']}")
    if "num_hidden_layers" in config:
        print(f"Num Hidden Layers: {config['num_hidden_layers']}")
    print("-" * 60)

    # TTFT Breakdown
    if breakdown and "ttft" in breakdown:
        ttft = breakdown["ttft"]
        print("\n------------------ TTFT Breakdown (Prefill) ------------------")
        print(f"Total TTFT (ms):                     {ttft['total_ms']:.2f}")
        print(f"  ├─ Attention Time (ms):            {ttft['attention_ms']:.2f}  ({ttft['attention_ratio']*100:.1f}%)")
        print(f"  ├─ MoE/FFN Time (ms):              {ttft['moe_ms']:.2f}  ({ttft['moe_ratio']*100:.1f}%)")
        print(f"  └─ P2P Communication (ms):         {ttft['p2p_ms']:.2f}  ({ttft['p2p_ratio']*100:.1f}%)")
    else:
        print("\n------------------ TTFT (Approximate) ------------------")
        print(f"Mean TTFT (ms):                      {results['ttft_ms']['mean']:.2f}")

    # TPOT Breakdown
    if breakdown and "tpot" in breakdown:
        tpot = breakdown["tpot"]
        print("\n------------------ TPOT Breakdown (Decode, per step) --------")
        print(f"Total TPOT (ms):                     {tpot['total_ms']:.2f}")
        print(f"  ├─ Attention Time (ms):            {tpot['attention_ms']:.2f}  ({tpot['attention_ratio']*100:.1f}%)")
        print(f"  ├─ MoE/FFN Time (ms):              {tpot['moe_ms']:.2f}  ({tpot['moe_ratio']*100:.1f}%)")
        print(f"  └─ P2P Communication (ms):         {tpot['p2p_ms']:.2f}  ({tpot['p2p_ratio']*100:.1f}%)")
        print(f"  (Decode steps: {tpot.get('num_decode_steps', 0):.0f})")
    else:
        print("\n------------------ TPOT ------------------")
        print(f"Mean TPOT (ms):                      {results['tpot_ms']['mean']:.2f}")

    # Raw P2P timing data
    if breakdown and "raw" in breakdown:
        raw = breakdown["raw"]
        print("\n------------------ Raw P2P Timing Data ------------------")
        print(f"Avg P2P Total Time (ms):             {raw['avg_p2p_time_ms']:.2f}")
        print(f"Avg Send Attn Time (ms):             {raw['avg_send_attn_time_ms']:.2f}")
        print(f"Avg Recv FFN Time (ms):              {raw['avg_recv_ffn_time_ms']:.2f}")
        print(f"Avg Compute Time (ms):               {raw['avg_compute_time_ms']:.2f}")
        print("\n------------------ Phase-Specific P2P Timing ------------------")
        print(f"Prefill P2P (ms):                    {raw.get('prefill_p2p_ms', 0):.2f}")
        print(f"  ├─ Send (ms):                      {raw.get('prefill_send_ms', 0):.2f}")
        print(f"  └─ Recv (ms):                      {raw.get('prefill_recv_ms', 0):.2f}")
        print(f"Decode P2P Total (ms):               {raw.get('decode_p2p_total_ms', 0):.2f}")
        print(f"  ├─ Send Total (ms):                {raw.get('decode_send_total_ms', 0):.2f}")
        print(f"  └─ Recv Total (ms):                {raw.get('decode_recv_total_ms', 0):.2f}")
        print(f"  (Decode calls: {raw.get('avg_num_decode_calls', 0):.0f})")

    print("\n------------------ Latency Statistics ------------------")
    print(f"Mean Latency (s):                    {latency['mean']:.4f}")
    print(f"Median Latency (s):                  {latency['median']:.4f}")
    print(f"Std Latency (s):                     {latency['std']:.4f}")
    print(f"P90 Latency (s):                     {latency['p90']:.4f}")
    print(f"P99 Latency (s):                     {latency['p99']:.4f}")

    print("\n------------------ Throughput ------------------")
    print(f"Tokens/second:                       {results['throughput']['tokens_per_second']:.2f}")

    # Power stats
    power = results.get("power", {})
    if power:
        print("\n------------------ Power Consumption ------------------")
        for phase, label in [("iter", "Whole Iteration"), ("prefill", "Prefill Phase"), ("decode", "Decode Phase")]:
            if phase in power and power[phase]:
                p = power[phase]
                print(f"{label}:")
                for k, v in p.items():
                    if k == "total":
                        print(f"  Total Avg Power (W):               {v:.1f}")
                    else:
                        print(f"  GPU {k} Avg Power (W):             {v:.1f}")

    print("=" * 60 + "\n")


def main(args: argparse.Namespace) -> dict[str, Any]:
    """Main entry point for AFD latency benchmark."""
    print("=" * 60)
    print("Starting AFD Latency Benchmark")
    print("=" * 60)

    # Parse GPU configuration
    num_attn_gpus = len(args.attention_gpu.split(","))
    num_ffn_gpus = len(args.ffn_gpu.split(","))

    if num_attn_gpus != num_ffn_gpus:
        raise ValueError(
            f"Number of Attention GPUs ({num_attn_gpus}) must equal "
            f"number of FFN GPUs ({num_ffn_gpus})"
        )

    bench_args = {
        "dtype": getattr(args, "dtype", "auto"),
        "max_model_len": getattr(args, "max_model_len", None),
        "gpu_memory_utilization": getattr(args, "gpu_memory_utilization", 0.9),
        "trust_remote_code": getattr(args, "trust_remote_code", False),
    }

    # Queues for main <-> attention server communication
    cmd_queue: mp.Queue = mp.Queue()
    result_queue: mp.Queue = mp.Queue()

    # Events
    ffn_ready_event = mp.Event()
    ffn_stop_event = mp.Event()
    attn_ready_event = mp.Event()
    attn_stop_event = mp.Event()

    # Start FFN server process
    print(f"Starting FFN server on GPU(s) {args.ffn_gpu}...")
    ffn_process = mp.Process(
        target=run_ffn_server,
        args=(
            args.model,
            args.ffn_gpu,
            args.afd_port,
            num_ffn_gpus,
            ffn_ready_event,
            ffn_stop_event,
        ),
    )
    ffn_process.start()

    # Start attention server process
    print(f"Starting Attention server on GPU(s) {args.attention_gpu}...")
    attn_process = mp.Process(
        target=run_attention_server,
        args=(
            args.model,
            args.attention_gpu,
            args.afd_port,
            num_attn_gpus,
            cmd_queue,
            result_queue,
            attn_ready_event,
            attn_stop_event,
            bench_args,
        ),
    )
    attn_process.start()

    # Wait for both servers to be ready
    print("Waiting for FFN server to be ready...")
    ffn_ready_event.wait(timeout=300)
    print("Waiting for Attention server to be ready...")
    attn_ready_event.wait(timeout=300)
    time.sleep(2)

    try:
        print(f"Running benchmark (Attention GPU(s) {args.attention_gpu}, FFN GPU(s) {args.ffn_gpu})...")
        afd_config = {}  # no longer needed by controller
        results = run_attention_benchmark(args, afd_config, cmd_queue, result_queue)
        print_results(results)

        if args.output_json:
            os.makedirs(os.path.dirname(args.output_json) or ".", exist_ok=True)
            with open(args.output_json, "w") as f:
                json.dump(results, f, indent=2)
            print(f"Results saved to {args.output_json}")

        return results

    finally:
        # Stop attention server
        print("Stopping Attention server...")
        cmd_queue.put({"type": "STOP"})
        attn_stop_event.set()
        attn_process.join(timeout=15)
        if attn_process.is_alive():
            attn_process.terminate()
            attn_process.join()

        # Stop FFN server
        print("Stopping FFN server...")
        ffn_stop_event.set()
        ffn_process.join(timeout=10)
        if ffn_process.is_alive():
            ffn_process.terminate()
            ffn_process.join()
        print("All servers stopped.")


if __name__ == "__main__":
    parser = FlexibleArgumentParser(
        description="AFD (Attention-FFN Disaggregation) Latency Benchmark"
    )
    parser.add_argument("model", type=str, help="Model name or path")
    parser = add_cli_args(parser)
    args = parser.parse_args()
    main(args)
