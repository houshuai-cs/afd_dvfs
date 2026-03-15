#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""
AFD Latency Benchmark - Standalone Script

Benchmark the latency of AFD (Attention-FFN Disaggregation) mode.
Measures TTFT, TPOT, and provides breakdown by Attention/MoE/P2P.

Usage:
    # Basic test (2 GPUs, 1A1F)
    python benchmark_afd_latency.py /path/to/model \
        --batch-size 8 --input-len 128 --output-len 128 \
        --attention-gpu 0 --ffn-gpu 1

    # 4 GPU test (2A2F)
    python benchmark_afd_latency.py /path/to/model \
        --batch-size 16 --input-len 256 --output-len 256 \
        --attention-gpu 0,1 --ffn-gpu 2,3 \
        --tensor-parallel-size 2
"""

import sys
import os

# Add vllm to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from vllm.utils.argparse_utils import FlexibleArgumentParser
from vllm.benchmarks.afd_latency import add_cli_args, main


if __name__ == "__main__":
    parser = FlexibleArgumentParser(
        description="AFD (Attention-FFN Disaggregation) Latency Benchmark"
    )
    parser.add_argument("model", type=str, help="Model name or path")
    parser = add_cli_args(parser)
    args = parser.parse_args()
    main(args)
