export NCCL_SOCKET_IFNAME=eth0
export GLOO_SOCKET_IFNAME=lo
export MASTER_IP=127.0.0.1
export MASTER_PORT=29500
export CUDA_VISIBLE_DEVICES=0,1
vllm serve /share/models/deepseek-v2-lite  --tensor_parallel_size=2 --enable_expert_parallel --enforce_eager --additional-config='{"role":"attn", "afd_size":"2a2f"}'
