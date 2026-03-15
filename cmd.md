# 集中式
```bash
vllm serve /share/models/deepseek-v2-lite/ -tp 2

vllm bench serve   --backend vllm   --model /share/models/deepseek-v2-lite/   --dataset-name sonnet   --dataset-path /workspace/afd_dvfs/afd_latest/vllm/benchmarks/sonnet.txt   --port 8000 --num-prompts 100

```


# AF分离
## ffn
```bash 
CUDA_VISIBLE_DEVICES=0 vllm fserver "/share/models/deepseek-v2-lite/" \
  --tensor_parallel_size=1 \
  --enable_expert_parallel \
  --enforce_eager \
  --afd-config '{"afd_connector":"p2pconnector", "num_afd_stages":"2", "afd_role": "ffn", "afd_host":"127.0.0.1", "afd_port":"29500", "afd_extra_config":{"afd_size":"1A1F"}}'
```

## atten
```bash
CUDA_VISIBLE_DEVICES=1 vllm serve "/share/models/deepseek-v2-lite/" \
  --tensor_parallel_size=1 \
  --enable_expert_parallel \
  --enforce_eager \
  --enable-dbo \
  --dbo-prefill-token-threshold 12 \
  --dbo-decode-token-threshold 2 \
  --afd-config '{"afd_connector":"p2pconnector", "afd_role": "attention", "afd_host":"127.0.0.1", "afd_port":"29500", "num_afd_stages":"2", "afd_extra_config":{"afd_size":"1A1F"}}'
```



