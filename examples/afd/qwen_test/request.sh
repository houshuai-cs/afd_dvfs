curl -v http://0.0.0.0:8000/v1/chat/completions \
-H 'Content-Type: application/json' \
-d \
'{ "model": "/share/models/Qwen3-30B-A3B",
"messages": [
{"role": "user", "content": "1 3 5 7 9有什么规律"} ],
"temperature": 0.6,
"repetition_penalty": 1.0,
"top_p": 0.95,
"top_k": 40,
"max_tokens": 64,
"stream": false,
"enable_thinking": false}'
