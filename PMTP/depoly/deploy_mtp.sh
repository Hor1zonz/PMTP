python3 -m vllm.entrypoints.openai.api_server --host 0.0.0.0 --port 8080 \
  --model model/PMTP_model \
  --served-model-name PMTP_model \
  --dtype auto \
  --tensor-parallel-size 1 \
  --max-model-len 16384 \
  --gpu-memory-utilization 0.8 \
  --trust-remote-code \
  --speculative-config '{"method":"medusa","model":"model/PMTP_heads","num_speculative_tokens":9}' \