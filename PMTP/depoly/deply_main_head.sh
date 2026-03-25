export PYTHONUNBUFFERED=1
export CUDNN_HOME=/usr/local/cuda-12.8/
CUDA_VISIBLE_DEVICES=1 \
python3 -m vllm.entrypoints.openai.api_server --host 0.0.0.0 --port 8080 \
  --model /root/paddlejob/workspace/env_xiangle/models/PubTabNet_sft\
  --served-model-name Qwen_MTP \
  --dtype auto \
  --tensor-parallel-size 1 \
  --max-model-len 4096 \
  --max-num-seqs 512 \
  --gpu-memory-utilization 0.8 \
  --trust-remote-code \