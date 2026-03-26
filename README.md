# PMTP
Repository for ECCV2026 P-MTP: Efficient Document Parsing via Multi-Token Prediction with Progressive Depth Scaling
# Quick Start

## Training Environment
conda create -n PMTP python==3.11  
conda activate PMTP  
pip install torch==2.5.0 torchvision==0.20.0 torchaudio==2.5.0  
pip install -r requirements.txt  
Replace the content of the file PMTP/lib/python3.11/site-packages/transformers/models/qwen3_vl/modeling_qwen3_vl.py with the content from modeling_qwen3_vl_train.py  
Replace the original swift environment with the new swift environment

## Training Script
sh mtp.sh

## Deployment Environment
conda create -n vllm_mtp python==3.11  
pip install vllm==0.11.0  
pip install transformers==4.57.3  
Replace the original vllm environment with the new vllm environment  

## Model Splitting
python model_extract.py  
add config.json in mtp heads dir

## Deployment Script
sh deploy_mtp.sh  

## Transformers Inference
Replace the content of the file vllm_mtp/lib/python3.11/site-packages/transformers/models/qwen3_vl/modeling_qwen3_vl.py with the content from modeling_qwen3_vl_transformers.py

python mtp_transformers_inference.py