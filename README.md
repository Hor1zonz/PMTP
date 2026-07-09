# P-MTP: Efficient Document Parsing via Multi-Token Prediction with Progressive Depth Scaling

**ECCV 2026**

[![Paper](https://img.shields.io/badge/arXiv-2606.24447-b31b1b.svg)](https://arxiv.org/abs/2606.24447)
[![WeChat Article](https://img.shields.io/badge/WeChat-Official%20Article-07C160.svg)](https://mp.weixin.qq.com/s/MOvWpC8GRK9zCfv2cHDAOA)

> **Paper**: [P-MTP: Efficient Document Parsing via Multi-Token Prediction with Progressive Depth Scaling](https://arxiv.org/abs/2606.24447)  
> **Official Introduction**: [WeChat Article (ECCV 2026)](https://mp.weixin.qq.com/s/MOvWpC8GRK9zCfv2cHDAOA)

---

## Overview

P-MTP introduces a novel approach to efficient document parsing by combining **Multi-Token Prediction (MTP)** with **Progressive Depth Scaling** and **Confidence-Gated Dynamic Drafting**. The key insight is that document parsing tasks exhibit strong sequential token dependencies that can be exploited to predict multiple tokens simultaneously, significantly reducing inference latency without sacrificing parsing accuracy.

### Architecture

![P-MTP Framework](images/framework.png)

---

## Evaluation

![Evaluation Results](images/eval.png)

---

## Quick Start

### Training Environment

```bash
conda create -n PMTP python==3.11
conda activate PMTP
pip install torch==2.5.0 torchvision==0.20.0 torchaudio==2.5.0
pip install -r requirements.txt
```

Replace the content of `PMTP/lib/python3.11/site-packages/transformers/models/qwen3_vl/modeling_qwen3_vl.py` with the content from `modeling_qwen3_vl_train.py`.

Replace the original swift environment with the new swift environment.

### Training Script

```bash
sh mtp.sh
```

### Deployment Environment

```bash
conda create -n vllm_mtp python==3.11
pip install vllm==0.11.0
pip install transformers==4.57.3
```

Replace the original vllm environment with the new vllm environment.

### Model Splitting

```bash
python model_extract.py
```

Add `config.json` in the mtp heads directory.

### Deployment Script

```bash
sh deploy_mtp.sh
```

### Transformers Inference

Replace the content of `vllm_mtp/lib/python3.11/site-packages/transformers/models/qwen3_vl/modeling_qwen3_vl.py` with the content from `modeling_qwen3_vl_transformers.py`.

```bash
python mtp_transformers_inference.py
```

---

## Citation

If you find P-MTP useful in your research, please cite:

```bibtex
@inproceedings{pmtp2026,
  title     = {P-MTP: Efficient Document Parsing via Multi-Token Prediction with Progressive Depth Scaling},
  booktitle = {European Conference on Computer Vision (ECCV)},
  year      = {2026},
  url       = {https://arxiv.org/abs/2606.24447}
}
```

---

## Links

- Paper: https://arxiv.org/abs/2606.24447
- Official Introduction (WeChat): https://mp.weixin.qq.com/s/MOvWpC8GRK9zCfv2cHDAOA
