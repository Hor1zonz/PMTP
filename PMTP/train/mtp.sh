CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 \
IMAGE_MAX_TOKEN_NUM=2048 \
NPROC_PER_NODE=8 \
swift sft \
    --model mode/Qwen3-VL-2B_PubTabNet_sft\
    --train_type full \
    --deepspeed zero2 \
    --dataset dataset/PubTabNet_train.jsonl\
    --torch_dtype bfloat16 \
    --num_train_epochs 1 \
    --freeze_aligner false \
    --freeze_vit false \
    --per_device_train_batch_size 1 \
    --per_device_eval_batch_size 1 \
    --learning_rate 1e-5 \
    --gradient_accumulation_steps 2 \
    --eval_steps 100000000 \
    --save_steps 1000 \
    --save_total_limit 2 \
    --logging_steps 5 \
    --max_length 8192 \
    --gradient_checkpointing false \
    --output_dir output/Qwen3-VL-2B_PubTabNet_sft_mtp \
    --warmup_ratio 0.05 \
    --dataloader_num_workers 16 \
    --dataset_num_proc 32 \
    --mtp_config '{"freeze_main_backbone": false, "mtp_loss_weights": [1 ,1 ,1, 1, 1, 1, 1, 1, 1, 1], "num_tokens": 10, "mtp_lr_multipliers": [5, 5, 5, 5, 5, 5, 5, 5, 5]}' \
    --model_author swift \
    --packing true \
    --attn_impl flash_attn 
