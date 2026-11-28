#!/bin/bash

# 从命令行第一个参数取 seed，不传则用默认 3487
SEED=${1:-3487}
echo "[Shell] Using seed = ${SEED}"

export MODEL_DIR="/hy-tmp/CCRE-BARD/runs/synapse_experiment/"
ulimit -n 65535

CUDA_VISIBLE_DEVICES=0 python main.py \
    --data_config synapse \
    --model_config ccre_bard \
    --trainer_config sgd_trainer_1_batch \
    --seed ${SEED} \
    --save_checkpoint