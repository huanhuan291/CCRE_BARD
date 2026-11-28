ulimit -n 65535
CUDA_VISIBLE_DEVICES=0 python test.py  \
    --feature_size 32 --infer_overlap 0.3 \
    --pretrained_dir  /hy-tmp/CCRE-BARD/runs/synapse_experiment/ \
    --pretrained_model_name model_historical_best.pt \
    --data_config synapse \
    --model_config ccre_bard \
    --trainer_config test 
