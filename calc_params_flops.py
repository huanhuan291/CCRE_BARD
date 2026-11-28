

import argparse
import os

import numpy as np
import torch
import torch.nn as nn

from trainer import dice
from utils.data_utils import get_loader, get_loader_msd_pancreas
from monai.inferers import sliding_window_inference
import yaml
from calflops import calculate_flops  

from models.CCRE_BARD_model import CCREBARD

def set_configs(args):
    with open(os.path.join("configs/datasets", f"{args.data_config}.yaml"), "r") as f:
        data_config = yaml.safe_load(f)
    with open(os.path.join("configs/models", f"{args.model_config}.yaml"), "r") as f:
        model_config = yaml.safe_load(f)
    with open(os.path.join("configs/trainers", f"{args.trainer_config}.yaml"), "r") as f:
        trainer_config = yaml.safe_load(f)
    
    for config in [data_config, model_config, trainer_config]:
        for k, v in config.items():
            setattr(args, k, v)

    args.iter_per_epoch =  250 // (args.crop_nums * args.batch_size // 2) if args.crop_nums * args.batch_size > 1 else 250
    print("Iter per epoch:", args.iter_per_epoch)
    print("batch size:", args.batch_size)


parser = argparse.ArgumentParser(description="CCRE-BARD parameter / FLOPs calculation")
parser.add_argument(
    "--pretrained_dir", default="./pretrained_models/", type=str, help="pretrained checkpoint directory"
)
parser.add_argument("--data_dir", default="/dataset/dataset0/", type=str, help="dataset directory")
parser.add_argument("--json_list", default="dataset.json", type=str, help="dataset json file")
parser.add_argument(
    "--pretrained_model_name", default="model_historical_best.pt", type=str, help="pretrained model name"
)
parser.add_argument(
    "--saved_checkpoint", default="ckpt", type=str, help="Supports torchscript or ckpt pretrained checkpoint type"
)
parser.add_argument("--hidden_size", default=768, type=int, help="hidden size for the model encoder")
parser.add_argument("--feature_size", default=32, type=int, help="feature size dimention")
parser.add_argument("--infer_overlap", default=0.5, type=float, help="sliding window inference overlap")
parser.add_argument("--in_channels", default=1, type=int, help="number of input channels")
parser.add_argument("--out_channels", default=9, type=int, help="number of output channels")
parser.add_argument("--model_name", default="ccre-bard", type=str, help="model name")
parser.add_argument("--dataset_name", default="synapse", type=str, help="model name")
parser.add_argument("--a_min", default=-175.0, type=float, help="a_min in ScaleIntensityRanged")
parser.add_argument("--a_max", default=250.0, type=float, help="a_max in ScaleIntensityRanged")
parser.add_argument("--b_min", default=0.0, type=float, help="b_min in ScaleIntensityRanged")
parser.add_argument("--b_max", default=1.0, type=float, help="b_max in ScaleIntensityRanged")
parser.add_argument("--space_x", default=1.5, type=float, help="spacing in x direction")
parser.add_argument("--space_y", default=1.5, type=float, help="spacing in y direction")
parser.add_argument("--space_z", default=2.0, type=float, help="spacing in z direction")
parser.add_argument("--roi_x", default=128, type=int, help="roi size in x direction")
parser.add_argument("--roi_y", default=128, type=int, help="roi size in y direction")
parser.add_argument("--roi_z", default=128, type=int, help="roi size in z direction")
parser.add_argument("--distributed", action="store_true", help="start distributed training")
parser.add_argument("--workers", default=8, type=int, help="number of workers")
parser.add_argument("--RandFlipd_prob", default=0.2, type=float, help="RandFlipd aug probability")
parser.add_argument("--RandRotate90d_prob", default=0.2, type=float, help="RandRotate90d aug probability")
parser.add_argument("--RandScaleIntensityd_prob", default=0.1, type=float, help="RandScaleIntensityd aug probability")
parser.add_argument("--RandShiftIntensityd_prob", default=0.1, type=float, help="RandShiftIntensityd aug probability")
parser.add_argument("--norm_name", default="instance", type=str, help="normalization layer type in decoder")
parser.add_argument("--crop_nums", default=4, help="calculate memory")

# Config path
parser.add_argument("--data_config", default="synapse", type=str, help="path to data config file")
parser.add_argument("--model_config", default="ccre_bard", type=str, help="path to model config file")
parser.add_argument("--trainer_config", default="sgd_trainer_1_batch", type=str, help="path to train config file")


def main():
    args = parser.parse_args()
    args.test_mode = True
    set_configs(args)

    if args.model_name == "ccre-bard":
        model = CCREBARD(
            in_chans=args.in_channels,
            out_chans=args.out_channels,
            depths=args.depths,
            fft_nums=args.fft_nums,
            feat_size=args.feature_size,
            hidden_size=args.hidden_size,
            ds=args.deep_supervision,
            in_shpae=[args.roi_x, args.roi_y, args.roi_z],
            )
    else:
        raise ValueError("Unsupported model " + str(args.model_name))
        
    # calflops  
    flops, macs, params = calculate_flops(model.cuda(), input_shape=(1, 1, 128, 128, 128))  
    print(flops)
    print(macs)
    print(params)        
    print(args.model_name)

if __name__ == "__main__":
    main()
