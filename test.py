

import argparse
import os
import yaml
import numpy as np
import torch
import torch.nn as nn
import pandas as pd
import time
from tqdm import tqdm
import matplotlib.pyplot as plt
import nibabel as nib

from nibabel.processing import resample_from_to, resample_to_output

# MONAI and Scipy imports for data handling and post-processing
from monai.inferers import sliding_window_inference
from scipy.ndimage import label, binary_closing

# Your model and utility imports
from trainer import dice
from cal_metrics import hd
from cal_metrics import hd95
from utils.data_utils import get_loader, get_loader_msd_pancreas  

from models.CCRE_BARD_model import CCREBARD
from loss_function.deep_supervision import MultipleOutputLoss2


ORGAN_COLOR_MAP = {
    1:  (158/255, 108/255, 163/255),  # 1: Spleen (脾脏)
    2:  (185/255, 102/255, 84/255),   # 2: RKid   (右肾)
    3:  (133/255, 33/255,  35/255),   # 3: LKid   (左肾)
    4:  (139/255, 149/255, 96/255),   # 4: Gal    (胆囊)
    5:  (211/255, 172/255, 143/255),  # 5: Eso    (食管)
    6:  (129/255, 231/255, 129/255),  # 6: Liv    (肝脏)
    7:  (128/255, 231/255, 230/255),  # 7: Sto    (胃)
    8:  (228/255, 229/255, 127/255),  # 8: Aor    (主动脉)
    9:  (229/255, 179/255, 230/255),  # 9: ICV    (下腔静脉)
    10: (233/255, 1/255,   209/255),  # 10: PSV   (门静脉)
    11: (0/255,   122/255, 171/255),  # 11: Pan   (胰腺)
    12: (249/255, 187/255, 150/255),  # 12: RAG   (右肾上腺)
    13: (220/255, 245/255, 19/255),   # 13: LAG   (左肾上腺)
}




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


def post_process_predictions(mask_3d, min_volume_voxels=50):
    
    labels_out, num_features = label(mask_3d)

    if num_features == 0:
        return mask_3d

    volumes = np.bincount(labels_out.ravel())[1:]

    new_mask = np.zeros_like(mask_3d, dtype=bool)

    for component_label, volume in enumerate(volumes, 1):
        if volume >= min_volume_voxels:
            new_mask[labels_out == component_label] = True

    return new_mask.astype(mask_3d.dtype)


BTCV_ID_TO_NAME = {
    1: "spl", 2: "RK", 3: "Lk", 4: "Gal", 5: "Eso", 6: "Liv", 7: "Sto",
    8: "Aor", 9: "IVC", 10: "Psv", 11: "Pan", 12: "Rag", 13: "Lag"
}

SYNAPSE_ID_TO_NAME = {
    1: "spl", 2: "LK", 3: "Rk", 4: "Gal", 5: "Eso", 6: "Liv", 7: "Sto",
    8: "Aor", 9: "IVC", 10: "Psv", 11: "Pan", 12: "Rag", 13: "Lag"
}

# FLARE2022 multi-organ labels. The names are only used to look up the
# isolated-component volume threshold in ORGAN_NAME_TO_VOLUME_THRESHOLD
# (all thresholds default to 50), so they do not affect Dice / HD95.
# If your FLARE pre-processing uses a different label order, adjust here.
FLARE_ID_TO_NAME = {
    1: "Liv", 2: "spl", 3: "LK", 4: "RK", 5: "Gal", 6: "Eso", 7: "Sto",
    8: "Aor", 9: "IVC", 10: "Psv", 11: "Pan", 12: "Rag", 13: "Lag"
}

ORGAN_NAME_TO_VOLUME_THRESHOLD = {
    "spl": 50, "RK": 50, "Lk": 50, "LK": 50, "Rk": 50,
    "Liv": 50, "Sto": 50, "Aor": 50, "IVC": 50,
    "Gal": 50, "Eso": 50, "Psv": 50, "Pan": 50, "Rag": 50, "Lag": 50
}

from monai.data import load_decathlon_datalist, Dataset, DataLoader
from monai import transforms

def _to_numpy_meta(x):
    if isinstance(x, torch.Tensor):
        return x.detach().cpu().numpy()
    return np.asarray(x)

def _extract_crop_bbox(batch):
    start = batch.get("foreground_start_coord", None)
    end = batch.get("foreground_end_coord", None)
    if start is None or end is None: return None, None
    start, end = _to_numpy_meta(start), _to_numpy_meta(end)
    if start.ndim >= 2: start = start[0]
    if end.ndim >= 2: end = end[0]
    return np.asarray(start, dtype=np.int64).tolist(), np.asarray(end, dtype=np.int64).tolist()

def _build_case_name(path):
    case_name = os.path.basename(path)
    if case_name.endswith(".nii.gz"): return case_name.replace(".nii.gz", "_pred.nii.gz")
    if case_name.endswith(".nii"): return case_name.replace(".nii", "_pred.nii.gz")
    return case_name.split(".")[0] + "_pred.nii.gz"

def restore_prediction_to_original_space(pred_array, batch, args):
    label_path = batch["label_meta_dict"]["filename_or_obj"][0]
    original_label_nii = nib.load(label_path)
    start_coord, end_coord = _extract_crop_bbox(batch)

    if start_coord is not None and end_coord is not None:
        ras_label_nii = nib.as_closest_canonical(original_label_nii)
        processed_label_nii = resample_to_output(ras_label_nii, voxel_sizes=(float(args.space_x), float(args.space_y), float(args.space_z)), order=0)
        full_pred = np.zeros(processed_label_nii.shape, dtype=np.uint8)
        sx, sy, sz = [int(v) for v in start_coord]
        ex, ey, ez = [int(v) for v in end_coord]
        target_shape = full_pred.shape
        px, py, pz = pred_array.shape

        ex = min(ex, target_shape[0], sx + px)
        ey = min(ey, target_shape[1], sy + py)
        ez = min(ez, target_shape[2], sz + pz)

        fill_x, fill_y, fill_z = max(0, ex - sx), max(0, ey - sy), max(0, ez - sz)
        full_pred[sx:ex, sy:ey, sz:ez] = pred_array[:fill_x, :fill_y, :fill_z]
        pred_in_processed_space = nib.Nifti1Image(full_pred.astype(np.float32), processed_label_nii.affine)
    else:
        processed_affine = _to_numpy_meta(batch["image_meta_dict"]["affine"])[0]
        pred_in_processed_space = nib.Nifti1Image(pred_array.astype(np.float32), processed_affine)

    pred_resampled = resample_from_to(pred_in_processed_space, original_label_nii, order=0)
    pred_data = np.round(pred_resampled.get_fdata()).astype(np.uint8)
    return nib.Nifti1Image(pred_data, original_label_nii.affine, original_label_nii.header), label_path

def save_pred_to_nii(pred_array, batch, save_dir, args):
    out_nii, label_path = restore_prediction_to_original_space(pred_array, batch, args)
    os.makedirs(save_dir, exist_ok=True)
    save_path = os.path.join(save_dir, _build_case_name(label_path))
    nib.save(out_nii, save_path)


def visualize_training_set(args, model, vis_save_dir, nii_save_dir):
    print("\n" + "="*50)
   
    
    val_transform = transforms.Compose([
        transforms.LoadImaged(keys=["image", "label"]),
        transforms.AddChanneld(keys=["image", "label"]),
        transforms.Orientationd(keys=["image", "label"], axcodes="RAS"),
        transforms.Spacingd(keys=["image", "label"], pixdim=(args.space_x, args.space_y, args.space_z), mode=("bilinear", "nearest")),
        transforms.ScaleIntensityRanged(keys=["image"], a_min=args.a_min, a_max=args.a_max, b_min=args.b_min, b_max=args.b_max, clip=True),
        transforms.CropForegroundd(keys=["image", "label"], source_key="image"),
        transforms.ToTensord(keys=["image", "label"]),
    ])

    datalist_json = os.path.join(args.data_dir, args.json_list)
    train_files = load_decathlon_datalist(datalist_json, True, "training", base_dir=args.data_dir)
    train_ds = Dataset(data=train_files, transform=val_transform)
    train_loader_vis = DataLoader(train_ds, batch_size=1, shuffle=False, num_workers=args.workers)

    split_save_dir = os.path.join(vis_save_dir, "train")
    os.makedirs(split_save_dir, exist_ok=True)

    nii_train_dir = os.path.join(nii_save_dir, "train")
    os.makedirs(nii_train_dir, exist_ok=True)

    model.eval()
    with torch.no_grad():
        for batch in tqdm(train_loader_vis, desc="Visualizing Train Set"):
            val_inputs, val_labels = (batch["image"].cuda(), batch["label"].cuda())
            img_name = os.path.basename(batch["image_meta_dict"]["filename_or_obj"][0])

            val_outputs = sliding_window_inference(val_inputs, (args.roi_x, args.roi_y, args.roi_z), 4, model, overlap=args.infer_overlap)
            raw_val_outputs = torch.softmax(val_outputs, 1).cpu().numpy()
            raw_val_outputs = np.argmax(raw_val_outputs, axis=1).astype(np.uint8)[0]


            save_pred_to_nii(raw_val_outputs, batch, nii_train_dir, args)
    print(f"训练集可视化图片已成功保存至: {split_save_dir}")
    print(f"训练集 3D NIfTI 已成功保存至: {nii_train_dir}")
    print("="*50 + "\n")

def main():
    parser = argparse.ArgumentParser(description="CCRE-BARD segmentation pipeline")
    parser.add_argument("--pretrained_dir", default="./pretrained_models/", type=str,
                        help="pretrained checkpoint directory")
    parser.add_argument("--data_dir", default="/dataset/dataset0/", type=str, help="dataset directory")
    parser.add_argument("--json_list", default="dataset.json", type=str, help="dataset json file")
    parser.add_argument("--pretrained_model_name", default="model_historical_best.pt", type=str,
                        help="pretrained model name")
    parser.add_argument("--saved_checkpoint", default="ckpt", type=str,
                        help="Supports torchscript or ckpt pretrained checkpoint type")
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
    parser.add_argument("--RandScaleIntensityd_prob", default=0.1, type=float,
                        help="RandScaleIntensityd aug probability")
    parser.add_argument("--RandShiftIntensityd_prob", default=0.1, type=float,
                        help="RandShiftIntensityd aug probability")
    parser.add_argument("--norm_name", default="instance", type=str, help="normalization layer type in decoder")

    # Config path
    parser.add_argument("--data_config", default="synapse", type=str,
                        help="path to data config file")
    parser.add_argument("--model_config", default="ccre_bard", type=str,
                        help="path to model config file")
    parser.add_argument("--trainer_config", default="sgd_trainer_1_batch", type=str,
                        help="path to train config file")

    args = parser.parse_args()
    args.test_mode = True

    set_configs(args=args)

    val_loader = get_loader(args)
    if "msd" in args.dataset_name:
        val_loader = get_loader_msd_pancreas(args)

    pretrained_dir = args.pretrained_dir
    model_name = args.pretrained_model_name
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    pretrained_pth = os.path.join(pretrained_dir, model_name)
    
    if 'btcv' in args.dataset_name.lower():
        id_to_name_map = BTCV_ID_TO_NAME
        print("Using BTCV dataset ID-to-Name mapping.")
    elif 'synapse' in args.dataset_name.lower():
        id_to_name_map = SYNAPSE_ID_TO_NAME
        print("Using Synapse dataset ID-to-Name mapping.")
    elif 'flare' in args.dataset_name.lower():
        id_to_name_map = FLARE_ID_TO_NAME
        print("Using FLARE dataset ID-to-Name mapping.")
    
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

    model_dict = torch.load(pretrained_pth)['state_dict']
    model.load_state_dict(model_dict, strict=False)
    model.eval()
    model.to(device)

    save_root = os.path.join("evaluation", args.dataset_name + '_' + args.variant + '-' + args.model_name)
    os.makedirs(save_root, exist_ok=True)

    vis_save_dir = os.path.join(save_root, "visualizations")
    os.makedirs(vis_save_dir, exist_ok=True)
    nii_save_dir = os.path.join(save_root, "nii_outputs")
    os.makedirs(nii_save_dir, exist_ok=True)
    print(f"可视化结果将保存在: {vis_save_dir} (val/ 子文件夹)")
    print(f"3D NIfTI 预测结果将保存在: {nii_save_dir}")

    if args.dataset_name == 'synapse':
        dice_1_list = []
        dice_2_list = []
        dice_3_list = []
        dice_4_list = []
        dice_5_list = []
        dice_6_list = []
        dice_7_list = []
        dice_8_list = []
        dice_9_list = []
        dice_10_list = []
        dice_11_list = []
        dice_12_list = []
        dice_13_list = []
        with torch.no_grad():
            dice_list_case = []
            hd_list_case = []
            start_time = time.time()
            for i, batch in enumerate(tqdm(val_loader)):
                val_inputs, val_labels = (batch["image"].cuda(), batch["label"].cuda())
                
                img_name = os.path.basename(batch["image_meta_dict"]["filename_or_obj"][0])
                val_outputs = sliding_window_inference(val_inputs, (args.roi_x, args.roi_y, args.roi_z), 4, model,
                                                       overlap=args.infer_overlap)
                raw_val_outputs = torch.softmax(val_outputs, 1).cpu().numpy()
                raw_val_outputs = np.argmax(raw_val_outputs, axis=1).astype(np.uint8)[0]
                val_labels_np = val_labels.cpu().numpy()[0, 0, :, :, :]
                
                #processed_val_outputs = raw_val_outputs.copy()
                
                processed_val_outputs = np.zeros_like(raw_val_outputs, dtype=np.uint8)
                for organ_class_id in range(1, args.out_channels):
                   organ_mask = (raw_val_outputs == organ_class_id)
                   if np.any(organ_mask):
                       organ_name = id_to_name_map.get(organ_class_id)
                       if organ_name:
                           min_volume = ORGAN_NAME_TO_VOLUME_THRESHOLD.get(organ_name, 50)
                           processed_organ_mask = post_process_predictions(organ_mask, min_volume_voxels=min_volume)
                           processed_val_outputs[processed_organ_mask] = organ_class_id
                       else:
                           processed_val_outputs[organ_mask] = organ_class_id
                
                
                split_nii_dir = os.path.join(nii_save_dir, "val")
                os.makedirs(split_nii_dir, exist_ok=True)
                save_pred_to_nii(processed_val_outputs.astype(np.uint8), batch, split_nii_dir, args)

                dice_list_sub = []
                hd_list_sub = []
                for organ_id in range(1, args.out_channels):
                    organ_Dice = dice(processed_val_outputs == organ_id, val_labels_np == organ_id) * 100
                    organ_HD = hd95(processed_val_outputs == organ_id, val_labels_np == organ_id)
                    dice_list_sub.append(organ_Dice)
                    hd_list_sub.append(organ_HD)
                    if organ_id == 1:
                        dice_1_list.append(organ_Dice)
                    elif organ_id == 2:
                        dice_2_list.append(organ_Dice)
                    elif organ_id == 3:
                        dice_3_list.append(organ_Dice)
                    elif organ_id == 4:
                        dice_4_list.append(organ_Dice)
                    elif organ_id == 5:
                        dice_5_list.append(organ_Dice)
                    elif organ_id == 6:
                        dice_6_list.append(organ_Dice)
                    elif organ_id == 7:
                        dice_7_list.append(organ_Dice)
                    elif organ_id == 8:
                        dice_8_list.append(organ_Dice)
                    elif organ_id == 9:
                        dice_9_list.append(organ_Dice)
                    elif organ_id == 10:
                        dice_10_list.append(organ_Dice)
                    elif organ_id == 11:
                        dice_11_list.append(organ_Dice)
                    elif organ_id == 12:
                        dice_12_list.append(organ_Dice)
                    elif organ_id == 13:
                        dice_13_list.append(organ_Dice)
                mean_dice = np.mean(dice_list_sub)
                mean_hd = np.mean(hd_list_sub)
                dice_list_case.append(mean_dice)
                hd_list_case.append(mean_hd)
            
            print("Overall Mean Dice: {}".format(np.mean(dice_list_case)),
                  "Overall Mean hd: {}".format(np.mean(hd_list_case)))
            
            dice_list = np.array(
                [np.mean(dice_1_list), np.mean(dice_2_list), np.mean(dice_3_list), np.mean(dice_4_list),
                 np.mean(dice_5_list), np.mean(dice_6_list), np.mean(dice_7_list), np.mean(dice_8_list),
                 np.mean(dice_9_list), np.mean(dice_10_list), np.mean(dice_11_list), np.mean(dice_12_list),
                 np.mean(dice_13_list),
                 np.mean(dice_list_case), np.mean(hd_list_case)])
            columns_dice = ["spleen", "left kidney", "right kidney", "gallbladder",
                            "esophagus", "liver", "stomach", "aorta", "inferior vena cava",
                            " portal vein and splenic vein", "pancreas", "right adrenal gland", "left adrenal gland",
                            "mean organ dice", "mean organ hd"
                            ]
            df_dice = pd.DataFrame(dice_list.reshape(1, -1), columns=columns_dice)
            save_root = os.path.join("evaluation", args.dataset_name + '_' + args.variant + '-' + args.model_name)
            os.makedirs(save_root, exist_ok=True)
            df_dice.to_csv(os.path.join(save_root, f"{time.strftime('%Y-%m-%d_%H-%M-%S')}_dice.csv"), index=False)
            
    elif args.dataset_name == 'btcv' or args.dataset_name == 'flare':
        dice_1_list = []
        dice_2_list = []
        dice_3_list = []
        dice_4_list = []
        dice_5_list = []
        dice_6_list = []
        dice_7_list = []
        dice_8_list = []
        dice_9_list = []
        dice_10_list = []
        dice_11_list = []
        dice_12_list = []
        dice_13_list = []
        with torch.no_grad():
            dice_list_case = []
            hd_list_case = []
            start_time = time.time()
            for i, batch in enumerate(tqdm(val_loader)):
                val_inputs, val_labels = (batch["image"].cuda(), batch["label"].cuda())
                
                img_name = os.path.basename(batch["image_meta_dict"]["filename_or_obj"][0])
                val_outputs = sliding_window_inference(val_inputs, (args.roi_x, args.roi_y, args.roi_z), 4, model,
                                                       overlap=args.infer_overlap)
                raw_val_outputs = torch.softmax(val_outputs, 1).cpu().numpy()
                raw_val_outputs = np.argmax(raw_val_outputs, axis=1).astype(np.uint8)[0]
                val_labels_np = val_labels.cpu().numpy()[0, 0, :, :, :]
                
                #processed_val_outputs = raw_val_outputs.copy()
                processed_val_outputs = np.zeros_like(raw_val_outputs, dtype=np.uint8)
                for organ_class_id in range(1, args.out_channels):
                   organ_mask = (raw_val_outputs == organ_class_id)
                   if np.any(organ_mask):
                       organ_name = id_to_name_map.get(organ_class_id)
                       if organ_name:
                           min_volume = ORGAN_NAME_TO_VOLUME_THRESHOLD.get(organ_name, 50)
                           processed_organ_mask = post_process_predictions(organ_mask, min_volume_voxels=min_volume)
                           processed_val_outputs[processed_organ_mask] = organ_class_id
                       else:
                           processed_val_outputs[organ_mask] = organ_class_id
                
                
                split_nii_dir = os.path.join(nii_save_dir, "val")
                os.makedirs(split_nii_dir, exist_ok=True)
                save_pred_to_nii(processed_val_outputs.astype(np.uint8), batch, split_nii_dir, args)
                
                dice_list_sub = []
                hd_list_sub = []
                for organ_id in range(1, args.out_channels):
                    organ_Dice = dice(processed_val_outputs == organ_id, val_labels_np == organ_id) * 100
                    organ_HD = hd95(processed_val_outputs == organ_id, val_labels_np == organ_id)
                    dice_list_sub.append(organ_Dice)
                    hd_list_sub.append(organ_HD)
                    if organ_id == 1:
                        dice_1_list.append(organ_Dice)
                    elif organ_id == 2:
                        dice_2_list.append(organ_Dice)
                    elif organ_id == 3:
                        dice_3_list.append(organ_Dice)
                    elif organ_id == 4:
                        dice_4_list.append(organ_Dice)
                    elif organ_id == 5:
                        dice_5_list.append(organ_Dice)
                    elif organ_id == 6:
                        dice_6_list.append(organ_Dice)
                    elif organ_id == 7:
                        dice_7_list.append(organ_Dice)
                    elif organ_id == 8:
                        dice_8_list.append(organ_Dice)
                    elif organ_id == 9:
                        dice_9_list.append(organ_Dice)
                    elif organ_id == 10:
                        dice_10_list.append(organ_Dice)
                    elif organ_id == 11:
                        dice_11_list.append(organ_Dice)
                    elif organ_id == 12:
                        dice_12_list.append(organ_Dice)
                    elif organ_id == 13:
                        dice_13_list.append(organ_Dice)
                mean_dice = np.mean(dice_list_sub)
                mean_hd = np.mean(hd_list_sub)
                dice_list_case.append(mean_dice)
                hd_list_case.append(mean_hd)
            print("Overall Mean Dice: {}".format(np.mean(dice_list_case)),
                  "Overall Mean hd: {}".format(np.mean(hd_list_case)))
            dice_list = np.array(
                [np.mean(dice_1_list), np.mean(dice_2_list), np.mean(dice_3_list), np.mean(dice_4_list),
                 np.mean(dice_5_list), np.mean(dice_6_list), np.mean(dice_7_list), np.mean(dice_8_list),
                 np.mean(dice_9_list), np.mean(dice_10_list), np.mean(dice_11_list), np.mean(dice_12_list),
                 np.mean(dice_13_list), np.mean(dice_list_case), np.mean(hd_list_case)])
            columns_dice = ["spleen", "right kidney", "left kidney", "gallbladder",
                            "esophagus", "liver", "stomach", "aorta",
                            "inferior vena cava", "portal vein & splenic vein",
                            "pancreas", "right adrenal gland", "left adrenal gland",
                            "mean organ dice", "mean organ hd"
                            ]
            df_dice = pd.DataFrame(dice_list.reshape(1, -1), columns=columns_dice)
            save_root = os.path.join("evaluation", args.dataset_name + '_' + args.variant + '-' + args.model_name)
            os.makedirs(save_root, exist_ok=True)
            df_dice.to_csv(os.path.join(save_root, f"{os.path.basename(pretrained_dir)}_dice.csv"), index=False)
            
    elif args.dataset_name == 'msd_pancreas':
        dice_1_list = []
        dice_2_list = []
        with torch.no_grad():
            dice_list_case = []
            hd_list_case = []
            for i, batch in enumerate(tqdm(val_loader)):
                val_inputs, val_labels = (batch["image"].cuda(), batch["label"].cuda())
                img_name = os.path.basename(batch["image_meta_dict"]["filename_or_obj"][0])
                val_outputs = sliding_window_inference(val_inputs, (args.roi_x, args.roi_y, args.roi_z), 4, model,
                                                       overlap=args.infer_overlap)
                val_outputs = torch.softmax(val_outputs, 1).cpu().numpy()
                val_outputs = np.argmax(val_outputs, axis=1).astype(np.uint8)
                val_labels = val_labels.cpu().numpy()[:, 0, :, :, :]
                dice_list_sub = []
                hd_list_sub = []
                for i in range(1, args.out_channels):
                    organ_Dice = dice(val_outputs[0] == i, val_labels[0] == i) * 100
                    organ_HD = hd95(val_outputs[0] == i, val_labels[0] == i)
                    dice_list_sub.append(organ_Dice)
                    hd_list_sub.append(organ_HD)
                    if i == 1:
                        dice_1_list.append(organ_Dice)
                    elif i == 2:
                        dice_2_list.append(organ_Dice)
                
                
                split_nii_dir = os.path.join(nii_save_dir, "val")
                os.makedirs(split_nii_dir, exist_ok=True)
                save_pred_to_nii(val_outputs[0], batch, split_nii_dir, args)
                
                mean_dice = np.mean(dice_list_sub)
                mean_hd = np.mean(hd_list_sub)
                dice_list_case.append(mean_dice)
                hd_list_case.append(mean_hd)
            print("Overall Mean Dice: {}".format(np.mean(dice_list_case)),
                  "Overall Mean hd: {}".format(np.mean(hd_list_case)))
            dice_list = np.array([np.mean(dice_1_list), np.mean(dice_2_list),
                                  np.mean(dice_list_case), np.mean(hd_list_case)])
            columns_dice = ["pancreas", "cancer",
                            "mean organ dice", "mean organ hd"
                            ]
            df_dice = pd.DataFrame(dice_list.reshape(1, -1), columns=columns_dice)
            save_root = os.path.join("evaluation", args.dataset_name + '_' + args.variant + '-' + args.model_name)
            os.makedirs(save_root, exist_ok=True)
            df_dice.to_csv(os.path.join(save_root, f"{os.path.basename(pretrained_dir)}_dice.csv"), index=False)
            
    elif args.dataset_name == 'msd_spleen':
        dice_2_list = []
        with torch.no_grad():
            dice_list_case = []
            hd_list_case = []
            for i, batch in enumerate(tqdm(val_loader)):
                val_inputs, val_labels = (batch["image"].cuda(), batch["label"].cuda())
                img_name = os.path.basename(batch["image_meta_dict"]["filename_or_obj"][0])
                val_outputs = sliding_window_inference(val_inputs, (args.roi_x, args.roi_y, args.roi_z), 4, model,
                                                       overlap=args.infer_overlap)
                val_outputs = torch.softmax(val_outputs, 1).cpu().numpy()
                val_outputs = np.argmax(val_outputs, axis=1).astype(np.uint8)
                val_labels = val_labels.cpu().numpy()[:, 0, :, :, :]
                dice_list_sub = []
                hd_list_sub = []
                for i in range(1, args.out_channels):
                    organ_Dice = dice(val_outputs[0] == i, val_labels[0] == i) * 100
                    organ_HD = hd95(val_outputs[0] == i, val_labels[0] == i)
                    dice_list_sub.append(organ_Dice)
                    hd_list_sub.append(organ_HD)
                    if i == 2:
                        dice_2_list.append(organ_Dice)
                
                
                split_nii_dir = os.path.join(nii_save_dir, "val")
                os.makedirs(split_nii_dir, exist_ok=True)
                save_pred_to_nii(val_outputs[0], batch, split_nii_dir, args)
                
                mean_dice = np.mean(dice_list_sub)
                mean_hd = np.mean(hd_list_sub)
                dice_list_case.append(mean_dice)
                hd_list_case.append(mean_hd)
            print("Overall Mean Dice: {}".format(np.mean(dice_list_case)),
                  "Overall Mean hd: {}".format(np.mean(hd_list_case)))
            dice_list = np.array([np.mean(dice_2_list),
                                  np.mean(dice_list_case), np.mean(hd_list_case)])
            columns_dice = ["spleen", "overall", "hd"]
            df_dice = pd.DataFrame(dice_list.reshape(1, -1), columns=columns_dice)
            save_root = os.path.join("evaluation", args.dataset_name + '_' + args.variant + '-' + args.model_name)
            os.makedirs(save_root, exist_ok=True)
            df_dice.to_csv(os.path.join(save_root, f"{os.path.basename(pretrained_dir)}_dice.csv"), index=False)
    else:
        assert False, "The dataset name should be one of the following: synapse, btcv, msd"

    visualize_training_set(args, model, vis_save_dir, nii_save_dir)


if __name__ == "__main__":
    main()