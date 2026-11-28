import SimpleITK as sitk
import os
from tqdm import tqdm


def fix_nifti_header(file_path):
   
    try:
     
        image = sitk.ReadImage(file_path, sitk.sitkFloat32)  # 读取为 Float32

       
        original_spacing = image.GetSpacing()
        original_direction = image.GetDirection()
        original_origin = image.GetOrigin()

       
        new_image = sitk.GetImageFromArray(sitk.GetArrayFromImage(image))
        new_image.SetSpacing(original_spacing)
        new_image.SetDirection(original_direction)
        new_image.SetOrigin(original_origin)

        
        sitk.WriteImage(new_image, file_path)

        return True
    except Exception as e:
        print(f"Error processing {file_path}: {e}")
        return False


def process_dataset(dataset_path):
   
    folders_to_process = ["imagesTr", "labelsTr", "imagesTs", "labelsTs"]

    for folder in folders_to_process:
        folder_path = os.path.join(dataset_path, folder)
        if not os.path.exists(folder_path):
            print(f"Folder not found, skipping: {folder_path}")
            continue

        nifti_files = [f for f in os.listdir(folder_path) if f.endswith(".nii.gz")]

        if not nifti_files:
            continue

        print(f"--- Processing {len(nifti_files)} files in {folder_path} ---")
        for filename in tqdm(nifti_files):
            file_path = os.path.join(folder_path, filename)
            fix_nifti_header(file_path)


if __name__ == "__main__":
   
    synapse_data_root = "./data/btcv/"

    print(f"Starting NIfTI header correction for dataset at: {synapse_data_root}")
    process_dataset(synapse_data_root)
    print("--- Finished ---")