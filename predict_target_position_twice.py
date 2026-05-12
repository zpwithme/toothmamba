from experiment import TargetPredictor
from inference.fps import target_data_process, calculate_index_lowjaw, farthestPointSampling
from loader import loadBin, save_mesh, save_predict_mesh
import torch
from utils import save_result
from pytorch3d.transforms import axis_angle_to_matrix, matrix_to_quaternion, quaternion_to_matrix
import os
import sys
import glob
import argparse
from easydict import EasyDict
import numpy as np
import shutil

torch.serialization.add_safe_globals([argparse.Namespace, EasyDict])

CKPT_PATH = '/home/pzh/ToothMamba/toothmamba/log/far_near_loss_labeltooth/TargetPredictor/version_0/checkpoints/epoch=23-step=14376.ckpt'


def extract_bone_data(fileBin, FPS_Sample_Num=1024):
    group = loadBin(fileBin)
    boneL_points = None
    boneU_points = None

    for name, v, f in group:
        if name in ['BoneL', 'L0', 'LowerJaw', 'Mandible']:
            x = list(v[:, 0])
            y = list(v[:, 1])
            z = list(v[:, 2])
            points = [x, y, z]
            sampled = farthestPointSampling(points, FPS_Sample_Num)
            sampled[1], sampled[2] = sampled[2], sampled[1]
            boneL_points = np.array(sampled).T
        elif name in ['BoneU', 'U0', 'UpperJaw', 'Maxilla']:
            x = list(v[:, 0])
            y = list(v[:, 1])
            z = list(v[:, 2])
            points = [x, y, z]
            sampled = farthestPointSampling(points, FPS_Sample_Num)
            sampled[1], sampled[2] = sampled[2], sampled[1]
            boneU_points = np.array(sampled).T

    return boneL_points, boneU_points


def run_single_inference(predictor, raw_tooth_input, input_center, input_pca, boneL=None, boneU=None, device=None, debug=True):
    """
    Run a single inference pass and return predicted translation and rotation.

    Args:
        predictor: loaded TargetPredictor model
        raw_tooth_input: (B, T, N, 3) tooth point clouds
        input_center: (B, T, 3) center positions
        input_pca: (B, T, 4) quaternion orientations
        boneL: (B, 3, N) lower jaw bone points or None
        boneU: (B, 3, N) upper jaw bone points or None

    Returns:
        pred_trans: (B, T, 3)
        pred_rot_matrix: (B, T, 3, 3)
    """
    B, T, N, C = raw_tooth_input.shape

    mask = torch.sum(raw_tooth_input, dim=[-1, -2]) == 0
    mask = mask.unsqueeze(-1).expand(-1, -1, N).unsqueeze(-1)

    raw_tooth_norm = raw_tooth_input - input_center.unsqueeze(2)
    scale = torch.max(torch.sqrt(torch.sum(torch.square(raw_tooth_norm), dim=-1)), dim=-1)[0]
    raw_tooth_norm = raw_tooth_norm / (scale.unsqueeze(-1).expand(-1, -1, N).unsqueeze(-1) + 1e-6)
    raw_tooth_norm = raw_tooth_norm * mask

    raw_tooth_t = raw_tooth_input.transpose(-1, -2)  # (B, T, 3, N)
    raw_tooth_norm = raw_tooth_norm.transpose(-1, -2).view(-1, C, N)  # (B*T, 3, N)

    start_state = predictor.get_input_state(input_center, input_pca)

    if predictor.UseBone and boneL is not None and boneU is not None:
        if debug:
            print(f"  使用骨骼数据: boneL shape={boneL.shape}, boneU shape={boneU.shape}")
        state_embedding, tooth_embedding, tooth_point_embedding = predictor.model(start_state, raw_tooth_norm, boneL, boneU)
    else:
        if debug:
            print("  不使用骨骼数据")
        state_embedding, tooth_embedding, tooth_point_embedding = predictor.model(start_state, raw_tooth_norm)

    pred_trans, pred_rot = predictor.predictor(raw_tooth_t, state_embedding, tooth_embedding, tooth_point_embedding)

    if debug:
        print(f"  pred_trans mean: {pred_trans.mean().item():.6f}, max: {pred_trans.abs().max().item():.6f}")
        print(f"  pred_rot mean: {pred_rot.mean().item():.6f}, max: {pred_rot.abs().max().item():.6f}")

    pred_rot_matrix = quaternion_to_matrix(pred_rot)  # (B, T, 3, 3)
    return pred_trans, pred_rot_matrix


@torch.no_grad()
def predict_target_position_twice(
    ToothBin,
    filePlan,
    Tooth_Sample_Num=512,
    BoneBin=None,
    Bone_Sample_num=1024,
    save_path=None,
    device=None,
    debug=True,
):
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    predictor = TargetPredictor.load_from_checkpoint(CKPT_PATH).to(device).eval()

    ToothPoints, start_center, start_pca, group = target_data_process(
        ToothBin, filePlan, Tooth_Sample_Num, return_group=True
    )

    if predictor.UseBone:
        boneL_points, boneU_points = extract_bone_data(BoneBin, Bone_Sample_num)

    raw_tooth = torch.tensor(ToothPoints, dtype=torch.float32, device=device).unsqueeze(0)  # (1, T, N, 3)
    input_center = torch.tensor(start_center, dtype=torch.float32, device=device).unsqueeze(0)  # (1, T, 3)

    start_pca_tensor = torch.tensor(start_pca, dtype=torch.float32, device=device).unsqueeze(0)  # (1, T, 3)
    start_pca_matrix = axis_angle_to_matrix(start_pca_tensor)  # (1, T, 3, 3)
    input_pca = matrix_to_quaternion(start_pca_matrix)  # (1, T, 4)

    boneL = None
    boneU = None
    if predictor.UseBone and boneL_points is not None and boneU_points is not None:
        boneL = torch.tensor(boneL_points, dtype=torch.float32, device=device).unsqueeze(0).transpose(-1, -2)
        boneU = torch.tensor(boneU_points, dtype=torch.float32, device=device).unsqueeze(0).transpose(-1, -2)

    # ========== First inference pass ==========
    if debug:
        print("=== 第一次推理 ===")
    pred_trans_1, pred_rot_matrix_1 = run_single_inference(
        predictor, raw_tooth, input_center, input_pca, boneL, boneU, device, debug
    )

    # ========== Apply first prediction to update inputs for second pass ==========
    # Update center: new_center = old_center + pred_trans
    updated_center = input_center + pred_trans_1  # (1, T, 3)

    # Update orientation: new_rot_matrix = pred_rot_matrix @ old_rot_matrix
    updated_pca_matrix = torch.bmm(
        pred_rot_matrix_1.view(-1, 3, 3),
        start_pca_matrix.view(-1, 3, 3)
    ).view(1, -1, 3, 3)  # (1, T, 3, 3)
    updated_pca = matrix_to_quaternion(updated_pca_matrix)  # (1, T, 4)

    # Update tooth points: apply rotation and translation
    # raw_tooth: (1, T, N, 3), pred_rot_matrix_1: (1, T, 3, 3), pred_trans_1: (1, T, 3)
    # For each tooth: new_point = R @ (point - old_center) + old_center + trans
    centered_points = raw_tooth - input_center.unsqueeze(2)  # (1, T, N, 3)
    rotated_points = torch.einsum('btij,btnj->btni', pred_rot_matrix_1, centered_points)  # (1, T, N, 3)
    updated_tooth = rotated_points + input_center.unsqueeze(2) + pred_trans_1.unsqueeze(2)  # (1, T, N, 3)

    # ========== Second inference pass ==========
    if debug:
        print("\n=== 第二次推理 ===")
    pred_trans_2, pred_rot_matrix_2 = run_single_inference(
        predictor, updated_tooth, updated_center, updated_pca, boneL, boneU, device, debug
    )

    # ========== Accumulate results ==========
    # Total translation: R2 @ t1 + t2 (relative to original center)
    # But for save_result, we need the total transform from original to final
    total_trans = pred_trans_1 + pred_trans_2  # (1, T, 3)
    total_rot_matrix = torch.bmm(
        pred_rot_matrix_2.view(-1, 3, 3),
        pred_rot_matrix_1.view(-1, 3, 3)
    ).view(1, -1, 3, 3)  # (1, T, 3, 3)

    if debug:
        print(f"\n=== 累计结果 ===")
        print(f"total_trans mean: {total_trans.mean().item():.6f}, max: {total_trans.abs().max().item():.6f}")

    total_trans_expanded = total_trans.unsqueeze(1)  # (1, 1, T, 3)
    total_rot_expanded = total_rot_matrix.unsqueeze(1)  # (1, 1, T, 3, 3)

    if save_path is not None:
        save_result(filePlan, save_path, total_trans_expanded[0], total_rot_expanded[0])
        if debug:
            print(f"结果已保存到: {save_path}")

    return total_trans[0], total_rot_matrix[0]


def predict_by_patient_id(
    root_dir,
    patient_id,
    Tooth_Sample_Num=512,
    Bone_Sample_Num=1024,
    save_path=None,
    device=None,
    debug=True,
):
    ToothBin = os.path.join(root_dir, patient_id, 'model.bin')
    filePlan = os.path.join(root_dir, patient_id, 'plan.plan3')
    BoneBin = os.path.join(root_dir, patient_id, 'bone.bin')
    if not os.path.exists(BoneBin):
        BoneBin = None

    os.makedirs(os.path.join(save_path, patient_id), exist_ok=True)
    save_path = os.path.join(save_path, patient_id)

    plan_save_path = os.path.join(save_path, 'predict.plan3')
    tooth_save_path = os.path.join(save_path, 'model.bin')
    bone_save_path = os.path.join(save_path, 'bone.bin')
    shutil.copy(ToothBin, tooth_save_path)
    if BoneBin:
        shutil.copy(BoneBin, bone_save_path)

    trans, rotate = predict_target_position_twice(
        ToothBin, filePlan, Tooth_Sample_Num, BoneBin, Bone_Sample_Num,
        plan_save_path, device, debug
    )


if __name__ == "__main__":
    root_dir = "/home/pzh/ToothMamba/dataset"
    Tooth_Sample_Num = 512
    Bone_Sample_Num = 1024
    save_path = "/home/pzh/ToothMamba/ref_result_20260408_2_twice"

    for patient_id in ["52041_5_D8319", "83785_2_D8686", "52052_1_D6242", "59139_2_D6322", "60616_1_D8041",
                       "61127_1_D8484", "60235_1_D6637", "74103_1_D7405", "54509_3_D6116", "7227_7_D2839"]:
        predict_by_patient_id(root_dir, patient_id, Tooth_Sample_Num, Bone_Sample_Num, save_path)
