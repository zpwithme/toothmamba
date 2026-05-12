from experiment import TargetPredictor
from inference.fps import target_data_process, calculate_index_lowjaw, farthestPointSampling
from loader import loadBin, save_mesh, save_predict_mesh
import torch
from utils import save_result
import trimesh
from pytorch3d.transforms import axis_angle_to_matrix, matrix_to_quaternion, quaternion_to_matrix
import os
import sys
import glob
import argparse
from easydict import EasyDict
import numpy as np
import shutil

# 为了兼容PyTorch 2.6的weights_only=True默认设置
torch.serialization.add_safe_globals([argparse.Namespace, EasyDict])

# 设置权重路径
# CKPT_PATH = '/home/pzh/ToothMamba/toothmamba/log/TargetPredictor/version_35/checkpoints/epoch=15-step=6576.ckpt'
# CKPT_PATH = '/home/pzh/ToothMamba/toothmamba/log/TargetPredictor/version_47/checkpoints/epoch=17-step=7398.ckpt'
# CKPT_PATH = '/home/pzh/ToothMamba/toothmamba/log/far_near_loss/TargetPredictor/version_0/checkpoints/epoch=21-step=9042.ckpt'
# CKPT_PATH = '/home/pzh/ToothMamba/toothmamba/log/TargetPredictor/version_53/checkpoints/epoch=23-step=9864.ckpt'
CKPT_PATH = '/home/pzh/ToothMamba/toothmamba/log/far_near_loss/TargetPredictor/version_49/checkpoints/epoch=25-step=15574.ckpt'

# 设置案例目录
CASE_DIR = '/home/pzh/ToothMamba/toothmamba/cases/with_bone'


def extract_bone_data(fileBin, FPS_Sample_Num=1024):
    """
    从.bin文件中提取骨骼数据并进行FPS采样
    
    Args:
        fileBin: .bin文件路径
        FPS_Sample_Num: FPS采样点数
    
    Returns:
        boneL_points: 下颌骨点云 (N, 3)
        boneU_points: 上颌骨点云 (N, 3)
    """
    group = loadBin(fileBin)
    boneL_points = None
    boneU_points = None
    
    for name, v, f in group:
        # 尝试多种可能的骨骼命名
        if name in ['BoneL', 'L0', 'LowerJaw', 'Mandible']:
            # 下颌骨
            x = list(v[:, 0])
            y = list(v[:, 1])
            z = list(v[:, 2])
            points = [x, y, z]
            sampled = farthestPointSampling(points, FPS_Sample_Num)
            sampled[1], sampled[2] = sampled[2], sampled[1]  # 交换y和z
            boneL_points = np.array(sampled).T  # (N, 3)
        elif name in ['BoneU', 'U0', 'UpperJaw', 'Maxilla']:
            # 上颌骨
            x = list(v[:, 0])
            y = list(v[:, 1])
            z = list(v[:, 2])
            points = [x, y, z]
            sampled = farthestPointSampling(points, FPS_Sample_Num)
            sampled[1], sampled[2] = sampled[2], sampled[1]  # 交换y和z
            boneU_points = np.array(sampled).T  # (N, 3)
    
    return boneL_points, boneU_points


@torch.no_grad()
def predict_target_position(
    ToothBin,
    filePlan,
    Tooth_Sample_Num=512,
    BoneBin=None,
    Bone_Sample_num=1024,
    save_path=None,
    device=None,
    debug=True,
):
    """
    使用TargetPredictor直接预测终末位
    
    Args:
        fileBin: .bin文件路径
        filePlan: .plan3文件路径（包含初始位和终末位信息）
        FPS_Sample_Num: FPS采样点数
        save_path: 输出.plan3文件路径
        device: 计算设备
        debug: 是否打印调试信息
    """
    
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 加载模型
    predictor = TargetPredictor.load_from_checkpoint(CKPT_PATH).to(device).eval()
    print(predictor.UseBone)
        
    # 处理数据
    ToothPoints, start_center, start_pca = target_data_process(ToothBin, filePlan, Tooth_Sample_Num)
    
    # 提取骨骼数据
    if predictor.UseBone:
        boneL_points, boneU_points = extract_bone_data(BoneBin, Bone_Sample_num)
    
    raw_tooth_norm = np.zeros(shape=(28, 512, 3))
    for i in range(ToothPoints.shape[0]):
        center = trimesh.PointCloud(ToothPoints[i]).centroid
        points = ToothPoints[i] - center
        scale = np.max(np.sqrt(np.sum(np.square(points), axis=-1)))
        points = points / scale
        points = np.nan_to_num(points, nan=0.0)
        raw_tooth_norm[i] = points
    
    # 转换为tensor
    raw_tooth = torch.tensor(ToothPoints, dtype=torch.float32, device=device).unsqueeze(0)  # (1, T, N, 3)
    raw_tooth_norm = torch.tensor(raw_tooth_norm, dtype=torch.float32, device=device).unsqueeze(0)
    input_center = torch.tensor(start_center, dtype=torch.float32, device=device).unsqueeze(0)  # (1, T, 3)
    
    # 将PCA从axis-angle转换为quaternion（与训练时一致）
    start_pca_tensor = torch.tensor(start_pca, dtype=torch.float32, device=device).unsqueeze(0)  # (1, T, 3)
    # 先转为旋转矩阵，再转为quaternion
    start_pca_matrix = axis_angle_to_matrix(start_pca_tensor)  # (1, T, 3, 3)
    input_pca = matrix_to_quaternion(start_pca_matrix)  # (1, T, 4)
    
    B, T, N, C = raw_tooth.shape
    
    # 数据归一化（与训练时保持一致）
    mask = ~(torch.sum(raw_tooth, dim=[-1, -2]) == 0)
    mask = mask.unsqueeze(-1).expand(-1, -1, N).unsqueeze(-1)
    
    # raw_tooth_norm = raw_tooth - input_center.unsqueeze(2)
    # scale = torch.max(torch.sqrt(torch.sum(torch.square(raw_tooth_norm), dim=-1)), dim=-1)[0]
    # raw_tooth_norm = raw_tooth_norm / (scale.unsqueeze(-1).expand(-1, -1, N).unsqueeze(-1) + 1e-6)
    raw_tooth_norm = raw_tooth_norm * mask
    
    raw_tooth = raw_tooth.transpose(-1, -2)  # (B, T, 3, N)
    raw_tooth_norm = raw_tooth_norm.transpose(-1, -2).view(-1, C, N)  # (B*T, 3, N)
    
    # 获取输入状态
    start_state = predictor.get_input_state(input_center, input_pca)  # (B, T, 6)
    
    # 处理骨骼数据
    if predictor.UseBone and boneL_points is not None and boneU_points is not None:
        boneL = torch.tensor(boneL_points, dtype=torch.float32, device=device).unsqueeze(0).transpose(-1, -2)  # (1, 3, N)
        boneU = torch.tensor(boneU_points, dtype=torch.float32, device=device).unsqueeze(0).transpose(-1, -2)  # (1, 3, N)
        if debug:
            print(f"使用骨骼数据: boneL shape={boneL.shape}, boneU shape={boneU.shape}")
        # 编码
        state_embedding, tooth_embedding, tooth_point_embedding = predictor.model(start_state, raw_tooth_norm, boneL, boneU)
    else:
        if debug:
            print("不使用骨骼数据")
        # 编码
        state_embedding, tooth_embedding, tooth_point_embedding = predictor.model(start_state, raw_tooth_norm)
    
    # 预测终末位的平移和旋转
    pred_trans, pred_rot = predictor.predictor(raw_tooth, state_embedding, tooth_embedding, tooth_point_embedding)
    
    if debug:
        print(f"pred_trans shape: {pred_trans.shape}")
        print(f"pred_rot shape: {pred_rot.shape}")
        print(f"pred_trans mean: {pred_trans.mean().item():.6f}, max: {pred_trans.abs().max().item():.6f}")
        print(f"pred_rot mean: {pred_rot.mean().item():.6f}, max: {pred_rot.abs().max().item():.6f}")
    
    # pred_rot已经是quaternion格式（4维），直接转换为旋转矩阵
    pred_rot_matrix = quaternion_to_matrix(pred_rot)  # (B, T, 3, 3)
    
    # 扩展维度以匹配save_result的输入格式（需要steps维度）
    # save_result期望 (steps, T, 3) 和 (steps, T, 3, 3)
    pred_trans_expanded = pred_trans.unsqueeze(1)  # (B, 1, T, 3)
    pred_rot_expanded = pred_rot_matrix.unsqueeze(1)  # (B, 1, T, 3, 3)

    # rts = {}

    # for i in group:
    #     tooth_name = i[0]
    #     tooth_idx = calculate_index_lowjaw(tooth_name) - 1
    #     if tooth_idx == -1:
    #         continue
    #     rts[tooth_name] = [
    #         pred_rot_expanded[0,0,tooth_idx].cpu(),
    #         pred_trans_expanded[0,0,tooth_idx].cpu(),
    #     ]
    
    # torch.save(rts, save_path.replace('.plan3', '_rts.pth'))

    if save_path is not None:
        # save_result的格式：(steps, T, 3) 和 (steps, T, 3, 3)
        save_result(filePlan, save_path, pred_trans_expanded[0], pred_rot_expanded[0])
        if debug:
            print(f"结果已保存到: {save_path}")
    
    return pred_trans[0], pred_rot_matrix[0]


def batch_predict_cases(case_dir=CASE_DIR, output_dir=None):
    """
    批量预测案例目录下的所有病例
    
    Args:
        case_dir: 案例目录路径
        output_dir: 输出目录，如果为None则在每个案例目录下生成
    """
    case_folders = [d for d in os.listdir(case_dir) if os.path.isdir(os.path.join(case_dir, d))]
    
    print(f"找到 {len(case_folders)} 个案例")
    
    for case_name in case_folders:
        case_path = os.path.join(case_dir, case_name)
        
        # 查找.bin和.plan3文件
        bin_files = glob.glob(os.path.join(case_path, '*.bin'))
        plan_files = glob.glob(os.path.join(case_path, 'plan.plan3'))
        
        if not bin_files:
            print(f"警告: {case_name} 没有找到.bin文件，跳过")
            continue
        
        if not plan_files:
            print(f"警告: {case_name} 没有找到plan.plan3文件，跳过")
            continue
        
        fileBin = bin_files[0]
        filePlan = plan_files[0]
        
        # 设置输出路径
        if output_dir:
            os.makedirs(output_dir, exist_ok=True)
            save_path = os.path.join(output_dir, f"{case_name}_predicted.plan3")
        else:
            save_path = os.path.join(case_path, "predicted_target.plan3")
        
        print(f"\n处理案例: {case_name}")
        print(f"  输入bin: {fileBin}")
        print(f"  输入plan: {filePlan}")
        print(f"  输出: {save_path}")
        
        try:
            predict_target_position(fileBin, filePlan, save_path=save_path, debug=True)
            print(f"✓ {case_name} 预测完成")
        except Exception as e:
            print(f"✗ {case_name} 预测失败: {str(e)}")
            import traceback
            traceback.print_exc()

@torch.no_grad()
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
    save_mesh(ToothBin, filePlan, save_path)
    
    plan_save_path = os.path.join(save_path, 'predict.plan3')
    tooth_save_path = os.path.join(save_path, 'model.bin')
    bone_save_path = os.path.join(save_path, 'bone.bin')
    shutil.copy(ToothBin, tooth_save_path)
    if BoneBin:
        shutil.copy(BoneBin, bone_save_path)
        
    trans, rotate = predict_target_position(ToothBin, filePlan, Tooth_Sample_Num, BoneBin, Bone_Sample_Num, plan_save_path, device, debug)
    save_predict_mesh(ToothBin, filePlan, trans.cpu().numpy(), rotate.cpu().numpy(), save_path)

if __name__ == "__main__":
    root_dir = "/home/pzh/ToothMamba/dataset"
    # patient_id = "7227_7_D2839"
    Tooth_Sample_Num = 512
    Bone_Sample_Num = 1024
    # save_path = "/home/pzh/ToothMamba/ref_result_good"
    # predict_by_patient_id(root_dir, patient_id, Tooth_Sample_Num, Bone_Sample_Num, save_path)
    
    
    save_path = "/home/pzh/ToothMamba/toothmamba/result_good"

    for patient_id in ["52041_5_D8319", "83785_2_D8686", "52052_1_D6242", "59139_2_D6322", "60616_1_D8041",
                       "61127_1_D8484", "60235_1_D6637", "74103_1_D7405", "54509_3_D6116", "7227_7_D2839"]:
        predict_by_patient_id(root_dir, patient_id, Tooth_Sample_Num, Bone_Sample_Num, save_path)

    # for patient_id in ["52041_5_D8319", "83785_2_D8686", "52052_1_D6242", "59139_2_D6322", "60616_1_D8041",
    #                    "61127_1_D8484", "60235_1_D6637", "60235_1_D6637", "74103_1_D7405", "54509_3_D6116"]:
    #     predict_by_patient_id(root_dir, patient_id, Tooth_Sample_Num, Bone_Sample_Num, save_path)
    # if len(sys.argv) == 1:
    #     # 批量处理模式
    #     print("批量处理模式")
    #     print(f"案例目录: {CASE_DIR}")
    #     print(f"权重路径: {CKPT_PATH}")
    #     batch_predict_cases()
    # elif len(sys.argv) >= 3:
    #     # 单个文件处理模式
    #     fileBin = sys.argv[1]
    #     filePlan = sys.argv[2]
    #     outPlan = sys.argv[3] if len(sys.argv) > 3 else None
    #     fpsn = int(sys.argv[4]) if len(sys.argv) > 4 else 512
        
    #     if outPlan is None:
    #         outPlan = filePlan.replace('.plan3', '_predicted.plan3')
        
    #     print(f"单文件处理模式")
    #     print(f"输入bin: {fileBin}")
    #     print(f"输入plan: {filePlan}")
    #     print(f"输出plan: {outPlan}")
    #     print(f"FPS采样数: {fpsn}")
        
    #     predict_target_position(fileBin, filePlan, FPS_Sample_Num=fpsn, save_path=outPlan)
    #     print("完成!")
    # else:
    #     print("用法:")
    #     print("  批量处理: python predict_target_position.py")
    #     print("  单文件处理: python predict_target_position.py <model.bin> <plan.plan3> [output.plan3] [fps_num]")
    #     sys.exit(1)
