from experiment import Predictor
from inference.fps import data_process
import torch
from utils import save_result
from pytorch3d.transforms import *

ckpt_path = "/mnt/mydisk1/pzh/toothmamba/log/Predictor/version_1853/checkpoints/epoch=29-step=11010.ckpt"
predictor = Predictor.load_from_checkpoint(ckpt_path).cuda()
predictor.eval()

# 直接保存一个新的方案，并输出预测的平移和旋转矩阵
def predict_planfile(fileBin, filePlan, FPS_Sample_Num=512, steps=32, save_path=None):
    ToothPoints, start_center, start_pca, end_center, end_pca = data_process(fileBin, filePlan, FPS_Sample_Num)
    input_center = torch.tensor(start_center).unsqueeze(0).repeat(steps+1, 1, 1).unsqueeze(0).float().cuda()
    input_pca = torch.tensor(start_pca).unsqueeze(0).repeat(steps+1, 1, 1).unsqueeze(0).float().cuda()
    input_center[:, -1, :, :] = torch.tensor(end_center).unsqueeze(0).float().cuda()
    input_pca[:, -1, :, :] = torch.tensor(end_pca).unsqueeze(0).float().cuda()
    raw_tooth = torch.tensor(ToothPoints).unsqueeze(0).float().cuda()
    for i in range(steps // 2):
        trans_mean, rot_mean, trans_std, rot_std = predictor(raw_tooth, input_center, input_pca)
        if i == steps // 2 - 1:
            input_center, input_pca = predictor.bidirection_step(trans_mean, rot_mean, input_center, input_pca, i, final_step=True)
        else:
            input_center, input_pca = predictor.bidirection_step(trans_mean, rot_mean, input_center, input_pca, i)
    pred_trans = input_center - input_center[:, 0, :, :].unsqueeze(1)
    pred_rot = axis_angle_to_matrix(input_pca)
    if save_path is not None:
        save_result(filePlan, save_path, pred_trans[0], pred_rot[0])
    return pred_trans[:,1:,:,:], pred_rot[:,1:,:,:]     # 预测的平移和旋转矩阵

fileBin = "3835_23082/3835_23082_0_m.bin"
filePlan = "3835_23082/3835_23082_0_5_1.plan3"
save_path = "predict_23082.plan3"
predict_planfile(fileBin, filePlan, save_path=save_path)
