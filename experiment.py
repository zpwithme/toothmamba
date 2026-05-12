import torch
import torch.nn as nn
from torch import optim
from torch.distributions import Normal
import torch.nn.functional as F
import pytorch_lightning as pl
import numpy as np
from model import ToothEncoder, Tooth_VAE, Tooth_AE, DGCNN
from loss import GeometricReconstructionLoss, KLDLoss
from utils import compute_neighbor_tooth_distance_loss, compute_online_sdf_collision_loss, save_pcd, get_bidirection_ME_rot, get_bidirection_ME_trans, get_ME_trans, get_ME_rot, get_PCT, cal_pct_auc, save_npy, get_result, nll_loss, DirectionLoss
import os
from message import build_model_from_cfg
from collections import OrderedDict
from util.config import cfg_from_yaml_file
from pytorch3d.transforms import *

class ProcessPredictor(pl.LightningModule):
    def __init__(self, args, config = None):
        super(ProcessPredictor, self).__init__()
        
        self.args = args
        self.bidirection_predict = args.bidirection_prediction
        self.provide_final_state = args.provide_final_state
        self.model = ToothEncoder(args)
        self.predictor = build_model_from_cfg(config.model)
        self.cur_device = torch.device("cuda" if args.cuda else "cpu")
        # self.recon_loss = GeometricReconstructionLoss()
        # self.recon_loss = ChamferDistanceL1().cuda()
        self.kld_loss = KLDLoss()
        self.mse_loss = nn.MSELoss()
        self.gaussianNLLloss = nn.GaussianNLLLoss(eps=1e-6, full=True, reduction='mean')
        self.directionLoss = DirectionLoss(mode='mean')
        self.train_from_ckpt = args.train_from_ckpt
        if self.train_from_ckpt is True:
            self.load_Predictor(args.predictor_ckpt)

        # self.load_encoder(args.encoder_ckpt)
        self.save_hyperparameters()
        self.test_outputs = []

    def forward(self, raw_tooth, input_center, input_pca):
        B, T, N, C = raw_tooth.shape
        mask = torch.sum(raw_tooth, dim = [-1,-2]) == 0
        mask = mask.unsqueeze(-1).expand(-1, -1, N).unsqueeze(-1)
        raw_tooth_norm = raw_tooth - input_center[:,0,:,:].unsqueeze(2)
        scale = torch.max(torch.sqrt(torch.sum(torch.square(raw_tooth_norm), dim=-1)), dim=-1)[0]
        raw_tooth_norm = raw_tooth_norm / (scale.unsqueeze(-1).expand(-1, -1, N).unsqueeze(-1) + 1e-6)
        raw_tooth_norm = raw_tooth_norm * mask
        raw_tooth = raw_tooth.transpose(-1, -2)
        raw_tooth_norm = raw_tooth_norm.transpose(-1, -2).view(-1, C, N)

        start_state = self.get_input_state(input_center, input_pca)
        final_state = torch.flip(start_state, dims=[1])
        start_state = torch.concatenate((start_state, final_state), dim=-1)
        with torch.no_grad():
            state_embedding, tooth_embedding, tooth_point_embedding = self.model(start_state, raw_tooth_norm)
            trans_mean, rot_mean, trans_std, rot_std, _ = self.predictor(raw_tooth, state_embedding, tooth_embedding, tooth_point_embedding, input_center[:,0,:,:])
        return trans_mean, rot_mean, trans_std, rot_std
    
    def load_Predictor(self, ckpt):
        checkpoint = torch.load(ckpt)
        model_state_dict = checkpoint['state_dict']
        dgcnn_state_dict = OrderedDict()
        mamba_state_dict = OrderedDict()
        for k, v in model_state_dict.items():
            if k.startswith("predictor"):
                continue
            name = k.replace("model.", "")
            dgcnn_state_dict[name] = v
        for k, v in model_state_dict.items():
            if k.startswith("model"):
                continue
            name = k.replace("predictor.", "")
            if "ResidualBlock.0.norm" in name:
                name = name.replace("ResidualBlock.0.norm", "norm1")
            if "ResidualBlock.1.norm" in name:
                name = name.replace("ResidualBlock.1.norm", "norm2")
            mamba_state_dict[name] = v
        self.model.load_state_dict(dgcnn_state_dict)
        self.predictor.load_state_dict(mamba_state_dict)
    
    def load_encoder(self, ckpt):
        ckpt_path = os.path.join(ckpt, "checkpoints", "last.ckpt")
        checkpoint = torch.load(ckpt_path)
        model_state_dict = checkpoint['state_dict']
        new_state_dict = OrderedDict()
        for k, v in model_state_dict.items():
            name = k.replace("model.", "")  # remove `model.` prefix
            new_state_dict[name] = v
        TAE_model = Tooth_VAE(self.args)
        #TAE_model.load_state_dict(new_state_dict)
        self.model = TAE_model.Encoder.feature
    
    def get_next_dir(self, dir_name):
        existing_folder = os.listdir(dir_name)
        max_index = -1
        
        for folder in existing_folder:
            index = folder.split('/')[-1]
            if index > max_index:
                max_index = index
        
        next_index = max_index + 1
        return next_index
    
    def get_next_step_trans(self, center, pca, next_trans, next_rotate):
        next_center = center + next_trans * self.args.trans_threshold
        next_pca = pca + next_rotate * self.args.rotate_threshold
        return next_center, next_pca
    
    def get_step_trans(self, center, pca, process_trans, process_rotate):
        B, S, T, C = process_trans.shape
        center = center.unsqueeze(1).expand(-1, S, -1, -1)
        pca = pca.unsqueeze(1).expand(-1, S, -1, -1)
        process_center = center + process_trans
        process_pca = pca + process_rotate
        step_trans = torch.concatenate((process_center, process_pca), dim=-1)
        return step_trans
    
    def get_input_state(self, center, pca):
        start_state = torch.concatenate((center, pca), dim=-1)
        return start_state

    def get_final_state(self, center, pca, steps):
        start_state = torch.concatenate((center, pca), dim=-1)
        start_state = start_state.unsqueeze(1).expand(-1, steps, -1, -1)
        return start_state
    
    def split_per_step(self, process_trans, process_rot):
        trans_per_step = (process_trans[:,1:,:,:] - process_trans[:,:-1,:,:]) / self.args.trans_threshold
        rot_per_step = (process_rot[:,1:,:,:] - process_rot[:,:-1,:,:]) / self.args.rotate_threshold
        return trans_per_step, rot_per_step
    
    def split_backward_step(self, process_trans, process_rot):
        trans_per_backward_step = (process_trans[:,:-1,:,:] - process_trans[:,1:,:,:]) / self.args.trans_threshold
        rot_per_backward_step = (process_rot[:,:-1,:,:] - process_rot[:,1:,:,:]) / self.args.rotate_threshold
        return trans_per_backward_step, rot_per_backward_step
    
    def training_step(self, batch, batch_idx):
        # 注意使用loss mask
        # 加一下方向损失
        raw_tooth, raw_tooth_norm, final_centers, final_pca, process_trans, process_rot, center, pca, patient_id, step_mask = batch   #(B,T,3,N), (B,T,3,N), (B,T*N), (B,T,3,N), (B,T,3), (B,T,3,3)
        # print("patient_id:", patient_id)
        gt_steps = torch.sum(step_mask, dim=-1)
        grad_step = torch.arange(step_mask.shape[1]-1, device=gt_steps.device).unsqueeze(0).expand(step_mask.shape[0], -1)
        gt_steps = (gt_steps.unsqueeze(-1).expand(-1, step_mask.shape[1]-1) - grad_step).clamp(min=0).unsqueeze(-1)
        start_center = center + process_trans[:,0,:,:]
        start_pca = process_rot[:,0,:,:]
        # start_pca = torch.einsum('btij,btjk->btik', process_rot[:,0,:,:,:], pca)
        
        B, T, C, N = raw_tooth_norm.shape
        steps = process_rot.shape[1] - 1
        # compute input state
        if self.bidirection_predict:
            input_center = center.unsqueeze(1).expand(-1, steps+1, -1, -1) + process_trans
            input_pca = process_rot
        else:
            input_center = center.unsqueeze(1).expand(-1, steps, -1, -1) + process_trans[:,:-1,:,:]
            input_pca = process_rot[:,:-1,:,:]
        raw_tooth_norm = raw_tooth_norm.view(-1, C, N)

        start_state = self.get_input_state(input_center, input_pca)
        if self.provide_final_state:
            if self.bidirection_predict:
                final_state = torch.flip(start_state, dims=[1])
                start_state = torch.concatenate((start_state, final_state), dim=-1)
            else:
                final_state = self.get_final_state(final_centers, final_pca, steps)
                start_state = torch.concatenate((start_state, final_state), dim=-1)
        state_embedding, tooth_embedding, tooth_point_embedding = self.model(start_state, raw_tooth_norm)
        # 原方案直接输出从初始位置到当前位置的移动量和旋转量，感觉不是很合适，泛化性可能差了些，后续做rl微调的时候也不好做
        # pre_trans, pre_rot = self.predictor(raw_tooth, tooth_embedding, start_center) #(B,T,3,N) (B*T, DIM)
        # 现在改成模型输出下一步的移动量和旋转量的分布
        trans_mean, rot_mean, trans_std, rot_std, pred_steps, _ = self.predictor(raw_tooth, state_embedding, tooth_embedding, tooth_point_embedding, start_center)
        if self.bidirection_predict:
            forward_trans_mean, backward_trans_mean = trans_mean[:,:-1,:,:3],trans_mean[:,1:,:,3:]
            forward_rot_mean, backward_rot_mean = rot_mean[:,:-1,:,:3], rot_mean[:,1:,:,3:]
            forward_trans_std, backward_trans_std = trans_std[:,:-1,:,:3], trans_std[:,1:,:,3:]
            forward_rot_std, backward_rot_std = rot_std[:,:-1,:,:3], rot_std[:,1:,:,3:]
        # 得到每个step的trans和rot用于计算loss
        trans_per_step, rot_per_step = self.split_per_step(process_trans, process_rot)
        
        # 现在计算NLL_Loss
        step_mask = step_mask[:,1:].unsqueeze(-1).expand(-1, -1, T).unsqueeze(-1)
        pred_steps = pred_steps * step_mask[:,:,0,:]

        if self.bidirection_predict:
            forward_rot_std = torch.square(forward_rot_std) * step_mask
            forward_trans_std = torch.square(forward_trans_std) * step_mask
            backward_rot_std = torch.square(backward_rot_std) * step_mask
            backward_trans_std = torch.square(backward_trans_std) * step_mask
            trans_per_backward_step, rot_per_backward_step = self.split_backward_step(process_trans, process_rot)
            steps_loss = self.mse_loss(pred_steps, gt_steps)
            forward_rot_loss = self.gaussianNLLloss(forward_rot_mean, rot_per_step, forward_rot_std)
            forward_trans_loss = self.gaussianNLLloss(forward_trans_mean, trans_per_step, forward_trans_std)
            backward_rot_loss = self.gaussianNLLloss(backward_rot_mean, rot_per_backward_step, backward_rot_std)
            backward_trans_loss = self.gaussianNLLloss(backward_trans_mean, trans_per_backward_step, backward_trans_std)
            forward_rot_dir_loss = self.directionLoss(rot_per_step, forward_rot_mean)
            forward_trans_dir_loss = self.directionLoss(trans_per_step, forward_trans_mean)
            backward_rot_dir_loss = self.directionLoss(rot_per_backward_step, backward_rot_mean)
            backward_trans_dir_loss = self.directionLoss(trans_per_backward_step, backward_trans_mean)
            rot_loss = forward_rot_loss + backward_rot_loss
            trans_loss = forward_trans_loss + backward_trans_loss
            rot_dir_loss = forward_rot_dir_loss + backward_rot_dir_loss
            trans_dir_loss = forward_trans_dir_loss + backward_trans_dir_loss
        else:
            rot_std = torch.square(rot_std) * step_mask
            trans_std = torch.square(trans_std) * step_mask
            steps_loss = self.mse_loss(pred_steps, gt_steps)
            rot_loss = self.gaussianNLLloss(rot_mean, rot_per_step, rot_std)
            trans_loss = self.gaussianNLLloss(trans_mean, trans_per_step, trans_std)
            rot_dir_loss = self.directionLoss(rot_per_step, rot_mean)
            trans_dir_loss = self.directionLoss(trans_per_step, trans_mean)
        # rot_loss = torch.mean(rot_loss * step_mask)
        # trans_loss = torch.mean(trans_loss * step_mask)
        # 原来的损失函数计算预测位置与ground truth的l1_loss
        # step_trans = self.get_step_trans(center, pca, process_trans[:,1:,:,:], process_rot[:,1:,:,:])
        # step_mask = step_mask[:,1:].unsqueeze(-1).expand(-1, -1, T).unsqueeze(-1)
        # pred_trans = self.get_step_trans(start_center, start_pca, pre_trans, pre_rot)
        # step_trans = step_trans * step_mask
        # pred_trans = pred_trans * step_mask
        # smooth_trans = torch.concatenate((start_state[:,0,:,:].unsqueeze(1), pred_trans), dim=1)

        # # tooth_recon_loss = self.recon_loss(pred_points.reshape(B*steps, -1, 3).contiguous(), gt_points.transpose(-1, -2).reshape(B*steps, -1, 3).contiguous())
        # rot_loss = torch.sum(torch.sum(F.smooth_l1_loss(pred_trans[:,:,:,3:], step_trans[:,:,:,3:], reduction= "none"), dim=-1)) / pre_trans.shape[0]
        # trans_loss = torch.sum(torch.sum(F.smooth_l1_loss(pred_trans[:,:,:,:3], step_trans[:,:,:,:3], reduction= "none"), dim=-1)) / pre_trans.shape[0]
        
        # 进行大步长的预测时，平滑损失会导致预测精度严重下降
        # smooth_rot_loss = torch.sum(torch.sum(F.smooth_l1_loss(smooth_trans[:,1:,:,3:], smooth_trans[:,:-1,:,3:], reduction= "none"), dim=-1)) / pre_trans.shape[0]
        # smooth_trans_loss = torch.sum(torch.sum(F.smooth_l1_loss(smooth_trans[:,1:,:,:3], smooth_trans[:,:-1,:,:3], reduction= "none"), dim=-1)) / pre_trans.shape[0]
        with torch.no_grad():
            if self.bidirection_predict:
                ME_trans = get_bidirection_ME_trans(forward_trans_mean, backward_trans_mean, trans_per_step, trans_per_backward_step)
            else:
                ME_trans = get_ME_trans(trans_mean, trans_per_step)
        
        loss = trans_loss + rot_loss + 0.1 * rot_dir_loss + 0.1 * trans_dir_loss + 0.001 * steps_loss # + smooth_rot_loss + smooth_trans_loss
        # self.log("train_trans", ME_trans, on_epoch=True, prog_bar=True,  sync_dist=True)
        self.log_dict({"loss": loss, "trans_loss": trans_loss, "rot_loss": rot_loss, "ME_trans": ME_trans, "trans_dir_loss": 0.1 * trans_dir_loss, "rot_dir_loss": 0.1 * rot_dir_loss, "steps_loss": 0.01 * steps_loss}, sync_dist=True, prog_bar=False)
        return loss
    
    def validation_step(self, batch, batch_idx):
        raw_tooth, raw_tooth_norm,  final_centers, final_pca, process_trans, process_rot, center, pca, patient_id, step_mask = batch
        gt_steps = torch.sum(step_mask, dim=-1)
        grad_step = torch.arange(step_mask.shape[1]-1, device=gt_steps.device).unsqueeze(0).expand(step_mask.shape[0], -1)
        gt_steps = (gt_steps.unsqueeze(-1).expand(-1, step_mask.shape[1]-1) - grad_step).clamp(min=0).unsqueeze(-1)
        start_center = center + process_trans[:,0,:,:]
        start_pca = process_rot[:,0,:,:]
        B, T, C, N = raw_tooth_norm.shape
        steps = process_rot.shape[1] - 1
        # compute input state
        if self.bidirection_predict:
            input_center = center.unsqueeze(1).expand(-1, steps+1, -1, -1) + process_trans
            input_pca = process_rot
        else:
            input_center = center.unsqueeze(1).expand(-1, steps, -1, -1) + process_trans[:,:-1,:,:]
            input_pca = process_rot[:,:-1,:,:]
        raw_tooth_norm = raw_tooth_norm.view(-1, C, N)

        start_state = self.get_input_state(input_center, input_pca)
        if self.provide_final_state:
            if self.bidirection_predict:
                final_state = torch.flip(start_state, dims=[1])
                start_state = torch.concatenate((start_state, final_state), dim=-1)
            else:
                final_state = self.get_final_state(final_centers, final_pca, steps)
                start_state = torch.concatenate((start_state, final_state), dim=-1)
        state_embedding, tooth_embedding, tooth_point_embedding = self.model(start_state, raw_tooth_norm)
        
        # pre_trans, pre_rot = self.predictor(raw_tooth, tooth_embedding, start_center) #(B,T,3,N) (B*T, DIM)
        # pre_rot = quaternion_to_matrix(pre_rot)
        trans_mean, rot_mean, trans_std, rot_std, pred_steps, _ = self.predictor(raw_tooth, state_embedding, tooth_embedding, tooth_point_embedding, start_center)
        step_mask = step_mask[:,1:].unsqueeze(-1).expand(-1, -1, T).unsqueeze(-1)
        pred_steps = pred_steps * step_mask[:,:,0,:]
        if self.bidirection_predict:
            forward_trans_mean, backward_trans_mean = trans_mean[:,:-1,:,:3],trans_mean[:,1:,:,3:]
            forward_rot_mean, backward_rot_mean = rot_mean[:,:-1,:,:3], rot_mean[:,1:,:,3:]
            forward_trans_std, backward_trans_std = trans_std[:,:-1,:,:3], trans_std[:,1:,:,3:]
            forward_rot_std, backward_rot_std = rot_std[:,:-1,:,:3], rot_std[:,1:,:,3:]
        # 得到每个step的trans和rot用于计算loss
        trans_per_step, rot_per_step = self.split_per_step(process_trans, process_rot)
        
        # 现在计算NLL_Loss
        # step_mask = step_mask[:,1:].unsqueeze(-1).expand(-1, -1, T).unsqueeze(-1)
        if self.bidirection_predict:
            forward_rot_std = torch.square(forward_rot_std) * step_mask
            forward_trans_std = torch.square(forward_trans_std) * step_mask
            backward_rot_std = torch.square(backward_rot_std) * step_mask
            backward_trans_std = torch.square(backward_trans_std) * step_mask
            trans_per_backward_step, rot_per_backward_step = self.split_backward_step(process_trans, process_rot)
            steps_loss = self.mse_loss(pred_steps, gt_steps)
            forward_rot_loss = self.gaussianNLLloss(forward_rot_mean, rot_per_step, forward_rot_std)
            forward_trans_loss = self.gaussianNLLloss(forward_trans_mean, trans_per_step, forward_trans_std)
            backward_rot_loss = self.gaussianNLLloss(backward_rot_mean, rot_per_backward_step, backward_rot_std)
            backward_trans_loss = self.gaussianNLLloss(backward_trans_mean, trans_per_backward_step, backward_trans_std)
            forward_rot_dir_loss = self.directionLoss(rot_per_step, forward_rot_mean)
            forward_trans_dir_loss = self.directionLoss(trans_per_step, forward_trans_mean)
            backward_rot_dir_loss = self.directionLoss(rot_per_backward_step, backward_rot_mean)
            backward_trans_dir_loss = self.directionLoss(trans_per_backward_step, backward_trans_mean)
            rot_loss = forward_rot_loss + backward_rot_loss
            trans_loss = forward_trans_loss + backward_trans_loss
            rot_dir_loss = forward_rot_dir_loss + backward_rot_dir_loss
            trans_dir_loss = forward_trans_dir_loss + backward_trans_dir_loss
        else:
            rot_std = torch.square(rot_std) * step_mask
            trans_std = torch.square(trans_std) * step_mask
            steps_loss = self.mse_loss(pred_steps, gt_steps)
            rot_loss = self.gaussianNLLloss(rot_mean, rot_per_step, rot_std)
            trans_loss = self.gaussianNLLloss(trans_mean, trans_per_step, trans_std)
            rot_dir_loss = self.directionLoss(rot_per_step, rot_mean)
            trans_dir_loss = self.directionLoss(trans_per_step, trans_mean)
        # rot_loss = torch.mean(rot_loss * step_mask)
        # trans_loss = torch.mean(trans_loss * step_mask)
        # step_trans = self.get_step_trans(center, pca, process_trans[:,1:,:,:], process_rot[:,1:,:,:])
        # step_mask = step_mask[:,1:].unsqueeze(-1).expand(-1, -1, T).unsqueeze(-1)
        # pred_trans = self.get_step_trans(start_center, start_pca, pre_trans, pre_rot)
        # step_trans = step_trans * step_mask
        # pred_trans = pred_trans * step_mask
        # smooth_trans = torch.concatenate((start_state[:,0,:,:].unsqueeze(1), pred_trans), dim=1)

        # rot_loss = torch.sum(torch.sum(F.smooth_l1_loss(pred_trans[:,:,:,3:], step_trans[:,:,:,3:], reduction= "none"), dim=-1)) / pre_trans.shape[0]
        # trans_loss = torch.sum(torch.sum(F.smooth_l1_loss(pred_trans[:,:,:,:3], step_trans[:,:,:,:3], reduction= "none"), dim=-1)) / pre_trans.shape[0]
        
        loss = trans_loss + rot_loss + 0.1 * trans_dir_loss + 0.1 * rot_dir_loss + 0.001 * steps_loss # + smooth_rot_loss + smooth_trans_loss

        if self.bidirection_predict:
            ME_trans = get_bidirection_ME_trans(forward_trans_mean, backward_trans_mean, trans_per_step, trans_per_backward_step)
            ME_rot = get_bidirection_ME_rot(forward_rot_mean, backward_rot_mean, rot_per_step, rot_per_backward_step)
        else:
            ME_trans = get_ME_trans(trans_mean, trans_per_step)
            ME_rot = get_ME_rot(rot_mean, rot_per_step)
        self.log("val_loss", loss, on_epoch=True, prog_bar=True, sync_dist=True)
        self.log("val_steps_loss", 0.001 * steps_loss, on_epoch=True, prog_bar=True, sync_dist=True)
        self.log("val_trans", ME_trans, on_epoch=True, prog_bar=True,  sync_dist=True)
        self.log("val_rot", ME_rot, on_epoch=True, prog_bar=True,  sync_dist=True)
        self.log("val_trans_loss", trans_loss, on_epoch=True, prog_bar=False, sync_dist=True)
        self.log("val_rot_loss", rot_loss, on_epoch=True, prog_bar=False, sync_dist=True)
        self.log("val_trans_dir_loss", 0.1 * trans_dir_loss, on_epoch=True, prog_bar=False, sync_dist=True)
        self.log("val_rot_dir_loss", 0.1 * rot_dir_loss, on_epoch=True, prog_bar=False, sync_dist=True)
        # self.log("val_pct", ME_pct, on_epoch=True, prog_bar=True,  sync_dist=True)
        
    def close_to_target(self, center, target_center, pca, target_pca, trans_threshold=1.0, pca_threshold=0.05):
        center_gap = torch.abs(center - target_center)
        pca_gap = torch.abs(pca - target_pca)
        return torch.all(center_gap < trans_threshold) and torch.all(pca_gap < pca_threshold)
    
    def bidirection_step(self, trans, rot, input_center, input_pca, step, final_step=False):
        # 进行双向预测
        B, S, T, C = trans.shape
        forward_trans, backward_trans = trans[:,:,:,:3], trans[:,:,:,3:]
        forward_rot, backward_rot = rot[:,:,:,:3], rot[:,:,:,3:]
        next_center, next_pca = self.get_next_step_trans(input_center[:,step,:,:], input_pca[:,step,:,:], forward_trans[:,step,:,:], forward_rot[:,step,:,:])
        prev_center, prev_pca = self.get_next_step_trans(input_center[:,-step-1,:,:], input_pca[:,-step-1,:,:], backward_trans[:,-step-1,:,:], backward_rot[:,-step-1,:,:])
        if final_step:
            input_center[:,step+1,:,:] = (next_center + prev_center) / 2
            input_pca[:,step+1,:,:] = (next_pca + prev_pca) / 2
        else:
            input_center[:,step+1,:,:] = next_center
            # input_center[:,-step-2,:,:] = prev_center
            input_pca[:,step+1,:,:] = next_pca
            # input_pca[:,-step-2,:,:] = prev_pca
        return input_center, input_pca

    def test_step(self, batch, batch_idx):
        # 不需要划分步长进行训练了，一是当划分步长进行训练时存在严重的信息损失，二是划分步长训练出的模型在推理时难以对齐，大小步长预测出的结果很难精准的对齐
        # 目前的计算资源足够做50步以上的细粒度训练。但是训练出的模型在进行自回归推理时最后的表现不如训练时的准确，因为训练时只进行了下一步的预测，但是推理时
        # 自回归的预测了长度为N的步长，误差会逐步的累积
        # 有没有可能在训练时不只预测下一步，而是去预测后m步？这样在推理时应该能够减少误差的累积
        raw_tooth, raw_tooth_norm,  final_centers, final_pca, process_trans, process_rot, center, pca, patient_id, step_mask = batch
        gt_steps = torch.sum(step_mask, dim=-1)
        print("gt_steps:", gt_steps)
        # final_done_pca = torch.concatenate((final_pca[:,:,0,:], final_pca[:,:,1,:]), dim=-1)
        B, T, C, N = raw_tooth_norm.shape
        steps = process_rot.shape[1] - 1

        start_center = center + process_trans[:,0,:,:]
        start_pca = process_rot[:,0,:,:]
        # initial input state
        if self.bidirection_predict:
            # 双向预测
            input_center = (center + process_trans[:,0,:,:]).unsqueeze(1).repeat(1, steps+1, 1, 1)
            input_pca = process_rot[:,0,:,:].unsqueeze(1).repeat(1, steps+1, 1, 1)
            input_center[:,-1,:,:] = center + process_trans[:,-1,:,:]
            input_pca[:,-1,:,:] = process_rot[:,-1,:,:]
        else:
            # 单向预测
            input_center = (center + process_trans[:,0,:,:]).unsqueeze(1)
            input_pca = process_rot[:,0,:,:].unsqueeze(1)
        raw_tooth_norm = raw_tooth_norm.view(-1, C, N)

        if self.bidirection_predict:
            # for i in range(steps//2):
            start_state = self.get_input_state(input_center, input_pca)
            if self.provide_final_state:
                final_state = torch.flip(start_state, dims=[1])
                start_state = torch.concatenate((start_state, final_state), dim=-1)
            state_embedding, tooth_embedding, tooth_point_embedding = self.model(start_state, raw_tooth_norm)
            trans_mean, rot_mean, trans_std, rot_std, pred_steps, _ = self.predictor(raw_tooth, state_embedding, tooth_embedding, tooth_point_embedding, start_center)
            print(pred_steps.shape)
            total_steps = int(pred_steps[0,0,0].item())
            if total_steps % 2 != 0:
                total_steps += 1
            print("total_steps:", total_steps)  
            if total_steps <= gt_steps.item():
                input_center = input_center[:, :total_steps, :, :]
                input_pca = input_pca[:, :total_steps, :, :]
            else:
                repeat_num = int(total_steps - gt_steps.item())
                last_row = input_center[:,-1:,:,:]
                fill = last_row.repeat(1,repeat_num,1,1)
                input_center = torch.cat([input_center, fill], dim=1)
                last_row = input_pca[:,-1:,:,:]
                fill = last_row.repeat(1,repeat_num,1,1)
                input_pca = torch.cat([input_pca, fill], dim=1)
            input_center[:,-1,:,:] = center + process_trans[:,-1,:,:]
            input_pca[:,-1,:,:] = process_rot[:,-1,:,:]                     
            for i in range(total_steps-1):
                start_state = self.get_input_state(input_center, input_pca)
                if self.provide_final_state:
                    final_state = torch.flip(start_state, dims=[1])
                    start_state = torch.concatenate((start_state, final_state), dim=-1)
                state_embedding, tooth_embedding, tooth_point_embedding = self.model(start_state, raw_tooth_norm)
                trans_mean, rot_mean, trans_std, rot_std, pred_steps, _ = self.predictor(raw_tooth, state_embedding, tooth_embedding, tooth_point_embedding, start_center)
                # if i == total_steps // 2 - 1:
                #     input_center, input_pca = self.bidirection_step(trans_mean, rot_mean, input_center, input_pca, i, final_step=True)
                # else:
                input_center, input_pca = self.bidirection_step(trans_mean, rot_mean, input_center, input_pca, i)
            # front_slice = input_center[:, :total_steps // 2, :, :]
            # back_slice = input_center[:, -(total_steps // 2):, :, :]
            # input_center = torch.cat([front_slice, back_slice], dim=1)
            # front_slice = input_pca[:, :total_steps // 2, :, :]
            # back_slice = input_pca[:, -(total_steps // 2):, :, :]
            # input_pca = torch.cat([front_slice, back_slice], dim=1)
            # step_trans = self.get_step_trans(center, pca, process_trans[:,:,:,:], process_rot[:,:,:,:])
            # ME_trans = get_ME_trans(input_center[:,:,:,:].contiguous(), step_trans[:,:,:,:3].contiguous(), eval_step=True)
        else:
            # 先预测出总步数
            start_state = self.get_input_state(input_center, input_pca)
            if self.provide_final_state:
                final_state = self.get_final_state(final_centers, final_pca, start_state.shape[1])
                start_state = torch.concatenate((start_state, final_state), dim=-1)
            state_embedding, tooth_embedding, tooth_point_embedding = self.model(start_state, raw_tooth_norm)
            trans_mean, rot_mean, trans_std, rot_std, pred_steps, _ = self.predictor(raw_tooth, state_embedding, tooth_embedding, tooth_point_embedding, start_center)
            print(pred_steps.shape)
            total_steps = int(pred_steps[0,0,0].item())
            print("预测总步数:", total_steps)
            # 根据预测的步数修改input_center的尺寸
            if total_steps <= gt_steps.item():
                input_center = input_center[:, :total_steps, :, :]
                input_pca = input_pca[:, :total_steps, :, :]
            else:
                repeat_num = int(total_steps - gt_steps.item())
                last_row = input_center[:,-1:,:,:]
                fill = last_row.repeat(1,repeat_num,1,1)
                input_center = torch.cat([input_center, fill], dim=1)
                last_row = input_pca[:,-1:,:,:]
                fill = last_row.repeat(1,repeat_num,1,1)
                input_pca = torch.cat([input_pca, fill], dim=1)
            
            # 单向预测total_steps次
            for _ in range(total_steps):
                start_state = self.get_input_state(input_center, input_pca)
                if self.provide_final_state:
                    final_state = self.get_final_state(final_centers, final_pca, start_state.shape[1])
                    start_state = torch.concatenate((start_state, final_state), dim=-1)
                state_embedding, tooth_embedding, tooth_point_embedding = self.model(start_state, raw_tooth_norm)
                trans_mean, rot_mean, trans_std, rot_std, pred_step, _ = self.predictor(raw_tooth, state_embedding, tooth_embedding, tooth_point_embedding, start_center)
                # pre_rot = quaternion_to_matrix(pre_rot)
                # 从分布中采样（看需求是否使用）
                # std = torch.where(trans_std != 0, 0.11, trans_std)
                # trans_dist = Normal(trans_mean, std)
                # trans_step = trans_dist.sample()
                # rot_dist = Normal(rot_mean, std)
                # rot_step = rot_dist.sample()
                next_center, next_pca = self.get_next_step_trans(input_center[:,-1,:,:], input_pca[:,-1,:,:], trans_mean[:,-1,:,:], rot_mean[:,-1,:,:])
                # pred_trans = self.get_step_trans(start_center, start_pca, pre_trans, pre_rot)
                
                input_center = torch.concatenate((input_center, next_center.unsqueeze(1)), dim=1)
                # pred_pca = torch.stack((pred_trans[:,-1,:,3:6], pred_trans[:,-1,:,6:9], torch.zeros_like(pred_trans[:,-1,:,6:9])), dim=-2).unsqueeze(1)
                input_pca = torch.concatenate((input_pca, next_pca.unsqueeze(1)), dim=1)
        
        # step_mask = step_mask[:,1:].unsqueeze(-1).expand(-1, -1, T).unsqueeze(-1)
        # step_trans = self.get_step_trans(center, pca, process_trans[:,:steps,:,:], process_rot[:,:steps,:,:])
        
        # ME_trans_last = get_ME_trans(input_center[:,-1,:,:].contiguous(), step_trans[:,-1,:,:3].contiguous())
        # ME_rot_last = get_ME_rot(input_pca[:,-1,:,:].contiguous(), step_trans[:,-1,:,3:].contiguous())
        # print(input_center.shape)
        # print(step_trans.shape)
        # ME_trans = get_ME_trans(input_center[:,:,:,:].contiguous(), step_trans[:,:,:,:3].contiguous(), eval_step=True)
        # ME_rot = get_ME_rot(input_pca[:,:,:,:].contiguous(), step_trans[:,:,:,3:].contiguous())
        
        # save pred result and ground truth
        plan_path = self.args.plan_path
        pred_plan_save_path = os.path.join(self.args.result_path, "Pred_plan_random_N")
        gt_plan_save_path = os.path.join(self.args.result_path, "gt_plan_random_N")
        if not os.path.exists(pred_plan_save_path):
            os.mkdir(pred_plan_save_path)
        if not os.path.exists(gt_plan_save_path):
            os.mkdir(gt_plan_save_path)
        gt_rot = axis_angle_to_matrix(process_rot)
        pred_rot = axis_angle_to_matrix(input_pca)
        pred_trs = input_center - start_center.unsqueeze(1)
        
        plandir = os.path.join(plan_path, '2024-05-16_Train_AutoPlan_02', patient_id[0])
        if not os.path.exists(plandir):
            plandir = os.path.join(plan_path, '2024-05-29_Train_AutoPlan_03', patient_id[0])
        if not os.path.exists(plandir):
            plandir = os.path.join(plan_path, 'plans', patient_id[0])
        pred_plan_save_path = os.path.join(pred_plan_save_path, patient_id[0] + '_pred')
        gt_plan_save_path = os.path.join(gt_plan_save_path, patient_id[0] + '_gt')
        get_result(plandir, pred_plan_save_path, pred_trs[0], pred_rot[0])
        get_result(plandir, gt_plan_save_path, process_trans[0], gt_rot[0])

        # self.log("loss", loss, on_step=True, on_epoch=True, prog_bar=True, sync_dist=True)

        # return {'trans': ME_trans, 'rot': ME_rot, 'pct': ME_pct}

    def on_test_epoch_end(self):
        ALL_trans = np.array([x['trans'] for x in self.test_outputs])
        ALL_rot = np.array([x['rot'] for x in self.test_outputs])
        ALL_pct = np.array([x['pct'] for x in self.test_outputs])
        print(ALL_trans)
        print(ALL_rot)
        print(ALL_pct)
        save_path = os.path.join(self.args.result_path, "Predictor", "graph_data")
        if not os.path.exists(save_path):
            os.mkdir(save_path)
        trans_path = os.path.join(save_path, 'trans')
        rot_path = os.path.join(save_path, 'rot')
        pct_path = os.path.join(save_path, 'pct')
        np.save(trans_path, ALL_trans)
        np.save(rot_path, ALL_rot)
        np.save(pct_path, ALL_pct)
    
    def configure_optimizers(self):
        optimizer_mamba = optim.AdamW([{'params': self.predictor.parameters(), 'initial_lr': self.args.lr_mamba},\
            {'params': self.model.parameters(), 'initial_lr': self.args.lr_encoder}], lr=self.args.lr_mamba, weight_decay=self.args.mamba_weight_decay)
#        optimizer_mamba = optim.AdamW([{'params': self.predictor.parameters(), 'initial_lr': self.args.lr_mamba}], lr=self.args.lr_mamba, weight_decay=self.args.mamba_weight_decay)
        scheduler_mamba = optim.lr_scheduler.ExponentialLR(optimizer_mamba, gamma=self.args.gamma)

        return [optimizer_mamba], [scheduler_mamba]

class TargetPredictor(pl.LightningModule):
    def __init__(self, args, config = None):
        super(TargetPredictor, self).__init__()
        
        self.args = args
        self.UseBone = getattr(args, 'use_bone', False)  # 默认为False
        self.model = ToothEncoder(args)
        self.predictor = build_model_from_cfg(config.model)
        self.cur_device = torch.device("cuda" if args.cuda else "cpu")
        # self.recon_loss = ChamferDistanceL1().cuda()
        self.kld_loss = KLDLoss()
        self.mse_loss = nn.MSELoss()
        self.directionLoss = DirectionLoss(mode='mean')
        self.sdf_loss_weight = getattr(args, 'sdf_loss_weight', 0.1)
        self.sdf_margin = getattr(args, 'sdf_margin', 0.2)
        self.sdf_query_points = getattr(args, 'sdf_query_points', 64)
        self.sdf_obstacle_points = getattr(args, 'sdf_obstacle_points', 128)
        self.train_from_ckpt = args.train_from_ckpt
        if self.train_from_ckpt is True:
            self.load_Predictor(args.predictor_ckpt)

        # self.load_encoder(args.encoder_ckpt)
        self.save_hyperparameters()
        self.test_outputs = []

    def forward(self, raw_tooth, input_center, input_pca):
        B, T, N, C = raw_tooth.shape
        mask = torch.sum(raw_tooth, dim = [-1,-2]) == 0
        mask = mask.unsqueeze(-1).expand(-1, -1, N).unsqueeze(-1)
        raw_tooth_norm = raw_tooth - input_center.unsqueeze(2)
        scale = torch.max(torch.sqrt(torch.sum(torch.square(raw_tooth_norm), dim=-1)), dim=-1)[0]
        raw_tooth_norm = raw_tooth_norm / (scale.unsqueeze(-1).expand(-1, -1, N).unsqueeze(-1) + 1e-6)
        raw_tooth_norm = raw_tooth_norm * mask
        raw_tooth = raw_tooth.transpose(-1, -2)
        raw_tooth_norm = raw_tooth_norm.transpose(-1, -2).view(-1, C, N)

        start_state = self.get_input_state(input_center, input_pca)
        with torch.no_grad():
            state_embedding, tooth_embedding, tooth_point_embedding = self.model(start_state, raw_tooth_norm)
            trans, rot = self.predictor(raw_tooth, state_embedding, tooth_embedding, tooth_point_embedding)
        return trans, rot
    
    def load_Predictor(self, ckpt):
        checkpoint = torch.load(ckpt)
        model_state_dict = checkpoint['state_dict']
        dgcnn_state_dict = OrderedDict()
        mamba_state_dict = OrderedDict()
        for k, v in model_state_dict.items():
            if k.startswith("predictor"):
                continue
            name = k.replace("model.", "")
            dgcnn_state_dict[name] = v
        for k, v in model_state_dict.items():
            if k.startswith("model"):
                continue
            name = k.replace("predictor.", "")
            if "ResidualBlock.0.norm" in name:
                name = name.replace("ResidualBlock.0.norm", "norm1")
            if "ResidualBlock.1.norm" in name:
                name = name.replace("ResidualBlock.1.norm", "norm2")
            mamba_state_dict[name] = v
        self.model.load_state_dict(dgcnn_state_dict)
        self.predictor.load_state_dict(mamba_state_dict)
    
    def load_encoder(self, ckpt):
        ckpt_path = os.path.join(ckpt, "checkpoints", "last.ckpt")
        checkpoint = torch.load(ckpt_path)
        model_state_dict = checkpoint['state_dict']
        new_state_dict = OrderedDict()
        for k, v in model_state_dict.items():
            name = k.replace("model.", "")  # remove `model.` prefix
            new_state_dict[name] = v
        TAE_model = Tooth_VAE(self.args)
        #TAE_model.load_state_dict(new_state_dict)
        self.model = TAE_model.Encoder.feature
    
    def get_next_dir(self, dir_name):
        existing_folder = os.listdir(dir_name)
        max_index = -1
        
        for folder in existing_folder:
            index = folder.split('/')[-1]
            if index > max_index:
                max_index = index
        
        next_index = max_index + 1
        return next_index
    
    def get_next_step_trans(self, center, pca, next_trans, next_rotate):
        next_center = center + next_trans * self.args.trans_threshold
        next_pca = pca + next_rotate * self.args.rotate_threshold
        return next_center, next_pca
    
    def get_step_trans(self, center, pca, process_trans, process_rotate):
        B, S, T, C = process_trans.shape
        center = center.unsqueeze(1).expand(-1, S, -1, -1)
        pca = pca.unsqueeze(1).expand(-1, S, -1, -1)
        process_center = center + process_trans
        process_pca = pca + process_rotate
        step_trans = torch.concatenate((process_center, process_pca), dim=-1)
        return step_trans
    
    def get_input_state(self, center, pca):
        start_state = torch.concatenate((center, pca), dim=-1)
        return start_state
    
    def training_step(self, batch, batch_idx):
        if self.UseBone:
            raw_tooth, raw_tooth_norm, boneL, boneU, target_trans, target_rot, center, pca, patient_id, far_points_tensor, near_points_tensor = batch
        else:
            raw_tooth, raw_tooth_norm, target_trans, target_rot, center, pca, patient_id, far_points_tensor, near_points_tensor = batch   #(B,T,3,N), (B,T,3,N), (B,T*N), (B,T,3,N), (B,T,3), (B,T,3,3)
        
        B, T, C, N = raw_tooth_norm.shape
        raw_tooth_norm = raw_tooth_norm.view(-1, C, N)
        start_state = self.get_input_state(center, pca)
        if self.UseBone:
            state_embedding, tooth_embedding, tooth_point_embedding = self.model(start_state, raw_tooth_norm, boneL, boneU)
        else:
            state_embedding, tooth_embedding, tooth_point_embedding = self.model(start_state, raw_tooth_norm)

        pred_trans, pred_rot = self.predictor(raw_tooth, state_embedding, tooth_embedding, tooth_point_embedding)
        rot_loss = torch.sum(torch.sum(F.smooth_l1_loss(pred_rot, target_rot, reduction= "none"), dim=-1)) / pred_trans.shape[0]
        trans_loss = torch.sum(torch.sum(F.smooth_l1_loss(pred_trans, target_trans, reduction= "none"), dim=-1)) / pred_trans.shape[0]
        neighbor_loss = compute_neighbor_tooth_distance_loss(far_points_tensor, near_points_tensor, center, pca, pred_trans, pred_rot) * 0.5
        sdf_loss = compute_online_sdf_collision_loss(raw_tooth, center, pred_trans, pred_rot,
                                 margin=self.sdf_margin,
                                 query_points=self.sdf_query_points,
                                 obstacle_points=self.sdf_obstacle_points)
        weighted_sdf_loss = self.sdf_loss_weight * sdf_loss
        
        with torch.no_grad():
            ME_trans = get_ME_trans(pred_trans, target_trans)
            ME_rot = get_ME_rot(pred_rot, target_rot)
        
        loss = trans_loss + rot_loss * 0.1 + neighbor_loss + weighted_sdf_loss
        # self.log("train_trans", ME_trans, on_epoch=True, prog_bar=True,  sync_dist=True)
        self.log_dict({"loss": loss, "trans_loss": trans_loss, "rot_loss": rot_loss * 0.1, "neighbor_loss": neighbor_loss, "sdf_loss": weighted_sdf_loss, "sdf_loss_raw": sdf_loss, "ME_trans": ME_trans, "ME_rot": ME_rot}, sync_dist=True, prog_bar=False)
        return loss
    
    def validation_step(self, batch, batch_idx):
        if self.UseBone:
            raw_tooth, raw_tooth_norm, boneL, boneU, target_trans, target_rot, center, pca, patient_id, far_points_tensor, near_points_tensor = batch
        else:
            raw_tooth, raw_tooth_norm, target_trans, target_rot, center, pca, patient_id, far_points_tensor, near_points_tensor = batch   #(B,T,3,N), (B,T,3,N), (B,T*N), (B,T,3,N), (B,T,3), (B,T,3,3)
        
        B, T, C, N = raw_tooth_norm.shape
        raw_tooth_norm = raw_tooth_norm.view(-1, C, N)
        start_state = self.get_input_state(center, pca)
        if self.UseBone:
            state_embedding, tooth_embedding, tooth_point_embedding = self.model(start_state, raw_tooth_norm, boneL, boneU)
        else:
            state_embedding, tooth_embedding, tooth_point_embedding = self.model(start_state, raw_tooth_norm)

        pred_trans, pred_rot = self.predictor(raw_tooth, state_embedding, tooth_embedding, tooth_point_embedding)
        rot_loss = torch.sum(torch.sum(F.smooth_l1_loss(pred_rot, target_rot, reduction= "none"), dim=-1)) / pred_trans.shape[0]
        trans_loss = torch.sum(torch.sum(F.smooth_l1_loss(pred_trans, target_trans, reduction= "none"), dim=-1)) / pred_trans.shape[0]
        neighbor_loss = compute_neighbor_tooth_distance_loss(far_points_tensor, near_points_tensor, center, pca, pred_trans, pred_rot) * 0.5
        sdf_loss = compute_online_sdf_collision_loss(raw_tooth, center, pred_trans, pred_rot,
                                 margin=self.sdf_margin,
                                 query_points=self.sdf_query_points,
                                 obstacle_points=self.sdf_obstacle_points)
        weighted_sdf_loss = self.sdf_loss_weight * sdf_loss
        
        with torch.no_grad():
            ME_trans = get_ME_trans(pred_trans, target_trans)
            ME_rot = get_ME_rot(pred_rot, target_rot)
        
        loss = trans_loss + rot_loss + neighbor_loss + weighted_sdf_loss

        self.log("val_loss", loss, on_epoch=True, prog_bar=True, sync_dist=True)
        self.log("val_trans", ME_trans, on_epoch=True, prog_bar=True,  sync_dist=True)
        self.log("val_rot", ME_rot, on_epoch=True, prog_bar=True,  sync_dist=True)
        self.log("val_trans_loss", trans_loss, on_epoch=True, prog_bar=False, sync_dist=True)
        self.log("val_rot_loss", rot_loss, on_epoch=True, prog_bar=False, sync_dist=True)
        self.log("val_neighbor_loss", neighbor_loss, on_epoch=True, prog_bar=False, sync_dist=True)
        self.log("val_sdf_loss", weighted_sdf_loss, on_epoch=True, prog_bar=False, sync_dist=True)
        self.log("val_sdf_loss_raw", sdf_loss, on_epoch=True, prog_bar=False, sync_dist=True)

    def test_step(self, batch, batch_idx):
        
        if self.UseBone:
            raw_tooth, raw_tooth_norm, boneL, boneU, target_trans, target_rot, center, pca, patient_id = batch
        else:
            raw_tooth, raw_tooth_norm, target_trans, target_rot, center, pca, patient_id = batch   #(B,T,3,N), (B,T,3,N), (B,T*N), (B,T,3,N), (B,T,3), (B,T,3,3)
        
        B, T, C, N = raw_tooth_norm.shape
        raw_tooth_norm = raw_tooth_norm.view(-1, C, N)
        start_state = self.get_input_state(center, pca)
        if self.UseBone:
            state_embedding, tooth_embedding, tooth_point_embedding = self.model(start_state, raw_tooth_norm, boneL, boneU)
        else:
            state_embedding, tooth_embedding, tooth_point_embedding = self.model(start_state, raw_tooth_norm)

        pred_trans, pred_rot = self.predictor(raw_tooth, state_embedding, tooth_embedding, tooth_point_embedding)
        print(torch.max(torch.abs(pred_trans)))
        rot_loss = torch.sum(torch.sum(F.smooth_l1_loss(pred_rot, target_rot, reduction= "none"), dim=-1)) / pred_trans.shape[0]
        trans_loss = torch.sum(torch.sum(F.smooth_l1_loss(pred_trans / 10, target_trans / 10, reduction= "none"), dim=-1)) / pred_trans.shape[0]
        
        with torch.no_grad():
            ME_trans = get_ME_trans(pred_trans, target_trans)
            ME_rot = get_ME_rot(pred_rot, target_rot)
        
        loss = trans_loss + rot_loss
        print(patient_id)
        print(loss)
        loss =  trans_loss + rot_loss / 10

        ME_trans = get_ME_trans(pred_trans, target_trans)  
        print(ME_trans)  
        ME_rot = get_ME_rot(pred_rot, target_rot)

        #for i in range(B):
            #self.test_pct.append(ME_pct[i].item())
        
        # ME_pct = torch.mean(ME_pct)
        self.test_outputs.append({'trans': ME_trans.detach().cpu(), 'rot': ME_rot.detach().cpu()})
        self.log("loss", loss, on_step=True, on_epoch=True, prog_bar=True, sync_dist=True)
        self.log_dict({"test_loss": loss, "test_trans_loss": trans_loss, "test_rot_loss": rot_loss / 10, "ME_trans": ME_trans, "ME_rot": ME_rot}, sync_dist=True)
        # return {'trans': ME_trans, 'rot': ME_rot, 'pct': ME_pct}

    def on_test_epoch_end(self):
        ALL_trans = np.array([x['trans'] for x in self.test_outputs])
        ALL_rot = np.array([x['rot'] for x in self.test_outputs])
        ALL_pct = np.array([x['pct'] for x in self.test_outputs])
        print(ALL_trans)
        print(ALL_rot)
        print(ALL_pct)
        save_path = os.path.join(self.args.result_path, "Predictor", "graph_data")
        if not os.path.exists(save_path):
            os.mkdir(save_path)
        trans_path = os.path.join(save_path, 'trans')
        rot_path = os.path.join(save_path, 'rot')
        pct_path = os.path.join(save_path, 'pct')
        np.save(trans_path, ALL_trans)
        np.save(rot_path, ALL_rot)
        np.save(pct_path, ALL_pct)
    
    def configure_optimizers(self):
        optimizer_mamba = optim.AdamW([{'params': self.predictor.parameters(), 'initial_lr': self.args.lr_mamba},\
            {'params': self.model.parameters(), 'initial_lr': self.args.lr_encoder}], lr=self.args.lr_mamba, weight_decay=self.args.mamba_weight_decay)
#        optimizer_mamba = optim.AdamW([{'params': self.predictor.parameters(), 'initial_lr': self.args.lr_mamba}], lr=self.args.lr_mamba, weight_decay=self.args.mamba_weight_decay)
        scheduler_mamba = optim.lr_scheduler.ExponentialLR(optimizer_mamba, gamma=self.args.gamma)

        return [optimizer_mamba], [scheduler_mamba]


class VAExperiment(pl.LightningModule):
    def __init__(self, args):
        super(VAExperiment, self).__init__()

        self.model = Tooth_VAE(args)
        self.args = args
        self.cur_device = torch.device("cuda" if args.cuda else "cpu")
        self.recon_loss = GeometricReconstructionLoss()
        self.kld_loss = KLDLoss()

    def forward(self, input):
        return self.model(input)
    
    def training_step(self, batch, batch_idx):
        PointCloud, mu, log_std = self.model(batch)
        tooth_recon_loss, point_recon_loss = self.recon_loss(PointCloud, batch)
        kld_loss = self.kld_loss(mu, log_std)
        loss = tooth_recon_loss + kld_loss
        self.log_dict({"loss": loss, "tooth_recon_loss": tooth_recon_loss, "point_recon_loss": point_recon_loss, "kld_loss": kld_loss}, sync_dist=True)

        return loss
    
    def validation_step(self, batch, batch_idx):
        PointCloud, mu, log_std = self.model(batch)
        tooth_recon_loss, point_recon_loss = self.recon_loss(PointCloud, batch)
        kld_loss = self.kld_loss(mu, log_std)
        loss = tooth_recon_loss + kld_loss
        self.log_dict({"val_loss": loss, "val_tooth_recon_loss": tooth_recon_loss, "val_point_recon_loss": point_recon_loss, "val_kld_loss": kld_loss}, sync_dist=True)
    
    def test_step(self, batch, batch_idx):
        PointCloud, mu, log_std = self.model(batch)
        pcd_save_path = os.path.join(self.args.result_path,"VAE")
        origin_path = os.path.join(pcd_save_path, "origin")
        reconstruct_path = os.path.join(pcd_save_path, "reconstruct")
        for i in range(batch.shape[0]):
            origin_file = os.path.join(origin_path, str(batch_idx * batch.shape[0] + i) + '.obj')
            reconstruct_file = os.path.join(reconstruct_path, str(batch_idx * batch.shape[0] + i) + '.obj')
            save_pcd(batch[i], origin_file)
            save_pcd(PointCloud[i], reconstruct_file)
        tooth_recon_loss, point_recon_loss = self.recon_loss(PointCloud, batch)
        tooth_recon_loss, point_recon_loss = self.recon_loss(PointCloud, batch)
        kld_loss = self.kld_loss(mu, log_std)
        loss = tooth_recon_loss + kld_loss
        self.log_dict({"test_loss": loss, "test_tooth_recon_loss": tooth_recon_loss, "test_point_recon_loss": point_recon_loss, "test_kld_loss": kld_loss}, sync_dist=True)

    def configure_optimizers(self):
        if self.args.use_sgd:
            optimizer = optim.SGD(self.model.parameters(), lr=self.args.lr, momentum=self.args.momentum, weight_decay=self.args.weight_decay)
        else:
            optimizer = optim.Adam(self.model.parameters(), lr=self.args.lr, weight_decay=self.args.weight_decay)
        scheduler = optim.lr_scheduler.ExponentialLR(optimizer, gamma=self.args.gamma)

        return [optimizer], [scheduler]


class AExperiment(pl.LightningModule):
    def __init__(self, args):
        super(AExperiment, self).__init__()

        self.model = Tooth_AE(args)
        self.args = args
        self.cur_device = torch.device("cuda" if args.cuda else "cpu")
        self.recon_loss = GeometricReconstructionLoss()

    def forward(self, input):
        return self.model(input)
    
    def training_step(self, batch, batch_idx):
        PointCloud = self.model(batch)
        tooth_recon_loss, point_recon_loss = self.recon_loss(PointCloud, batch)
        loss = tooth_recon_loss
        self.log_dict({"loss": loss, "tooth_recon_loss": tooth_recon_loss, "point_recon_loss": point_recon_loss}, sync_dist=True)

        return loss
    
    def validation_step(self, batch, batch_idx):
        PointCloud = self.model(batch)
        tooth_recon_loss, point_recon_loss = self.recon_loss(PointCloud, batch)
        loss = tooth_recon_loss
        self.log_dict({"val_loss": loss, "val_tooth_recon_loss": tooth_recon_loss, "val_point_recon_loss": point_recon_loss}, sync_dist=True)
    
    def test_step(self, batch, batch_idx):
        pcd_save_path = self.args.result_path
        origin_path = os.path.join(pcd_save_path, "origin")
        reconstruct_path = os.path.join(pcd_save_path, "reconstruct")
        PointCloud = self.model(batch)
        for i in range(batch.shape[0]):
            origin_file = os.path.join(origin_path, str(batch_idx * batch.shape[0] + i) + '.obj')
            reconstruct_file = os.path.join(reconstruct_path, str(batch_idx * batch.shape[0] + i) + '.obj')
            save_pcd(batch[i], origin_file)
            save_pcd(PointCloud[i], reconstruct_file)
        tooth_recon_loss, point_recon_loss = self.recon_loss(PointCloud, batch)
        loss = tooth_recon_loss
        self.log_dict({"test_loss": loss, "test_tooth_recon_loss": tooth_recon_loss, "test_point_recon_loss": point_recon_loss}, sync_dist=True)

    def configure_optimizers(self):
        if self.args.use_sgd:
            optimizer = optim.SGD(self.model.parameters(), lr=self.args.lr, momentum=self.args.momentum, weight_decay=self.args.weight_decay)
        else:
            optimizer = optim.Adam(self.model.parameters(), lr=self.args.lr, weight_decay=self.args.weight_decay)
        scheduler = optim.lr_scheduler.ExponentialLR(optimizer, gamma=self.args.gamma)

        return [optimizer], [scheduler]
