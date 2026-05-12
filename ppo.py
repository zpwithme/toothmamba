import torch
import torch.nn as nn
from torch import optim
from torch.distributions import Normal
import torch.nn.functional as F
import pytorch_lightning as pl
import numpy as np
from loss import KLDLoss
from extensions.chamfer_dist import ChamferDistanceL1
from utils import get_ME_trans, get_ME_rot, get_result, whiten, clip_by_value, flatten_dict
import os
from message import build_model_from_cfg
from collections import OrderedDict
from util.config import cfg_from_yaml_file
from pytorch3d.transforms import *
from experiment import Predictor

# Cell

class AdaptiveKLController:

    def __init__(self, init_kl_coef, target, horizon):
        self.value = init_kl_coef
        self.target = target
        self.horizon = horizon

    def update(self, current, n_steps):
        target = self.target
        proportional_error = np.clip(current / target - 1, -0.2, 0.2)
        mult = 1 + proportional_error * n_steps / self.horizon
        self.value *= mult

# Cell

class FixedKLController:
    """Fixed KL controller."""
    def __init__(self, kl_coef):
        self.value = kl_coef

    def update(self, current, n_steps):
        pass

class PPOFinetune(pl.LightningModule):
    def __init__(self, args, config):
        super(PPOFinetune, self).__init__()

        self.args = args
        self.config = config
        self.hidden_state_size = args.state_output_dim + args.output_channels
        self.provide_final_state = args.provide_final_state
        self.model = Predictor.load_from_checkpoint(config.base_model_path)
        self.tokenizer = self.model.model
        self.predictor = self.model.predictor
        self.predictor.rot_min_std = 0.2
        self.predictor.trans_min_std = 0.2
        self.ref_model = Predictor.load_from_checkpoint(config.base_model_path)
        self.ref_tokenizer = self.ref_model.model
        self.ref_predictor = self.ref_model.predictor
        self.val_head = nn.Linear(self.hidden_state_size, 1)
        
        if config.adap_kl_ctrl:
            self.kl_ctl = AdaptiveKLController(config.init_kl_coef, config.target, config.horizen)
        else:
            self.kl_ctl = FixedKLController(config.init_kl_coef)

        self.cur_device = torch.device("cuda" if args.cuda else "cpu")
        self.recon_loss = ChamferDistanceL1().cuda()
        self.kld_loss = KLDLoss()
        self.gaussianNLLloss = nn.GaussianNLLLoss(eps=1e-6, full=True, reduction='mean')
        self.automatic_optimization = False

        self.save_hyperparameters()
        self.test_outputs = []
        
    def forward(self, raw_tooth, raw_tooth_norm, center):
        raw_point_embedding, raw_tooth_embedding = self.model(raw_tooth_norm)
        pred_points, pre_trans, pre_rot = self.predictor(raw_tooth, raw_tooth_embedding, raw_point_embedding, center)

        return pred_points
    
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
            mamba_state_dict[name] = v
        self.model.load_state_dict(dgcnn_state_dict)
        self.predictor.load_state_dict(mamba_state_dict)
    
    def get_next_dir(self, dir_name):
        existing_folder = os.listdir(dir_name)
        max_index = -1
        
        for folder in existing_folder:
            index = folder.split('/')[-1]
            if index > max_index:
                max_index = index
        
        next_index = max_index + 1
        return next_index
    
    def get_step_trans(self, center, pca, process_trans, process_rotate):
        B, S, T, C = process_trans.shape
        center = center.unsqueeze(1).expand(-1, S, -1, -1)
        pca = pca.unsqueeze(1).expand(-1, S, -1, -1)
        process_center = center + process_trans
        process_pca = pca + process_rotate
        return process_center, process_pca
    
    def get_next_step_trans(self, center, pca, next_trans, next_rotate):
        next_center = center + next_trans * self.args.trans_threshold
        next_pca = pca + next_rotate * self.args.rotate_threshold
        return next_center, next_pca
    
    def get_input_state(self, center, pca):
        start_state = torch.concatenate((center, pca), dim=-1)
        return start_state

    def get_final_state(self, center, pca, steps):
        start_state = torch.concatenate((center, pca), dim=-1)
        start_state = start_state.unsqueeze(1).expand(-1, steps, -1, -1)
        return start_state
    
    def sample_action(self, mean, std):
        dist = Normal(mean, std)
        return dist.sample()
    
    def logprob_from_dist(self, mean, std, x):
        dist = Normal(mean, std)
        return dist.log_prob(x)
    
    def entropy_from_dist(self, mean, std):
        dist = Normal(mean, std)
        return dist.entropy()
    
    @torch.no_grad()
    def generate_episode(self, batch, validate=False):
        raw_tooth, raw_tooth_norm,  final_centers, final_pca, process_trans, process_rot, center, pca, patient_id, step_mask = batch
        
        start_center = center + process_trans[:,0,:,:]
        start_pca = process_rot[:,0,:,:]
        input_center = (center + process_trans[:,0,:,:]).unsqueeze(1)
        input_pca = process_rot[:,0,:,:].unsqueeze(1)
        B, T, C, N = raw_tooth_norm.shape
        steps = process_rot.shape[1] - 1
        raw_tooth_norm = raw_tooth_norm.view(-1, C, N)
        total_trans_step = None
        total_rot_step = None
        
        for _ in range(steps):
            start_state = self.get_input_state(input_center, input_pca)
            if self.provide_final_state:
                final_state = self.get_final_state(final_centers, final_pca, start_state.shape[1])
                start_state = torch.concatenate((start_state, final_state), dim=-1)
            tooth_embedding = self.tokenizer(start_state, raw_tooth_norm)
            trans_mean, rot_mean, trans_std, rot_std, hidden_state = self.predictor(raw_tooth, tooth_embedding, start_center) #(B,T,3,N) (B*T, DIM)
            if validate:
                trans_step = trans_mean[:,-1,:,:]
                rot_step = rot_mean[:,-1,:,:]
            else:
                trans_step = self.sample_action(trans_mean[:,-1,:,:], trans_std[:,-1,:,:])
                rot_step = self.sample_action(rot_mean[:,-1,:,:], rot_std[:,-1,:,:])
            next_center, next_pca = self.get_next_step_trans(input_center[:,-1,:,:], input_pca[:,-1,:,:], trans_step, rot_step)
            
            if total_trans_step is None:
                total_trans_step = trans_step.unsqueeze(1)
                total_rot_step = rot_step.unsqueeze(1)
            else:
                total_trans_step = torch.concatenate((total_trans_step, trans_step.unsqueeze(1)), dim=1)
                total_rot_step = torch.concatenate((total_rot_step, rot_step.unsqueeze(1)), dim=1)

            input_center = torch.concatenate((input_center, next_center.unsqueeze(1)), dim=1)
            # pred_pca = torch.stack((pred_trans[:,-1,:,3:6], pred_trans[:,-1,:,6:9], torch.zeros_like(pred_trans[:,-1,:,6:9])), dim=-2).unsqueeze(1)
            input_pca = torch.concatenate((input_pca, next_pca.unsqueeze(1)), dim=1)

        value = self.val_head(hidden_state)
        #计算logprobs和ref_logprobs，表示input_state在生成分布下的采样概率
        trans_logprob = self.logprob_from_dist(trans_mean, trans_std, total_trans_step)
        rot_logprob = self.logprob_from_dist(rot_mean, rot_std, total_rot_step)
        logprob = torch.concatenate((trans_logprob, rot_logprob), dim=-1)
        logprob = torch.prod(logprob, dim=-1)
        # tooth_embedding_ref = self.ref_tokenizer(start_state, raw_tooth_norm)
        ref_trans_mean, ref_rot_mean, ref_trans_std, ref_rot_std, _ = self.ref_predictor(raw_tooth, tooth_embedding, start_center)
        ref_trans_logprob = self.logprob_from_dist(ref_trans_mean, ref_trans_std, total_trans_step)
        ref_rot_lobprob = self.logprob_from_dist(ref_rot_mean, ref_rot_std, total_rot_step)
        ref_logprob = torch.concatenate((ref_trans_logprob, ref_rot_lobprob), dim=-1)
        ref_logprob = torch.prod(ref_logprob, dim=-1)
        
        return input_center[:,1:,:,:].contiguous(), input_pca[:,1:,:,:].contiguous(), tooth_embedding, total_trans_step, total_rot_step, logprob, ref_logprob, value
    
    def compute_rule_based_rewards(self, input_center, input_pca, process_trans, process_rot, center):
        B, S, T, C = input_center.shape
        start_center = center + process_trans[:,0,:,:]
        start_pca = process_rot[:,0,:,:]
        gt_center, gt_pca = self.get_step_trans(start_center, start_pca, process_trans[:,1:,:,:], process_rot[:,1:,:,:])
        if self.provide_final_state:
            center_reward = -torch.sqrt(torch.sum(torch.square(input_center - gt_center), dim=-1, keepdim=True))
            pca_reward = -torch.sqrt(torch.sum(torch.square(input_pca - gt_pca), dim=-1, keepdim=True))
            reward = self.config.center_reward_scale * center_reward + self.config.pca_reward_scale * pca_reward
        else:
            center_reward = -torch.sqrt(torch.sum(torch.square(input_center[:,-1,:,:] - gt_center[:,-1,:,:]), dim=-1, keepdim=True))
            pca_reward = -torch.sqrt(torch.sum(torch.square(input_pca[:,-1,:,:] - gt_pca[:,-1,:,:]), dim=-1, keepdim=True))
            reward = torch.zeros(size=(B, S, T, 1)).to(pca_reward)
            reward[:,-1,:,:] = (self.config.center_reward_scale * center_reward + self.config.pca_reward_scale * pca_reward + 10) / 10.0
        return reward
    
    def compute_reward_with_kl_penalty(self, rewards, logprob, ref_logprob):
        kl = logprob - ref_logprob
        kl_penalty = -self.kl_ctl.value * kl
        rewards = rewards + kl_penalty.unsqueeze(-1)
        return rewards, kl_penalty
    
    def loss(self, old_logprobs, values, rewards, trans_step, rot_step, model_input):
        old_logprobs = old_logprobs.unsqueeze(-1)
        raw_tooth, tooth_embedding, start_center = model_input
        lastgaelam = 0
        advantage_reversed = []
        steps = trans_step.shape[1]
        
        for t in reversed(range(steps)):
            next_value = values[:,t+1,:] if t + 1 < steps else 0.0
            delta = next_value * self.config.gamma + rewards[:,t,:] - values[:,t,:]
            # advantage_reversed.append(delta)
            # use gae
            lastgaelam = delta + self.config.gamma * self.config.lam * lastgaelam
            advantage_reversed.append(lastgaelam)
        advantages = torch.stack(advantage_reversed[::-1], dim=1)
        
        returns = advantages + values
        # advantages = whiten(advantages)
        advantages = advantages.detach()
        
        trans_mean, rot_mean, trans_std, rot_std, hidden_state = self.predictor(raw_tooth, tooth_embedding, start_center)
        hidden_state = hidden_state.detach()
        vpred = self.val_head(hidden_state)
        trans_logprob = self.logprob_from_dist(trans_mean, trans_std, trans_step)
        rot_logprob = self.logprob_from_dist(rot_mean, rot_std, rot_step)
        logprobs = torch.concatenate((trans_logprob, rot_logprob), dim=-1)
        logprobs = torch.prod(logprobs, dim=-1, keepdim=True)
        
        vpred_clipped = clip_by_value(vpred, values - self.config.clip_value_range, values + self.config.clip_value_range)
        vf_losses1 = torch.square(vpred - returns)
        vf_losses2 = torch.square(vpred_clipped - returns)
        vf_loss = 0.5 * torch.mean(torch.max(vf_losses1, vf_losses2))
        vf_clipfrac = torch.mean(torch.gt(vf_losses2, vf_losses1).double())
        
        ratio = torch.exp(logprobs - old_logprobs)
        ratio_clipped = torch.clamp(ratio, 1.0 - self.config.clip_ratio_range, 1.0 + self.config.clip_ratio_range)
        max_ratio = torch.max(ratio)
        pg_loss1 = -ratio * advantages
        pg_loss2 = -ratio_clipped * advantages
        pg_loss = torch.mean(torch.max(pg_loss1, pg_loss2))
        pg_clipfrac = torch.mean(torch.gt(pg_loss2, pg_loss1).double())
        # pg_loss = torch.mean(-ratio_clipped * advantages)
        
        trans_entropy = torch.mean(self.entropy_from_dist(trans_mean, trans_std))
        rot_entropy = torch.mean(self.entropy_from_dist(rot_mean, rot_std))
        approxkl = .5 * torch.mean((logprobs - old_logprobs)**2)
        policykl = torch.mean(logprobs - old_logprobs)
        return_mean, return_var = torch.mean(returns), torch.var(returns)
        value_mean, value_var = torch.mean(values), torch.var(values)

        stats = dict(
            loss=dict(policy=pg_loss, value=vf_loss),
            policy=dict(trans_entropy=trans_entropy, rot_entropy=rot_entropy, approxkl=approxkl, policykl=policykl,
                        advantages_mean=torch.mean(advantages)),
            returns=dict(mean=return_mean, var=return_var),
            val=dict(vpred=torch.mean(vpred), error=torch.mean((vpred - returns) ** 2),
                     clipfrac=vf_clipfrac, mean=value_mean, var=value_var),
        )
        return pg_loss, vf_loss, flatten_dict(stats)
    
    def training_step(self, batch, batch_idx):
        actor_opt, critic_opt = self.optimizers()
        actor_sch, critic_sch = self.lr_schedulers()
        raw_tooth, raw_tooth_norm,  final_centers, final_pca, process_trans, process_rot, center, pca, patient_id, step_mask = batch
        start_center = center + process_trans[:,0,:,:]
        start_pca = process_rot[:,0,:,:]
        input_center, input_pca, tooth_embedding, trans_step, rot_step, logprob, ref_logprob, value = self.generate_episode(batch)
        rewards = self.compute_rule_based_rewards(input_center, input_pca, process_trans, process_rot, center)
        scored_rewards, kl_penalty = self.compute_reward_with_kl_penalty(rewards, logprob, ref_logprob)
        model_input = (raw_tooth, tooth_embedding, start_center)
        
        for i in range(self.config.ppo_epoch):
            pg_loss, vf_loss, stats = self.loss(logprob, value, scored_rewards, trans_step, rot_step, model_input)
            # loss = pg_loss + self.config.v_coef * vf_loss
            gt_center, gt_pca = self.get_step_trans(start_center, start_pca, process_trans[:,1:,:,:], process_rot[:,1:,:,:])
            ME_trans = get_ME_trans(input_center, gt_center)
            ME_rot = get_ME_rot(input_pca, gt_pca)
            # 反向传播
            actor_opt.zero_grad()
            self.manual_backward(pg_loss)
            torch.nn.utils.clip_grad_norm_(self.predictor.parameters(), max_norm=1.0)
            # for name, param in self.predictor.named_parameters():
            #     if name == 'trans_mean.weight' and param.grad is not None:
            #         print(f"{name}梯度范围: {param.grad.min():.4f} ~ {param.grad.max():.4f}")
            #     if name == 'rot_mean.weight' and param.grad is not None:
            #         print(f"{name}梯度范围: {param.grad.min():.4f} ~ {param.grad.max():.4f}")
            # for name, param in self.val_head.named_parameters():
            #     if param.grad is not None:
            #         print(f"val_head.{name}梯度范围: {param.grad.min():.4f} ~ {param.grad.max():.4f}")
            actor_opt.step()

            critic_opt.zero_grad()
            self.manual_backward(vf_loss)
            torch.nn.utils.clip_grad_norm_(self.val_head.parameters(), max_norm=1.0)
            # for name, param in self.predictor.named_parameters():
            #     if param.grad is not None:
            #         print(f"critic.{name}梯度范围: {param.grad.min():.4f} ~ {param.grad.max():.4f}")
            # for name, param in self.val_head.named_parameters():
            #     if param.grad is not None:
            #         print(f"critic.val_head.{name}梯度范围: {param.grad.min():.4f} ~ {param.grad.max():.4f}")
            critic_opt.step()

        critic_sch.step()
        actor_sch.step()
        # actor_opt.zero_grad()
        # self.manual_backward(pg_loss)
        # actor_opt.step()
        # critic_opt.zero_grad()
        # self.manual_backward(vf_loss)
        # critic_opt.step()
        
        # actor_sch.step()
        # critic_sch.step()
        if self.provide_final_state:
            log_rewards = torch.mean(rewards)
        else:
            log_rewards = torch.mean(rewards[:,-1,:,:])
        self.log("pg_loss", pg_loss, prog_bar=True)
        self.log("vf_loss", vf_loss, prog_bar=True)
        self.log("train_trans", ME_trans, prog_bar=True)
        self.log("train_rot", ME_rot, prog_bar=True)
        self.log("rule_base_reward", log_rewards, prog_bar=True)        
        # self.log("kl_penalty", torch.mean(kl_penalty), prog_bar=True)
        self.log_dict(stats)
        # return loss
    
    def validation_step(self, batch, batch_idx):
        raw_tooth, raw_tooth_norm,  final_centers, final_pca, process_trans, process_rot, center, pca, patient_id, step_mask = batch
        start_center = center + process_trans[:,0,:,:]
        start_pca = process_rot[:,0,:,:]
        input_center, input_pca, tooth_embedding, trans_step, rot_step, logprob, ref_logprob, value = self.generate_episode(batch, validate=True)
        rewards = self.compute_rule_based_rewards(input_center, input_pca, process_trans, process_rot, center)
        gt_center, gt_pca = self.get_step_trans(start_center, start_pca, process_trans[:,1:,:,:], process_rot[:,1:,:,:])

        ME_trans = get_ME_trans(input_center, gt_center)
        ME_rot = get_ME_rot(input_pca, gt_pca)

        self.log("reward", torch.mean(rewards), on_epoch=True, prog_bar=True, sync_dist=True)
        self.log("val_trans", ME_trans, on_epoch=True, prog_bar=True,  sync_dist=True)
        self.log("val_rot", ME_rot, on_epoch=True, prog_bar=True,  sync_dist=True)
        
    def close_to_target(self, center, target_center, pca, target_pca, trans_threshold=1.0, pca_threshold=0.05):
        center_gap = torch.abs(center - target_center)
        pca_gap = torch.abs(pca - target_pca)
        return torch.all(center_gap < trans_threshold) and torch.all(pca_gap < pca_threshold)
    
    def test_step(self, batch, batch_idx):
        # 不需要划分步长进行训练了，一是当划分步长进行训练时存在严重的信息损失，二是划分步长训练出的模型在推理时难以对齐，大小步长预测出的结果很难精准的对齐
        # 目前的计算资源足够做50步以上的细粒度训练。但是训练出的模型在进行自回归推理时最后的表现不如训练时的准确，因为训练时只进行了下一步的预测，但是推理时
        # 自回归的预测了长度为N的步长，误差会逐步的累积
        # 有没有可能在训练时不只预测下一步，而是去预测后m步？这样在推理时应该能够减少误差的累积
        raw_tooth, raw_tooth_norm,  final_centers, final_pca, process_trans, process_rot, center, pca, patient_id, step_mask = batch
        # final_done_pca = torch.concatenate((final_pca[:,:,0,:], final_pca[:,:,1,:]), dim=-1)

        start_center = center + process_trans[:,0,:,:]
        start_pca = process_rot[:,0,:,:]
        # initial input state
        input_center = (center + process_trans[:,0,:,:]).unsqueeze(1)
        input_pca = process_rot[:,0,:,:].unsqueeze(1)
        B, T, C, N = raw_tooth_norm.shape
        steps = process_rot.shape[1] - 1
        raw_tooth_norm = raw_tooth_norm.view(-1, C, N)
        
        for _ in range(steps):
            start_state = self.get_input_state(input_center, input_pca)
            final_state = self.get_final_state(final_centers, final_pca, start_state.shape[1])
            concat_state = torch.concatenate((start_state, final_state), dim=-1)
            tooth_embedding = self.model(concat_state, raw_tooth_norm)
            pre_trans, pre_rot = self.predictor(raw_tooth, tooth_embedding, start_center, inference=True) #(B,T,3,N) (B*T, DIM)
            # pre_rot = quaternion_to_matrix(pre_rot)
            pred_trans = self.get_step_trans(start_center, start_pca, pre_trans, pre_rot)
            
            input_center = torch.concatenate((input_center, pred_trans[:,-1,:,:3].unsqueeze(1)), dim=1)
            # pred_pca = torch.stack((pred_trans[:,-1,:,3:6], pred_trans[:,-1,:,6:9], torch.zeros_like(pred_trans[:,-1,:,6:9])), dim=-2).unsqueeze(1)
            input_pca = torch.concatenate((input_pca, pred_trans[:,-1,:,3:].unsqueeze(1)), dim=1)
            done = self.close_to_target(input_center[:,-1,:,:], final_centers, input_pca[:,-1,:,:], final_pca)
            if done:
                break
            
        step_trans = self.get_step_trans(start_center, start_pca, process_trans[:,1:,:,:], process_rot[:,1:,:,:])
        ME_trans_last = get_ME_trans(pred_trans[:,-1,:,:3].contiguous(), step_trans[:,-1,:,:3].contiguous())
        ME_rot_last = get_ME_rot(pred_trans[:,-1,:,3:].contiguous(), step_trans[:,-1,:,3:].contiguous())
        ME_trans = get_ME_trans(pred_trans[:,:,:,:3].contiguous(), step_trans[:,:,:,:3].contiguous())
        ME_rot = get_ME_rot(pred_trans[:,:,:,3:].contiguous(), step_trans[:,:,:,3:].contiguous())        
        
        # save pred result and ground truth
        plan_path = self.args.plan_path
        pred_plan_save_path = os.path.join(self.args.result_path, "Pred_plan_N_16_scale")
        gt_plan_save_path = os.path.join(self.args.result_path, "gt_plan_N_16_scale")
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
    
    # def configure_optimizers(self):
    #     optimizer_ppo = optim.AdamW([{'params': self.predictor.parameters(), 'initial_lr': self.args.actor_lr},\
    #         {'params': self.val_head.parameters(), 'initial_lr': self.args.critic_lr}], lr=self.args.actor_lr, weight_decay=self.args.weight_decay)
    #     scheduler_ppo = optim.lr_scheduler.ExponentialLR(optimizer_ppo, gamma=self.args.gamma)

    #     return [optimizer_ppo], [scheduler_ppo]


    def configure_optimizers(self):
        optimizer_actor = optim.AdamW(self.predictor.parameters(), lr=self.args.actor_lr, weight_decay=self.args.weight_decay)
        scheduler_actor = optim.lr_scheduler.ExponentialLR(optimizer_actor, gamma=self.args.gamma)
        optimizer_critic = optim.AdamW(self.val_head.parameters(), lr=self.args.critic_lr, weight_decay=self.args.weight_decay)
        scheduler_critic = optim.lr_scheduler.ExponentialLR(optimizer=optimizer_critic, gamma=self.args.gamma)

        return [optimizer_actor, optimizer_critic], [scheduler_actor, scheduler_critic]