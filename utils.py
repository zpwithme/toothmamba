import os
import sys
import copy
import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import trimesh
from loader import adjustPlan
import glob
import shutil
import collections

from pytorch3d.transforms import *

class DirectionLoss(nn.Module):
    def __init__(self, mode='mean', eps=1e-5, mask=True):
        super().__init__()
        self.mode = mode
        self.eps = eps
        self.mask = mask
        
    def norm_dir(self, dir):
        return dir / (torch.norm(dir, dim=-1, keepdim=True) + self.eps)
    
    def compute_mask(self, dir):
        mask = torch.sum(torch.abs(dir), dim=-1) > self.eps
        return mask
        
    def forward(self, dir1, dir2):
        mask = torch.ones(size=dir1.shape[:-1]).to(dir1)
        if self.mask:
            mask = self.compute_mask(dir1).to(dir1)
        dir1 = self.norm_dir(dir1)
        dir2 = self.norm_dir(dir2)
        loss = (1.0 - torch.sum(dir1 * dir2, dim=-1)) * mask
        if self.mode == 'mean':
            return torch.sum(loss) / torch.sum(mask)
        elif self.mode == 'sum':
            return torch.sum(loss)
        elif self.mode == 'none':
            return loss
        else:
            raise ValueError(f"Unsupported reduction: {self.mode}")

def nll_loss(input, target, var):
    loss = 0.5 * (torch.log(var) + (input - target)**2 / var) + 0.5 * math.log(2 * math.pi)
    return loss

def knn(x, k):
    # 返回每个点的k个最近邻点的索引
    inner = -2*torch.matmul(x.transpose(2, 1), x)
    xx = torch.sum(x**2, dim=1, keepdim=True)
    pairwise_distance = -xx - inner - xx.transpose(2, 1)

    idx = pairwise_distance.topk(k=k, dim=-1)[1]   # (batch_size, num_points, k)
    return idx


def get_graph_feature(x, k: int = 20, idx=None):
    # x: (batch_size, num_dims, num_points)
    batch_size = x.size(0)
    num_points = x.size(2)
    x = x.view(batch_size, -1, num_points)
    if idx is None:
        idx = knn(x, k=k)   # (batch_size, num_points, k)
    device = x.device

    idx_base = torch.arange(0, batch_size, device=device).view(-1, 1, 1)*num_points

    idx = idx + idx_base

    idx = idx.view(-1)

    _, num_dims, _ = x.size()

    x = x.transpose(2, 1).contiguous()   # (batch_size, num_points, num_dims)  -> (batch_size*num_points, num_dims) #   batch_size * num_points * k + range(0, batch_size*num_points)
    feature = x.view(batch_size*num_points, -1)[idx, :]
    feature = feature.view(batch_size, num_points, k, num_dims) 
    x = x.view(batch_size, num_points, 1, num_dims).repeat(1, 1, k, 1)
    
    feature = torch.cat((feature-x, x), dim=3).permute(0, 3, 1, 2).contiguous() # (batch_size, 2*num_dims, num_points, k)

    return feature

def save_pcd(points, save_file):
    with open(save_file, 'w') as pcd_file:
        for i in range(points.shape[-1]):
            pcd_file.write('v {0} {1} {2}\n'.format(points[0][i], points[1][i], points[2][i]))

def save_npy(data, save_file):
    data = data.detach().cpu().numpy()
    np.save(save_file, data)

def nearest_point_distance(x, y):

    # x and y are the input point clouds, shape: (batch_size, num_features, num_points)
    inner = -2*torch.matmul(x.transpose(2, 1), y)
    xx = torch.sum(x**2, dim=1, keepdim=True).transpose(2, 1)
    yy = torch.sum(y**2, dim=1, keepdim=True)
    pairwise_distance = xx + inner + yy

    min_distance = pairwise_distance.min(dim=-1)[0]
    min_distance = min_distance.clamp(min=0)
    sum_distance = torch.sum(torch.sqrt(min_distance), dim=-1)

    return sum_distance

def nearest_all_point_distance(x, y):
    B, T, N, C = x.shape
    x = x.permute(0,3,1,2).contiguous().view(B, C, T*N)
    y = y.permute(0,3,1,2).contiguous().view(B, C, T*N)
    # x and y are the input point clouds, shape: (batch_size, num_features, num_points)
    inner = -2*torch.matmul(x.transpose(2, 1), y)
    xx = torch.sum(x**2, dim=1, keepdim=True).transpose(2, 1)
    yy = torch.sum(y**2, dim=1, keepdim=True)
    pairwise_distance = xx + inner + yy

    min_distance = pairwise_distance.min(dim=-1)[0]
    min_distance = min_distance.clamp(min=0)
    sum_distance = torch.sum(torch.sqrt(min_distance), dim=-1)
    result = torch.nonzero(torch.isnan(sum_distance) == True)
    if result.shape[0] > 0:
        print('error')

    return sum_distance

def get_bidirection_ME_trans(pred_forward_trans, pred_backward_trans, target_forward_trans, target_backward_trans, eval_step=False):
    if eval_step:
        steps = pred_forward_trans.shape[1]
        pred_forward_trans = pred_forward_trans.transpose(0, 1).contiguous().view(steps, -1, 3)
        pred_backward_trans = pred_backward_trans.transpose(0, 1).contiguous().view(steps, -1, 3)
        target_forward_trans = target_forward_trans.transpose(0, 1).contiguous().view(steps, -1, 3)
        target_backward_trans = target_backward_trans.transpose(0, 1).contiguous().view(steps, -1, 3)
        forward_loss = torch.mean(torch.sqrt(torch.sum(torch.square(pred_forward_trans[:steps//2] - target_forward_trans[:steps//2]), dim=-1)), dim=-1)
        backward_loss = torch.mean(torch.sqrt(torch.sum(torch.square(pred_backward_trans[steps//2:] - target_backward_trans[steps//2:]), dim=-1)), dim=-1)
        loss = torch.cat((forward_loss, backward_loss), dim=0)
    else:
        steps = pred_forward_trans.shape[1]
        pred_forward_trans = pred_forward_trans.transpose(0, 1).contiguous().view(steps, -1, 3)
        pred_backward_trans = pred_backward_trans.transpose(0, 1).contiguous().view(steps, -1, 3)
        target_forward_trans = target_forward_trans.transpose(0, 1).contiguous().view(steps, -1, 3)
        target_backward_trans = target_backward_trans.transpose(0, 1).contiguous().view(steps, -1, 3)
        forward_loss = torch.mean(torch.sqrt(torch.sum(torch.square(pred_forward_trans[:steps//2] - target_forward_trans[:steps//2]), dim=-1)))
        backward_loss = torch.mean(torch.sqrt(torch.sum(torch.square(pred_backward_trans[steps//2:] - target_backward_trans[steps//2:]), dim=-1)))
        loss = (forward_loss + backward_loss) / 2
    return loss

def get_bidirection_ME_rot(pred_forward_rot, pred_backward_rot, target_forward_rot, target_backward_rot, eval_step=False):
    steps = pred_forward_rot.shape[1]
    if eval_step:
        pred_forward_rot = pred_forward_rot.transpose(0, 1).contiguous().view(steps, -1, 3)
        pred_backward_rot = pred_backward_rot.transpose(0, 1).contiguous().view(steps, -1, 3)
        target_forward_rot = target_forward_rot.transpose(0, 1).contiguous().view(steps, -1, 3)
        target_backward_rot = target_backward_rot.transpose(0, 1).contiguous().view(steps, -1, 3)
        forward_loss = torch.mean(torch.sqrt(torch.sum(torch.square(pred_forward_rot[:steps//2] - target_forward_rot[:steps//2]), dim=-1)), dim=-1)
        backward_loss = torch.mean(torch.sqrt(torch.sum(torch.square(pred_backward_rot[steps//2:] - target_backward_rot[steps//2:]), dim=-1)), dim=-1)
        loss = torch.cat((forward_loss, backward_loss), dim=0)
    else:
        pred_forward_rot = pred_forward_rot.transpose(0, 1).contiguous().view(steps, -1, 3)
        pred_backward_rot = pred_backward_rot.transpose(0, 1).contiguous().view(steps, -1, 3)
        target_forward_rot = target_forward_rot.transpose(0, 1).contiguous().view(steps, -1, 3)
        target_backward_rot = target_backward_rot.transpose(0, 1).contiguous().view(steps, -1, 3)
        forward_loss = torch.mean(torch.sqrt(torch.sum(torch.square(pred_forward_rot[:steps//2] - target_forward_rot[:steps//2]), dim=-1)))
        backward_loss = torch.mean(torch.sqrt(torch.sum(torch.square(pred_backward_rot[steps//2:] - target_backward_rot[steps//2:]), dim=-1)))
        loss = (forward_loss + backward_loss) / 2
    return loss

def get_ME_trans(pred_trans, target_trans, step_mask=None, eval_step=False):
    # pred_trans, target_trans : (batch_size, tooth_num, 3)
    if step_mask is not None:
        pred_trans = pred_trans * step_mask
        target_trans = target_trans * step_mask
        pred_trans = pred_trans.view(-1, 3)
        target_trans = target_trans.view(-1, 3)
        loss = torch.sum(torch.sqrt(torch.sum(torch.square(pred_trans - target_trans), dim=1))) / torch.sum(step_mask).float()
    elif eval_step:
        steps = pred_trans.shape[0]
        pred_trans = pred_trans.transpose(0, 1).contiguous().view(steps, -1, 3)
        target_trans = target_trans.transpose(0, 1).contiguous().view(steps, -1, 3)
        loss = torch.mean(torch.sqrt(torch.sum(torch.square(pred_trans - target_trans), dim=-1)), dim=-1)
    else:
        pred_trans = pred_trans.view(-1, 3)
        target_trans = target_trans.view(-1, 3)
        loss = torch.mean(torch.sqrt(torch.sum(torch.square(pred_trans - target_trans), dim=1)))

    return loss

def get_ME_rot(pred_rot, target_rot, step_mask=None):
    # 论文里没写这个ME_rot是怎么算的，单纯的旋转角误差因为旋转轴不一样也没有意义，这里取xyz轴上旋转角度的平均误差
    # pred_rot, target_rot : (batch_size, tooth_num, 4)
    pred_rot = quaternion_to_axis_angle(pred_rot)
    target_rot = quaternion_to_axis_angle(target_rot)
    if step_mask is not None:
        pred_rot = pred_rot * step_mask
        target_rot = target_rot * step_mask
        pred_rot = pred_rot.view(-1, 3)
        target_rot = target_rot.view(-1, 3)
        loss = torch.sum(torch.sqrt(torch.sum(torch.square(pred_rot - target_rot), dim=1))) / torch.sum(step_mask).float()
    else:
        pred_rot = pred_rot.view(-1, 3)
        target_rot = target_rot.view(-1, 3)
        loss = torch.mean(torch.sqrt(torch.sum(torch.square(pred_rot - target_rot), dim=1)))

    return loss

def get_PCT(pred_points, target_points):
    # pred_poings, target_points : (batch_size, tooth_num * sample_num, 3)
    # pred_points = pred_points.view(-1, 3)
    # target_points = target_points.view(-1, 3)
    loss = torch.mean(torch.sqrt(torch.sum(torch.square(pred_points - target_points), dim=-1)), dim=1)

    return loss

def cal_pct_auc(pct_list, max_threshold = 5):
    totalData = len(pct_list)
    pct = np.array(pct_list.sort())
    indice = np.where(pct > max_threshold)[0]
    pct = np.delete(pct, indice)
    numData = len(pct_list)
    accuracy = (np.arange(numData) + 1) / totalData
    accuracy = np.append(accuracy, accuracy[-1])
    pct = np.append(pct, max_threshold)
    shift_pct = np.roll(pct, 1)
    shift_pct[0] = 0
    auc = np.sum((pct - shift_pct) * accuracy)

    return auc

def apply_transform(point_cloud, trans, rot, center):
    B, T, N, _ = point_cloud.shape
    steps = trans.shape[1]
    point_cloud = point_cloud.unsqueeze(1).expand(-1, steps, -1, -1, -1)
    center = center.unsqueeze(1).expand(-1, steps, -1, -1).unsqueeze(-2).expand(-1,-1,-1,N,-1)

    trans  = trans.unsqueeze(-2).expand(-1,-1,-1,N,-1)
    
    rot = quaternion_to_matrix(rot)
    
    point_cloud = point_cloud - center

    point_cloud = torch.einsum('bstnk,bstkj->bstnj', point_cloud, rot)
    point_cloud = point_cloud + trans + center
    return point_cloud

def get_scale_and_center(points):
    center = trimesh.PointCloud(points).centroid
    scale = np.max(np.sqrt(np.sum(np.square(points - center), axis=1)))
    return scale, center

def get_result(plan_dir, result_dir, trans, rotate):
    if not os.path.exists(result_dir):
        os.mkdir(result_dir)
    angle_rotate = matrix_to_axis_angle(rotate)
    trans = trans.detach().cpu().numpy()
    rotate = rotate.detach().cpu().numpy()
    angle_rotate = angle_rotate.detach().cpu().numpy()
    np.save(os.path.join(result_dir, 'trans.npy'), trans)
    np.save(os.path.join(result_dir, 'rotate.npy'), rotate)
    np.save(os.path.join(result_dir, 'angle_rotate.npy'), angle_rotate)
    att = glob.glob(os.path.join(plan_dir, '*.att'))[0]
    plan = glob.glob(os.path.join(plan_dir, '*.plan3'))[0]
    bin = glob.glob(os.path.join(plan_dir, '*.bin'))[0]
    dst_att = os.path.join(result_dir, os.path.basename(att))
    dst_bin = os.path.join(result_dir, os.path.basename(bin))
    shutil.copy(bin, dst_bin)
    shutil.copy(att, dst_att)
    dst_plan = os.path.join(result_dir, os.path.basename(plan))
    adjustPlan(plan, dst_plan, trans, rotate)
    
def save_result(plan, result_dir, trans, rotate):
    trans = trans.detach().cpu().numpy()
    rotate = rotate.detach().cpu().numpy()
    adjustPlan(plan, result_dir, trans, rotate)
    
def whiten(values, shift_mean=True):
    """Whiten values."""
    mean, var = torch.mean(values), torch.var(values)
    whitened = (values - mean) * torch.rsqrt(var + 1e-8)
    if not shift_mean:
        whitened += mean
    return whitened 

def clip_by_value(x, tensor_min, tensor_max):
    """
    Tensor extenstion to torch.clamp
    https://github.com/pytorch/pytorch/issues/2793#issuecomment-428784713
    """
    clipped = torch.max(torch.min(x, tensor_max), tensor_min)
    return clipped

def flatten_dict(nested, sep='/'):
    """Flatten dictionary and concatenate nested keys with separator."""
    def rec(nest, prefix, into):
        for k, v in nest.items():
            if sep in k:
                raise ValueError(f"separator '{sep}' not allowed to be in key '{k}'")
            if isinstance(v, collections.Mapping):
                rec(v, prefix + k + sep, into)
            else:
                into[prefix + k] = v
    flat = {}
    rec(nested, '', flat)
    return flat

def transform_points(points: np.ndarray, center: np.ndarray, pca: np.ndarray, pca_columns: bool = False) -> np.ndarray:
    """Transform global points into a local frame.

    Args:
        points: (N, 3) points in global coordinates.
        center: (3,) translation from local origin to global origin.
        pca: (3, 3) local frame axes expressed in global coords.
        pca_columns: If True, interprets `pca` as columns = axes; otherwise as rows.

    Returns:
        points_local: (N, 3) points in local coordinate frame.
    """
    if points.ndim != 2 or points.shape[1] != 3:
        raise ValueError(f"points must be (N,3), got {points.shape}")
    if center.shape != (3,):
        raise ValueError(f"center must be shape (3,), got {center.shape}")
    if pca.shape != (3, 3):
        raise ValueError(f"pca must be shape (3,3), got {pca.shape}")

    # Translate into local-origin-centered coordinates:
    pts = points - center.reshape(1, 3)
    if pca_columns:
        # If PCA axes are stored as columns (each column is an axis in global coords)
        # then we project by multiplying by pca.T (equivalent to R^T if R= pca)
        return pts @ pca
    # Default: PCA components are stored as rows (sklearn PCA.components_ style)
    return pts @ pca.T

def trans_point(point, trans, rot):
    rot = quaternion_to_matrix(rot)
    new_point = torch.matmul(point.unsqueeze(-2), rot) + trans.unsqueeze(-2)
    return new_point[:,:,0,:]

def compute_near_far_points_from_raw(far_points, near_points, centers, pcas, trans=None, rot=None):
    pcas = quaternion_to_matrix(pcas)

    if centers.dim() != 3 or centers.shape[-1] != 3:
        raise ValueError(f"centers must be (B,T,3), got {tuple(centers.shape)}")

    if pcas.dim() != 4 or pcas.shape[-2:] != (3, 3):
        raise ValueError(f"pcas must be (B,T,3,3), got {tuple(pcas.shape)}")

    far_global = far_points.float()
    near_global = near_points.float()
    centers = centers.float()
    pcas = pcas.float()

    far_delta = (far_global - centers).unsqueeze(2)  # (B, T, 1, 3)
    near_delta = (near_global - centers).unsqueeze(2)

    # far_local = torch.matmul(far_delta, pcas.transpose(-1, -2))  # (B, T, 1, 3)
    # near_local = torch.matmul(near_delta, pcas.transpose(-1, -2)) # (B, T, 1, 3)
    # local = torch.einsum("btnc,btij->btni", delta, pcas)  # (B, T, 3)
    
    if trans is not None and rot is not None:
        near_global = trans_point(near_delta[:,:,0,:], trans, rot) + centers
        far_global = trans_point(far_delta[:,:,0,:], trans, rot) + centers

    return near_global, far_global

def compute_neighbor_tooth_distance_loss(far_points_tensor, near_points_tensor, centers, pcas, trans=None, rot=None, reduction: str = 'mean'):
    near_global, far_global = compute_near_far_points_from_raw(far_points_tensor, near_points_tensor, centers, pcas, trans, rot)
    B, T, _ = near_global.shape

    # Build adjacency list for teeth in each arch.
    neighbor_pairs = []
    for t in range(T):
        if 0 <= t <= 13:
            if t + 1 <= 13:
                neighbor_pairs.append((t, t + 1))
        else:
            if t + 1 < T:
                neighbor_pairs.append((t, t + 1))

    # Accumulate distances and counts per tooth.
    dists = torch.zeros((B, T), device=near_global.device)
    counts = torch.zeros((B, T), device=near_global.device)

    for t, n in neighbor_pairs:
        p_t = torch.stack([near_global[:, t, :-1], far_global[:, t, :-1]], dim=1)  # (B, 2, 2)
        p_n = torch.stack([near_global[:, n, :-1], far_global[:, n, :-1]], dim=1)  # (B, 2, 2)
        mask = ~torch.logical_or(torch.sum(near_global[:, t], dim=-1) == torch.sum(far_global[:, t], dim=-1), torch.sum(near_global[:, n], dim=-1) == torch.sum(far_global[:, n], dim=-1))
        diff = p_t.unsqueeze(2) - p_n.unsqueeze(1)  # (B, 2, 2, 3)
        dist = torch.norm(diff, dim=-1)  # (B, 2, 2)
        min_dist = dist.view(B, -1).min(dim=1)[0] * mask  # (B,)

        dists[:, t] += min_dist
        dists[:, n] += min_dist
        counts[:, t] += 1
        counts[:, n] += 1

    counts = torch.clamp(counts, min=1.0)
    per_tooth = dists / counts

    if reduction == 'mean':
        return per_tooth.mean()
    return per_tooth


def get_adjacent_tooth_pairs(num_teeth: int, arch_size: int = 14):
    pairs = []
    first_arch_end = min(arch_size, num_teeth)
    for tooth_idx in range(max(0, first_arch_end - 1)):
        pairs.append((tooth_idx, tooth_idx + 1))
    for tooth_idx in range(arch_size, max(arch_size, num_teeth - 1)):
        pairs.append((tooth_idx, tooth_idx + 1))
    return pairs


def _to_tooth_points_btn3(raw_tooth):
    if raw_tooth.dim() != 4:
        raise ValueError(f"raw_tooth must be 4D, got {tuple(raw_tooth.shape)}")
    if raw_tooth.shape[-1] == 3:
        return raw_tooth
    if raw_tooth.shape[-2] == 3:
        return raw_tooth.transpose(-1, -2).contiguous()
    raise ValueError(f"raw_tooth must be (B,T,N,3) or (B,T,3,N), got {tuple(raw_tooth.shape)}")


def _sample_point_indices(num_points: int, sample_count: int, device):
    sample_count = min(num_points, max(1, int(sample_count)))
    if sample_count == num_points:
        return torch.arange(num_points, device=device)
    return torch.linspace(0, num_points - 1, steps=sample_count, device=device).round().long()


def transform_to_predicted_tooth_points(raw_tooth, centers, trans, rot):
    points = _to_tooth_points_btn3(raw_tooth).to(dtype=trans.dtype, device=trans.device)
    centers = centers.to(dtype=trans.dtype, device=trans.device)
    rot_matrix = quaternion_to_matrix(rot)
    local_points = points - centers.unsqueeze(2)
    return torch.matmul(local_points, rot_matrix) + centers.unsqueeze(2) + trans.unsqueeze(2)


def compute_online_sdf_collision_loss(raw_tooth, centers, trans, rot, margin: float = 0.2,
                                      query_points: int = 64, obstacle_points: int = 128,
                                      neighbor_pairs=None, reduction: str = 'mean',
                                      return_details: bool = False):
    """Online surface-sampled SDF collision loss for predicted final tooth poses.

    The training batch only contains sampled tooth surfaces, not watertight mesh faces, so this
    computes a differentiable online SDF proxy from the currently predicted point clouds. For each
    adjacent tooth pair, each sampled surface point queries the nearest sampled surface point on the
    neighbor tooth, and distances below ``margin`` are penalized.
    """
    pred_points = transform_to_predicted_tooth_points(raw_tooth, centers, trans, rot)
    B, T, N, _ = pred_points.shape
    if neighbor_pairs is None:
        neighbor_pairs = get_adjacent_tooth_pairs(T)
    if len(neighbor_pairs) == 0:
        zero = pred_points.sum() * 0.0
        return (zero, {"pair_sdf": None, "valid_pairs": None}) if return_details else zero

    device = pred_points.device
    pair_index = torch.tensor(neighbor_pairs, dtype=torch.long, device=device)
    src_idx = pair_index[:, 0]
    dst_idx = pair_index[:, 1]
    query_idx = _sample_point_indices(N, query_points, device)
    obstacle_idx = _sample_point_indices(N, obstacle_points, device)

    query_src = pred_points[:, src_idx][:, :, query_idx]
    query_dst = pred_points[:, dst_idx][:, :, query_idx]
    obstacle_src = pred_points[:, src_idx][:, :, obstacle_idx]
    obstacle_dst = pred_points[:, dst_idx][:, :, obstacle_idx]

    pair_count = pair_index.shape[0]
    src_to_dst = torch.cdist(query_src.reshape(B * pair_count, -1, 3),
                             obstacle_dst.reshape(B * pair_count, -1, 3))
    dst_to_src = torch.cdist(query_dst.reshape(B * pair_count, -1, 3),
                             obstacle_src.reshape(B * pair_count, -1, 3))
    sdf_src = src_to_dst.min(dim=-1).values.reshape(B, pair_count, -1)
    sdf_dst = dst_to_src.min(dim=-1).values.reshape(B, pair_count, -1)

    src_penalty = torch.square(F.relu(float(margin) - sdf_src)).mean(dim=-1)
    dst_penalty = torch.square(F.relu(float(margin) - sdf_dst)).mean(dim=-1)
    pair_loss = 0.5 * (src_penalty + dst_penalty)

    tooth_valid = torch.sum(torch.abs(_to_tooth_points_btn3(raw_tooth).to(device=device)), dim=(-1, -2)) > 1e-6
    valid_pairs = tooth_valid[:, src_idx] & tooth_valid[:, dst_idx]
    pair_loss = pair_loss * valid_pairs.to(dtype=pair_loss.dtype)

    if reduction == 'none':
        loss = pair_loss
    else:
        valid_count = valid_pairs.to(dtype=pair_loss.dtype).sum().clamp(min=1.0)
        loss = pair_loss.sum() / valid_count
        if not valid_pairs.any():
            loss = pred_points.sum() * 0.0

    if return_details:
        details = {
            "pair_sdf": torch.cat((sdf_src, sdf_dst), dim=-1),
            "valid_pairs": valid_pairs,
            "pred_points": pred_points,
        }
        return loss, details
    return loss
    