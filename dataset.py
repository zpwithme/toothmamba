import torch
import glob
import os
import pandas as pd
import numpy as np
import trimesh
import random
from trimesh.collision import CollisionManager
from torch.utils.data import Dataset, DataLoader
from torch import nn
from typing import Optional, Callable
import json
from utils import get_scale_and_center, save_pcd
import pytorch_lightning as pl
import re
from pytorch3d.transforms import *

class DataAugmentation(nn.Module):
    def __init__(self):
        super(DataAugmentation, self).__init__()

    def random_rotate_axis(self):
        phi = random.uniform(0, 2 * np.pi)
        costheta = random.uniform(-1, 1)
        sintheta = np.sqrt(1 - costheta**2)
        x = sintheta * np.cos(phi)
        y = sintheta * np.sin(phi)
        z = costheta
        return np.array([x, y, z])
    
    def random_trans(self):
        threshold = 5
        x = random.uniform(-threshold, threshold)
        y = random.uniform(-threshold, threshold)
        z = random.uniform(-threshold, threshold)
        return np.array([x, y, z])
    
    def get_info_from_file(self, file_path):
        obj_pattern = re.compile(r'^obj (.+)$')
        axis_pattern = re.compile(r'^axis ([\d\.-]+) ([\d\.-]+) ([\d\.-]+)$')
        angle_pattern = re.compile(r'^angle ([\d\.-]+)$')
        translate_pattern = re.compile(r'^translate ([\d\.-]+) ([\d\.-]+) ([\d\.-]+)$')
        colLoss_pattern = re.compile(r'^colLoss \[(.+)\]$')

        objs = []
        axes = []
        angles = []
        translates = []
        colLoss = []
        objs_list = []
        axes_list = []
        angles_list = []
        translates_list = []

        with open(file_path, 'r') as f:
            for line in f:
                line = line.strip()
                
                obj_match = obj_pattern.match(line)
                if obj_match:
                    objs.append(obj_match.group(1))
                    continue

                axis_match = axis_pattern.match(line)
                if axis_match:
                    axes.append([float(axis_match.group(1)), float(axis_match.group(2)), float(axis_match.group(3))])
                    continue

                angle_match = angle_pattern.match(line)
                if angle_match:
                    angles.append(float(angle_match.group(1)))
                    continue

                translate_match = translate_pattern.match(line)
                if translate_match:
                    translates.append([float(translate_match.group(1)), float(translate_match.group(2)), float(translate_match.group(3))])
                    continue

                colLoss_match = colLoss_pattern.match(line)
                if colLoss_match:
                    objs_list.append(objs)
                    axes_list.append(axes)
                    angles_list.append(angles)
                    translates_list.append(translates)
                    colLoss.append(list(map(float, colLoss_match.group(1).split(','))))
                    objs = []
                    axes = []
                    angles = []
                    translates = []
                    continue

        return objs_list, axes_list, angles_list, translates_list, colLoss
    
    def calculate_index_lowjaw(self, name):
        num = int(name[-1])
        index = -1
        if name[0] == 'L' and name[1] == 'L':
            index = 22 - num
        if name[0] == 'L' and name[1] == 'R':
            index = num + 21
        if name[0] == 'U' and name[1] == 'L':
            index = 8 - num
        if name[0] == 'U' and name[1] == 'R':
            index = num + 7
        
        return index
    
    def get_Col_loss(self, mesh1, mesh2):
        points_in_mesh2 = mesh2.contains(mesh1.vertices)
        points_in_mesh1 = mesh1.contains(mesh2.vertices)
        count1 = points_in_mesh2.sum()
        count2 = points_in_mesh1.sum()
        return count1, count2

    @torch.no_grad()
    def forward(self, objList, center, points, raw_points, file_path):
        objs_list, axes_list, angles_list, translates_list, colLoss_list = self.get_info_from_file(file_path)
        total_num = len(colLoss_list)
        sample_num = random.randint(0, total_num - 1)
        objs = objs_list[sample_num]
        axes = axes_list[sample_num]
        angles = angles_list[sample_num]
        translates = translates_list[sample_num]
        colLoss = colLoss_list[sample_num]
        while not (len(translates) == len(objs) == len(axes) == len(angles)):
            sample_num = random.randint(0, total_num - 1)
            objs = objs_list[sample_num]
            axes = axes_list[sample_num]
            angles = angles_list[sample_num]
            translates = translates_list[sample_num]
            colLoss = colLoss_list[sample_num]
        for i in range(len(objs)):
            objFile = objs[i]
            name = objFile.split('/')[-1].split('_')[0]
            idx = self.calculate_index_lowjaw(name) - 1
            rotation_matrix = trimesh.transformations.rotation_matrix(angles[i], axes[i])
            points_trans = Transform3d(matrix=torch.tensor(rotation_matrix, dtype=torch.float32))
            points_trans.transform_points(points[idx])
            raw_points_trans = Transform3d().compose(Translate(torch.tensor(-center[idx]).unsqueeze(0)),
                                                    Rotate(torch.tensor(rotation_matrix[0:3, 0:3], dtype=torch.float32).unsqueeze(0)),
                                                    Translate(torch.tensor(center[idx]).unsqueeze(0)),
                                                    Translate(torch.tensor(translates[i]).unsqueeze(0)))
            # x = raw_points_trans.get_matrix()
            if torch.sum(raw_points[idx]) != 0:
                raw_points[idx] = raw_points_trans.transform_points(raw_points[idx])
            center[idx] = center[idx] + translates[i]

        colLoss = torch.LongTensor(colLoss)
        return colLoss, center, points, raw_points

class ProcessTeethDataset(Dataset):
    def __init__(self, df: pd.DataFrame, sample_num: int = 512, transform: Optional[Callable] = None, step_N: int = 64, test_set: bool = False):
        super(ProcessTeethDataset, self).__init__()
        self.df = df
        self.sample_num =  sample_num
        self.transform = transform
        self.N = step_N
        self.test = test_set
        self.large_scale = True

    def __len__(self):
        if self.large_scale:
            return len(self.df)
        else:
            return len(self.df) * self.N
    
    def __getitem__(self, index):
        # 小步长预测的训练需要处理index
        if not self.large_scale:
            idx = index // self.N
            sample_step = index % self.N
        else:
            idx = index
        data_path = self.df.values[idx][0]
        
        patient_id = data_path.split('/')[-1]
        jaw_path = glob.glob(os.path.join(data_path, '*start.npy'))[0]
        jaw_target_point_path = glob.glob(os.path.join(data_path, '*end.npy'))[0]
        jaw_center_path = glob.glob(os.path.join(data_path, '*center.npy'))[0]
        jaw_pca_path = glob.glob(os.path.join(data_path, '*pca.npy'))[0]
        process_trans_path = os.path.join(data_path, 'trans.npy')
        process_rot_path = os.path.join(data_path, 'rotate.npy')
        """
        # 使用重心normalize
        center_path = glob.glob(os.path.join(data_path, '*center.npy'))[0]
        centers = np.load(center_path, allow_pickle=True).item()
        """
        jaw_points = np.load(jaw_path, allow_pickle=True).item()
        jaw_target_point = np.load(jaw_target_point_path, allow_pickle=True).item()
        jaw_center = np.load(jaw_center_path, allow_pickle=True).item()
        jaw_pca = np.load(jaw_pca_path, allow_pickle=True).item()
        process_trans = np.load(process_trans_path, allow_pickle=True)
        process_pcas = np.load(process_rot_path, allow_pickle=True)
        
        points = np.zeros(shape=(28, 512, 3), dtype=np.float64)
        points_perm_index = np.zeros_like(points, dtype=np.float64)
        
        points_end = np.zeros_like(points, dtype=np.float64)
        final_points_end = np.zeros_like(points_end, dtype=np.float64)
        
        labels = list(jaw_points.keys())
        max_label = 28
        Centers = np.zeros((max_label, 3), dtype=np.float64)
        pca = np.eye(3)
        pca = np.repeat(pca[np.newaxis,:,:], repeats=max_label, axis=0)
        rotM = np.zeros((max_label, 3, 3), dtype=np.float64)
        tranV = np.zeros((max_label, 3), dtype=np.float64)
  
        for label in labels:
            if jaw_points[label].shape[0] != 512 or jaw_target_point[label].shape[0] != 512:
                continue
            points[label-1] = jaw_points[label]
            
            center = trimesh.PointCloud(jaw_points[label]).centroid
            
            points_per_tooth = jaw_points[label] - center
            scale = np.max(np.sqrt(np.sum(np.square(points_per_tooth), axis=1)))
            points_per_tooth = points_per_tooth / scale
            points_perm_index[label-1] = points_per_tooth
            
            final_points_end[label-1] = jaw_target_point[label]
            Centers[label-1] = jaw_center[label] 
            pca[label-1] = jaw_pca[label]

        # 随机选择开始位置
        final_steps = process_trans.shape[0]
        total_steps = process_trans.shape[0]
        self.N = total_steps
        # if total_steps < self.N + 1:
        #     last_trans = process_trans[-1,:,:]
        #     last_pca = process_pcas[-1,:,:,:]
        #     process_trans = np.pad(process_trans, ((0, self.N + 1 - total_steps), (0, 0), (0, 0)), mode='constant', constant_values=0)
        #     process_pcas = np.pad(process_pcas, ((0, self.N + 1 - total_steps), (0, 0), (0, 0), (0, 0)), mode='constant', constant_values=0)
        #     process_trans[total_steps:,:,:] = last_trans
        #     process_pcas[total_steps:,:,:,:] = last_pca
        #     total_steps = process_trans.shape[0]

        if self.test or self.large_scale:
            start_step = 0
            step_length = (total_steps - 1) // self.N
            step_length_num = (total_steps - 1) % self.N
            sample_idx = []
            cur_sample_idx = 0
            sample_idx.append(cur_sample_idx)
            for i in range(self.N):
                if i < step_length_num:
                    cur_sample_idx += (step_length + 1)
                else:
                    cur_sample_idx += step_length
                sample_idx.append(cur_sample_idx)
            sample_idx = np.array(sample_idx)
        else:
            step_length = (total_steps - 1) // self.N
            start_step = sample_step * step_length
            if total_steps - start_step - 1 < self.N:
                start_step = total_steps - 1 - self.N
            sample_idx = np.array(range(start_step, start_step + self.N + 1))
        
        start_trans = process_trans[start_step]
        start_rotate = np.einsum('tij,tjk->tik', process_pcas[start_step], pca.transpose(0, 2, 1))
        trans_step = process_trans[sample_idx]
        rotate_step = np.einsum('stij,stjk->stik', process_pcas[sample_idx], np.repeat(pca.transpose(0, 2, 1)[np.newaxis,:,:,:], repeats=self.N+1, axis=0))
        for i in range(max_label):
            if (i + 1) in labels:
                continue
            start_trans[i,:] = 0.0
            trans_step[:,i,:] = 0.0
            start_rotate[i,:,:] = np.diag([1.0, 1.0, 1.0])
            rotate_step[:,i,:,:] = np.repeat(np.diag([1.0, 1.0, 1.0])[np.newaxis,:,:], repeats=self.N + 1, axis=0)
        if start_step == 0:
            start_points = points
        else:
            start_points = points - Centers[:,np.newaxis,:]
            start_points = np.einsum('tnc,tck->tnk', start_points, start_rotate)
            start_points = start_points + Centers[:,np.newaxis,:] + start_trans[:,np.newaxis,:]
        # points_end = points - Centers[:,np.newaxis,:]
        # points_end = np.einsum('tnc,tck->tnk', points_end, rotate_step[-1])
        # points_end = points_end + Centers[:,np.newaxis,:] + trans_step[-1][:,np.newaxis,:]

        final_trans = process_trans[final_steps - 1]
        final_t = trans_step[-1]
        final_rotate = np.einsum('tij,tjk->tik', process_pcas[final_steps - 1], pca.transpose(0, 2, 1))
        final_centers = Centers + final_trans
        final_pca = np.einsum('tij,tjk->tik', final_rotate, pca)

        # Centers = Centers + start_trans
        # pca = np.einsum('tij,tjk->tik', pca, start_rotate)
        raw_points  = torch.from_numpy(start_points).float().transpose(-2, -1)
        raw_points_per_tooth  =  torch.from_numpy(points_perm_index).float().transpose(-2,-1)
        final_centers  = torch.from_numpy(final_centers).float()
        final_pca = torch.from_numpy(final_pca).float()
        target_rot_tensors  = torch.from_numpy(rotate_step).float()
        # target_rot_tensors = matrix_to_quaternion(target_rot_tensors)
        target_trans_tensors  = torch.from_numpy(trans_step).float()
        pca = torch.from_numpy(pca).float()
        center  = torch.from_numpy(Centers).float()
        target_rot_tensors = matrix_to_axis_angle(target_rot_tensors)

        trans_per_step = (target_trans_tensors[1:,:,:] - target_trans_tensors[:-1,:,:])
        rot_per_step = (target_rot_tensors[1:,:,:] - target_rot_tensors[:-1,:,:])

        # max_angle_rad = torch.max(torch.abs(target_rot_tensors)).item()
        final_pca = matrix_to_axis_angle(torch.tensor(final_rotate)).float()
        pca = torch.zeros_like(final_pca)
        
        step_mask = np.zeros(self.N + 1)
        step_mask[:final_steps] = 1
        step_mask = torch.from_numpy(step_mask).float()
        
        return raw_points, raw_points_per_tooth, final_centers, final_pca, \
    target_trans_tensors, target_rot_tensors, center, pca, patient_id, step_mask
    
class TargetTeethDataset(Dataset):
    def __init__(self, df: pd.DataFrame, point_set: dict, sample_num: int = 512, transform: Optional[Callable] = None, UseBone: bool = False):
        super(TargetTeethDataset, self).__init__()
        self.df = df
        self.point_set = point_set
        self.sample_num =  sample_num
        self.transform = transform
        self.UseBone = UseBone

    def __len__(self):
        return len(self.df)
    
    def __getitem__(self, index):
        data_path = self.df.values[index][0]
        patient_id = data_path.split('/')[-1]
        feature_points = self.point_set[patient_id]
        jaw_path = glob.glob(os.path.join(data_path, '*start.npy'))[0]
        jaw_target_point_path = glob.glob(os.path.join(data_path, '*end.npy'))[0]
        jaw_target_trans_path = glob.glob(os.path.join(data_path, '*trans.npy'))[0]
        jaw_target_rot_path = glob.glob(os.path.join(data_path, '*gdof.npy'))[0]
        jaw_center_path = glob.glob(os.path.join(data_path, '*center.npy'))[0]
        jaw_pca_path = glob.glob(os.path.join(data_path, '*pca.npy'))[0]

        if self.UseBone:
            boneL_path = glob.glob(os.path.join(data_path, '*BoneL.npy'))[0]
            boneU_path = glob.glob(os.path.join(data_path, '*BoneU.npy'))[0]
            boneL_points = np.load(boneL_path, allow_pickle=True)
            boneU_points = np.load(boneU_path, allow_pickle=True)
            boneL = torch.from_numpy(boneL_points).float().transpose(-2, -1)
            boneU = torch.from_numpy(boneU_points).float().transpose(-2, -1)
        
        """
        # 使用重心normalize
        center_path = glob.glob(os.path.join(data_path, '*center.npy'))[0]
        centers = np.load(center_path, allow_pickle=True).item()
        """
        jaw_points = np.load(jaw_path, allow_pickle=True).item()
        jaw_target_point = np.load(jaw_target_point_path, allow_pickle=True).item()
        jaw_target_trans = np.load(jaw_target_trans_path, allow_pickle=True).item()
        jaw_target_rot = np.load(jaw_target_rot_path, allow_pickle=True).item()
        jaw_center = np.load(jaw_center_path, allow_pickle=True).item()
        jaw_pca = np.load(jaw_pca_path, allow_pickle=True).item()
        
        points = np.zeros(shape=(28, 512, 3), dtype=np.float64)
        points_perm_index = np.zeros_like(points, dtype=np.float64)
        
        points_end = np.zeros_like(points, dtype=np.float64)
        
        labels = list(jaw_points.keys())
        max_label = 28
        rotM = np.zeros((max_label, 3, 3), dtype=np.float64)
        tranV = np.zeros((max_label, 3), dtype=np.float64)
        Centers = np.zeros((max_label, 3), dtype=np.float64)
        far_points = np.zeros((max_label, 3), dtype=np.float64)
        near_points = np.zeros((max_label, 3), dtype=np.float64)
        pca = np.eye(3)
        pca = np.repeat(pca[np.newaxis,:,:], repeats=max_label, axis=0)

        try:
            for label in labels:
                if jaw_points[label].shape[0] != 512 or jaw_target_point[label].shape[0] != 512:
                    continue
                points[label-1] = jaw_points[label]
                far_points[label-1] = feature_points[str(label)][0]
                near_points[label-1] = feature_points[str(label)][1]
                
                center = trimesh.PointCloud(jaw_points[label]).centroid
                
                points_per_tooth = jaw_points[label] - center
                scale = np.max(np.sqrt(np.sum(np.square(points_per_tooth), axis=1)))
                points_per_tooth = points_per_tooth / scale
                points_perm_index[label-1] = points_per_tooth
                
                points_end[label-1] = jaw_target_point[label]
                rotM[label-1] = jaw_target_rot[label]
                tranV[label-1] = jaw_target_trans[label]
                Centers[label-1] = jaw_center[label]
                pca[label-1] = jaw_pca[label]
        except:
            print(patient_id)

        raw_points  = torch.from_numpy(points).float()

        raw_points  = raw_points.transpose(-2,-1)
        raw_points_per_tooth  =  torch.from_numpy(points_perm_index).float().transpose(-2,-1)
        target_rot_tensors  = torch.from_numpy(rotM).float()
        target_rot_tensors = matrix_to_quaternion(target_rot_tensors)
        target_trans_tensors  = torch.from_numpy(tranV).float()
        center  = torch.from_numpy(Centers).float()
        pca = torch.from_numpy(pca).float()
        pca = matrix_to_quaternion(pca)
        far_points_tensor = torch.from_numpy(far_points).float()
        near_points_tensor = torch.from_numpy(near_points).float()
        
        if self.UseBone:
            return raw_points, raw_points_per_tooth, boneL, boneU, target_trans_tensors, target_rot_tensors, center, pca, patient_id, far_points_tensor, near_points_tensor
        else:
            return raw_points, raw_points_per_tooth, target_trans_tensors, target_rot_tensors, center, pca, patient_id, far_points_tensor, near_points_tensor


class TeethDataset(Dataset):
    def __init__(self, df: pd.DataFrame, sample_num: int = 512, num_teeth: int = 28, transform: Optional[Callable] = None):
        super(TeethDataset, self).__init__()
        self.df = df
        self.sample_num =  sample_num
        self.num_teeth = num_teeth
        self.transform = transform

    def __len__(self):
        return len(self.df) * self.num_teeth
    
    def __getitem__(self, index):
        jaw_index = index // self.num_teeth
        tooth_index = index % self.num_teeth + 1
        data_path = self.df.values[jaw_index][0]

        jaw_path = glob.glob(os.path.join(data_path, '*start.npy'))[0]
        """
        # 使用重心normalize
        center_path = glob.glob(os.path.join(data_path, '*center.npy'))[0]
        centers = np.load(center_path, allow_pickle=True).item()
        """
        jaw_points = np.load(jaw_path, allow_pickle=True).item()
        tooth_points = jaw_points[tooth_index]
        # 用点云的中心normalize
        center = trimesh.PointCloud(tooth_points).centroid
        tooth_points -= center
        scale = np.max(np.sqrt(np.sum(np.square(tooth_points), axis=1)))
        tooth_points = tooth_points / scale
        tooth_points = torch.from_numpy(tooth_points.T).float()

        if self.transform is not None:
            tooth_points = self.transform(tooth_points)
        
        
        return tooth_points
    
class SingleToothDataset(Dataset):
    def __init__(self, df: pd.DataFrame, tooth_index: int, sample_num: int = 512, num_teeth: int = 28, transform: Optional[Callable] = None):
        super(SingleToothDataset, self).__init__()

        self.df = df
        self.tooth_index = tooth_index
        self.sample_num = sample_num
        self.num_teeth = num_teeth
        self.transform = transform

    def __len__(self):
        return len(self.df)
    
    def __getitem__(self, idx):
        data_path = self.df.values[idx][0]
        jaw_path = glob.glob(os.path.join(data_path, '*start.npy'))[0]
        jaw_points = np.load(jaw_path, allow_pickle=True).item()
        tooth_points = jaw_points[self.tooth_index]
        center = trimesh.PointCloud(tooth_points).centroid
        tooth_points -= center
        scale = np.max(np.sqrt(np.sum(np.square(tooth_points), axis=1)))
        tooth_points /= scale
        tooth_points = torch.from_numpy(tooth_points.T).float()

        if self.transform is not None:
            tooth_points = self.transform(tooth_points)

        return tooth_points


class VAETeethDataset(pl.LightningDataModule):
    def __init__(self, args):
        super(VAETeethDataset, self).__init__()

        self.batch_size = args.batch_size
        self.num_workers = args.num_workers
        self.data_path = args.data_path
        self.use_bone = args.use_bone

        self.data_set = pd.read_csv(os.path.join(self.data_path, 'filter_data_set.csv'))
        json_path = os.path.join(self.data_path, 'points_parsed.json')
        with open(json_path, 'r', encoding='utf-8') as f:
            self.point_set = json.load(f)
        self.sample_num = args.num_points
        self.teeth_num = args.num_teeth
        self.model = args.model

        self.val_split_ratio = args.val_split_ratio
        self.test_split_ratio = args.test_split_ratio

        if os.path.exists(os.path.join(self.data_path, "train_val.csv")):
            self.train_val_df = pd.read_csv(os.path.join(self.data_path, "train_val.csv"))
        else:
            self.train_val_df = self.data_set.sample(frac=1 - self.test_split_ratio)
            self.train_val_df.to_csv(os.path.join(self.data_path, "train_val.csv"), index=False)

        if os.path.exists(os.path.join(self.data_path, "test.csv")):
            self.test_df = pd.read_csv(os.path.join(self.data_path, "test.csv"))
        else:
            self.test_df = self.data_set.drop(self.train_val_df.index)
            self.test_df.to_csv(os.path.join(self.data_path, "test.csv"), index=False)
        
        self.train_transform = None
        self.test_transform = None

    def setup(self, stage: Optional[str] = None):
        if stage == "fit" or stage is None:
            if os.path.exists(os.path.join(self.data_path, "train.csv")) and os.path.exists(os.path.join(self.data_path, "val.csv")):
                train_df = pd.read_csv(os.path.join(self.data_path, "train.csv"))
                val_df = pd.read_csv(os.path.join(self.data_path, "val.csv"))
            else:
                train_df = self.train_val_df.sample(frac=1-self.val_split_ratio)
                val_df = self.train_val_df.drop(train_df.index)
                train_df.to_csv(os.path.join(self.data_path,"train.csv"), index=False)
                val_df.to_csv(os.path.join(self.data_path,"val.csv"), index=False)

            if self.model == 'process_predictor':
                self.train_dataset = ProcessTeethDataset(train_df, self.sample_num, transform=self.train_transform)
                self.val_dataset = ProcessTeethDataset(val_df, self.sample_num, transform=self.train_transform)                
            else:
                self.train_dataset = TargetTeethDataset(train_df, self.point_set, self.sample_num, transform=self.train_transform, UseBone=self.use_bone)
                self.val_dataset = TargetTeethDataset(val_df, self.point_set, self.sample_num, transform=self.train_transform, UseBone=self.use_bone)    
        if stage == "test" or stage is None:
            if self.model == 'process_predictor':
                self.test_dataset = ProcessTeethDataset(self.test_df, self.sample_num, transform=self.test_transform) 
            else:                
                self.test_dataset = TargetTeethDataset(self.test_df, self.point_set, self.sample_num, transform=self.test_transform, UseBone=self.use_bone)

    def train_dataloader(self) -> DataLoader:
        return self._dataloader(self.train_dataset, train=True, val=True)

    def val_dataloader(self) -> DataLoader:
        return self._dataloader(self.val_dataset, train=False, val=True)

    def test_dataloader(self) -> DataLoader:
        return self._dataloader(self.test_dataset)

    def _dataloader(self, dataset, train: bool = False, val: bool = False) -> DataLoader:
        return DataLoader(dataset,
                        batch_size=self.batch_size,
                        shuffle=True if train and val else False,
                        num_workers=self.num_workers,
                        pin_memory=True,
                        drop_last=True if train and val else False,
                        )



if __name__ == "__main__":
    data_set = pd.read_csv(os.path.join('dataset_csv', '32_step_data_set.csv'))
    data = ProcessTeethDataset(data_set)
    for idx, (raw_points, raw_points_per_tooth, final_centers, final_pca, target_trans_tensors, target_rot_tensors, center, pca, patient_id, step_mask) in enumerate(data):
        continue

    """
    data = ALLTeethDataset(data_set)
    count_zero_slicesnum = []
    count_zero_slices_norms = []
    error_data = 0
    for idx,(raw_points, raw_points_per_tooth, gt_points, target_trans_tensors, target_rot_tensors, center,mask) in enumerate(data):
        print(mask)
        mask_trans = mask.unsqueeze(-1).unsqueeze(-1).expand(-1,512,3)
        
        gt_points_ = gt_points.transpose(-1, -2) * mask_trans
        assert torch.equal(gt_points_ , gt_points.transpose(-1, -2)), "zero value is not paired"
        
        all_points = raw_points.transpose(-1, -2).reshape(-1, 3)
        for i in range(raw_points.shape[0]):
            tooth_points = raw_points[i].transpose(0, 1)
            scale, center = get_scale_and_center(tooth_points.detach().numpy())
            if scale > 1e-5 and scale < 1:
                print(scale)
                error_data += 1
        scale, center = get_scale_and_center(all_points.detach().numpy())
        if scale < 30:
            print(scale)
            error_data += 1
    print(error_data)
    """

"""       all_zero_across_C = torch.all(raw_points == 0, dim=2, keepdim=False)
      
      
      zero_slices = torch.all(all_zero_across_C, dim=1, keepdim=False)
      
      count_zero_slices = torch.sum(zero_slices).item()
      if count_zero_slices != 0:
          count_zero_slicesnum.append(count_zero_slices)
          print("raw_points", raw_points[-5:,:,:]) """
#          print("raw_points_per_tooth", raw_points_per_tooth[-5:,:,:])
#          print("target_trans_tensors", target_trans_tensors[-5:,:])

      
      
"""       zero_slices_norm  = torch.all(target_trans_tensors, dim=1, keepdim=False)
      
      count_zero_slices_norm = torch.sum(zero_slices_norm).item()
      if count_zero_slices != 0:
          count_zero_slices_norms.append(count_zero_slices)   """  
#      print("raw_points", raw_points)
#      print("raw_points_per_tooth", raw_points_per_tooth)
#      print("Indices:", gt_points.shape)
#      print("target_points:", target_trans_tensors.shape)
#      print("trans:", target_rot_tensors.shape)
#      print("rot:", center.shape)
#      print("num", data.__len__())
#    print(count_zero_slicesnum)  
 #   print(count_zero_slices_norms)
    
