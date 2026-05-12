import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import numpy as np
import random
import time
from numba import cuda
from tqdm import tqdm
from loader import save_mesh, loadPlan, calEndPos, read_str, loadBin
import os
import glob
import shutil
from pytorch3d.transforms import *
import torch

def readXYZfile(filename, Separator):
    data = [[], [], []]
    f = open(filename, 'r')
    line = f.readline()
    num = 0
    while line:  # 按行读入点云
        if line[0] == '#' or line[0] == '\n':
            line = f.readline()
            continue
        flag, c, d, e = line.split(Separator)
        if flag == 'v':
            data[0].append(c)  # x坐标
            data[1].append(d)  # y坐标
            data[2].append(e)  # z坐标
            num = num + 1
        line = f.readline()
    f.close()

    #string型转float型
    x = [float(data[0]) for data[0] in data[0]]
    z = [float(data[1]) for data[1] in data[1]]
    y = [float(data[2]) for data[2] in data[2]]
    # print("读入点的个数为：{}个。".format(num))
    point = [x, y, z]
    return point

# step1
@cuda.jit
def getFarthestPointKernel(d_data, d_temp, ind, d_result, d_farthest_point, n):
    idx = cuda.blockDim.x * cuda.blockIdx.x + cuda.threadIdx.x
    stride = cuda.gridDim.x * cuda.blockDim.x
    i = idx

    if i < n:
        if i != ind:
            length = (d_data[0][ind] - d_data[0][i]) ** 2 + (d_data[1][ind] - d_data[1][i]) ** 2 + (d_data[2][ind] - d_data[2][i]) ** 2
            d_temp[i] = length
        cuda.syncthreads()
        cuda.atomic.max(d_result, 0, d_temp[i])

        if d_temp[i] == d_result[0]:
            d_farthest_point[0] = i
            d_temp[i] = -1.0
# step2
@cuda.jit
def getFarthestPointKernel2(d_data, d_temp, d_rest, d_select, d_step2_result, d_farthest_point, rest_lens, select_lens):
    idx = cuda.blockDim.x * cuda.blockIdx.x + cuda.threadIdx.x
    stride = cuda.gridDim.x * cuda.blockDim.x
    i = idx
    j = select_lens - 1

    if i < rest_lens:
        length = (d_data[0][d_rest[i]] - d_data[0][d_select[j]]) ** 2 + (d_data[1][d_rest[i]] - d_data[1][d_select[j]]) ** 2 + (d_data[2][d_rest[i]] - d_data[2][d_select[j]]) ** 2
        cuda.syncthreads()

        if length < d_temp[d_rest[i]]:
            d_temp[d_rest[i]] = length
        cuda.syncthreads()
        cuda.atomic.max(d_step2_result, 0, d_temp[d_rest[i]])

        if d_temp[d_rest[i]] == d_step2_result[0]:
            d_farthest_point[0] = d_rest[i]
            d_temp[d_rest[i]] = -1.0

# FarthestPointSampling
def farthestPointSampling(points, samples_num):
    select = []
    lens = len(points[0])
    rest = [num for num in range(0, lens)]
    max_dist = -1e10
    farthest_point = np.ones(1, dtype=np.int64)
    temp = np.zeros(lens, dtype=np.float64)
    result = np.zeros(1, dtype=np.float64)

    random.seed(1)
    ind = random.randint(0, lens)
    select.append(ind)
    rest.remove(ind)
    
    threadsperblock = 256
    blockspergrid = (lens + (threadsperblock - 1)) // threadsperblock
    d_data = cuda.to_device(points)
    d_temp = cuda.to_device(temp)
    d_result = cuda.to_device(result)
    d_farthest_point = cuda.to_device(farthest_point)
    getFarthestPointKernel[threadsperblock, blockspergrid](d_data, d_temp, ind, d_result, d_farthest_point, lens)
    cuda.synchronize()
    farthest_point = d_farthest_point.copy_to_host()

    select.append(farthest_point[0])
    rest.remove(farthest_point[0])

    while len(select) <  samples_num:
        
        rest_lens = len(rest)
        select_lens = len(select)
        step2_result = np.zeros(1, dtype=np.float64)
        threadsperblock = 256
        blockspergrid2 = (rest_lens + (threadsperblock - 1)) // threadsperblock
        d_rest = cuda.to_device(rest)
        d_select = cuda.to_device(select)
        d_step2_result = cuda.to_device(step2_result)

        getFarthestPointKernel2[threadsperblock, blockspergrid2](d_data, d_temp, d_rest, d_select, d_step2_result, d_farthest_point, rest_lens, select_lens)
        cuda.synchronize()
        farthest_point = d_farthest_point.copy_to_host()

        select.append(farthest_point[0])
        rest.remove(farthest_point[0])
    
    new_x = []
    new_y = []
    new_z = []
    for i in range(len(select)):
        new_x.append(points[0][select[i]])
        new_y.append(points[1][select[i]])
        new_z.append(points[2][select[i]])

    point = [new_x, new_y, new_z]

    return point 

def modify_mesh(filename, points, sampleNum, newFile=None):
    if not newFile:
        with open(filename, 'w') as file:
            for i in range(sampleNum):
                file.write('v {0} {1} {2}\n'.format(points[0][i], points[1][i], points[2][i]))
        return
    with open(newFile, 'w') as file:
        for i in range(sampleNum):
            file.write('v {0} {1} {2}\n'.format(points[i][0], points[i][1], points[i][2]))

def calculate_index_lowjaw(name):
    num = int(name[-1])
    index = -1
    if num == 8:
        return index
    if name[0] == 'L' and name[1] == 'L':
        index = 22 - num
    if name[0] == 'L' and name[1] == 'R':
        index = num + 21
    if name[0] == 'U' and name[1] == 'L':
        index = 8 - num
    if name[0] == 'U' and name[1] == 'R':
        index = num + 7
    
    return index

def fpsFromBinFile(fileBin, FPS_Sample_Num=512, return_group=False):
    group = loadBin(fileBin)
    ToothPoints = np.zeros((28, FPS_Sample_Num, 3))
    for name, v, f in group:
        if len(name) != 3 or name.startswith('I'):
            continue
        x = list(v[:,0])
        y = list(v[:,1])
        z = list(v[:,2])
        points = [x, y, z]
        samplePoints = farthestPointSampling(points, FPS_Sample_Num)
        # samplePoints[1], samplePoints[2] = samplePoints[2], samplePoints[1]
        index = calculate_index_lowjaw(name)
        if index == -1:
            continue
        ToothPoints[index - 1] = np.array(samplePoints).T
    if return_group:
        return ToothPoints, group
    return ToothPoints

def dataFromPlanFile(filePlan):
    plan = loadPlan(filePlan)
    if not plan:
        raise ValueError("Invalid plan file")
    start_center = np.zeros((28, 3))
    start_pca = np.zeros((28, 3))
    end_center = np.zeros((28, 3))
    end_pca = np.zeros((28, 3))
    for name, toothPlan in plan.planData.items():
        if not toothPlan.transforms:
            continue
        index = calculate_index_lowjaw(name) - 1
        if index == -1:
            continue
        start_center[index] = toothPlan.baryCenter_init
        trans = toothPlan.transforms[-1].t
        r0 = toothPlan.transforms[0].r
        r1 = toothPlan.transforms[-1].r
        rotate = r1 @ r0.T
        end_center[index] = toothPlan.baryCenter_init + trans
        end_pca[index] = matrix_to_axis_angle(torch.tensor(rotate)).float().numpy()
    return start_center, start_pca, end_center, end_pca

def GetTargetData(filePlan):
    plan = loadPlan(filePlan)
    center = np.zeros((28, 3))
    pca = np.zeros((28, 3))
    for name, toothPlan in plan.planData.items():
        index = calculate_index_lowjaw(name) - 1
        if index == -1:
            continue
        center[index] = toothPlan.baryCenter_init
        pca[index] = matrix_to_axis_angle(torch.tensor(toothPlan.pca_init)).float().numpy()
    return center, pca

def load_points_from_npy(points_path):
    points = np.load(points_path, allow_pickle=True).item()
    final_points = np.zeros(shape=(28, 512, 3), dtype=np.float64)
    for label in points.keys():
        final_points[label-1] = points[label]
    return final_points

def target_data_process(fileBin, filePlan, FPS_Sample_Num=512, return_group=False):
    if return_group:
        ToothPoints, group = fpsFromBinFile(fileBin, FPS_Sample_Num, return_group)
    else:
        ToothPoints = fpsFromBinFile(fileBin, FPS_Sample_Num)
        # ToothPoints = load_points_from_npy('/home/pzh/ToothMamba/train_withBone/7227_7_D2839/7227_7_D2839_start.npy')
    center, pca = GetTargetData(filePlan)
    if return_group:
        return ToothPoints, center, pca, group
    else:
        return ToothPoints, center, pca

def data_process(fileBin, filePlan, FPS_Sample_Num=512, return_group=False):
    # 输入：.bin文件，.plan3文件，FPS采样点数
    # 输出：所有牙齿经fps采样后的点云，初始位和终末位
    if return_group:
        ToothPoints, group = fpsFromBinFile(fileBin, FPS_Sample_Num, return_group)
    else:
        ToothPoints = fpsFromBinFile(fileBin, FPS_Sample_Num)
    start_center, start_pca, end_center, end_pca = dataFromPlanFile(filePlan)
    if return_group:
        return ToothPoints, start_center, start_pca, end_center, end_pca, group
    else:
        return ToothPoints, start_center, start_pca, end_center, end_pca
