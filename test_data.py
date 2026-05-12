import numpy as np
from glob import glob
#from loader import loadPlan
import os
import pandas as pd
import shutil

def testData(file, idx):
    df = pd.read_csv(file)
    root = os.getcwd()
    # root_dir = os.path.join(root, '2024-05-16_Train_AutoPlan_02')
    data_path = df.values[idx][0]
    # patient_id = data_path.split('\\')[-1]
    # plan_file = glob(os.path.join(root_dir, patient_id, '*.plan3'))[0]
    start_path = glob(os.path.join(data_path, '*start.npy'))
    end_path = glob(os.path.join(data_path, '*end.npy'))
    dof_path = glob(os.path.join(data_path, '*gdof.npy'))
    trans_path = glob(os.path.join(data_path, '*trans.npy'))
    center_path = glob(os.path.join(data_path, '*center.npy'))
    # plan = loadPlan(plan_file)
    # if not plan:
        # shutil.rmtree(data_path)
        # return
#    if not start_path or not end_path or not dof_path or not trans_path or not center_path:
#        shutil.rmtree(data_path)
#        return 0, 0
    start_file = start_path[0]
    end_file = end_path[0]
    dof_file = dof_path[0]
    X_v = np.load(start_file, allow_pickle=True).item()
    target_X_v = np.load(end_file, allow_pickle=True).item()
    rotateMatrix = np.load(dof_file, allow_pickle=True).item()
    translate = np.load(trans_path[0], allow_pickle=True).item()
    center_vector = np.load(center_path[0], allow_pickle=True).item()
    points = np.zeros(shape=(28, 512, 3), dtype=np.float64)
    points_end = np.zeros_like(points, dtype=np.float64)
    labels = list(X_v.keys())
    if len(labels) == 0:
        shutil.rmtree(data_path)
        return 0, 0
    max_label = max(labels)
    rotM = np.zeros((max_label, 3, 3), dtype=np.float64)
    tranV = np.zeros((max_label, 3), dtype=np.float64)
    Centers = np.zeros((max_label, 3), dtype=np.float64)
    if len(labels) != 28 or max_label != 28:
        shutil.rmtree(data_path)
        return 0, 0
    for label in labels:
        if X_v[label].shape[0] != 512 or target_X_v[label].shape[0] != 512:
            continue
        points[label - 1] = X_v[label]
        points_end[label - 1] = target_X_v[label]
        rotM[label - 1] = rotateMatrix[label]
        tranV[label - 1] = translate[label]
        Centers[label - 1] = center_vector[label]
    p0 = np.zeros(shape=points.shape)
    for idx in range(points.shape[0]):
        p0[idx,:,:] = points[idx,:,:] - Centers[idx]
        p0[idx,:,:] = p0[idx] @ rotM[idx]
        p0[idx,:,:] = p0[idx,:,:] + Centers[idx] + tranV[idx]
    res = points_end - p0
    result = np.max(res)
    dis0 = np.linalg.norm(points_end - p0)
    if dis0 > 1:
        shutil.rmtree(data_path)
        return 0, 0
    return dis0, np.max(tranV)

#root = os.getcwd()
#train_path = os.path.join(root, 'total_train')
#dirs = os.listdir(train_path)
#res = []
#for dir in dirs:
#    dir = os.path.join(train_path, dir)
#    if os.path.isdir(dir):
#        res.append(dir)
#
#data_set = pd.DataFrame(np.array(res))
#data_set.to_csv('data_set.csv', index=False)
file = 'dataset_csv/data_set.csv'
df = pd.read_csv(file)
max_num = 0
for i in range(df.shape[0]):
    # testData(file, i)
    distance, max_trans = testData(file, i)
    print(distance)
    if max_trans > 5:
        max_num += 1
print(max_num)

