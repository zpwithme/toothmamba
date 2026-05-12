import math
import struct
from io import BufferedReader, BufferedWriter
from dataclasses import dataclass, field
from typing import List, Tuple, Mapping
import numpy as np
import os
import glob
import trimesh
import random

######## utils ########
def read_str(fin: BufferedReader):
    # first read the length of string N as int then read the following N chars
    str_len = struct.unpack('i', fin.read(4))[0]
    str_bytes = fin.read(str_len)
    return str_bytes.decode('utf-8')

def read_str_fixed_len(fin: BufferedReader, len: int):
    s = b''.join(read_format('c' * len, fin))
    s = s.decode('utf-8')
    return s

def read_format(fmt, fin: BufferedReader, multiple = None):
    size = struct.calcsize(fmt)
    # res = fin.read(size)
    if len(fmt) > 1 or multiple is not None:
        return struct.unpack(fmt, fin.read(size))
    else:
        return struct.unpack(fmt, fin.read(size))[0]
    
def write_str(fout: BufferedWriter, s: str):
    """
    将字符串写入文件，首先写入字符串长度，然后写入字符串内容
    """
    str_bytes = s.encode('utf-8')
    str_len = len(str_bytes)
    fout.write(struct.pack('i', str_len))
    write_format(f'{str_len}s', fout, str_bytes)
    # fout.write(str_bytes)

def write_str_fixed_len(fout: BufferedWriter, s: str, length: int):
    """
    将固定长度的字符串写入文件
    """
    str_bytes = s.encode('utf-8')
    write_format(f'{length}s', fout, str_bytes)
    # if len(str_bytes) > length:
        # raise ValueError("String length exceeds the fixed length")
    # str_bytes = str_bytes.ljust(length, b'\x00')  # 使用空字节填充到固定长度
    # fout.write(str_bytes)

def write_format(fmt, fout: BufferedWriter, *values):
    """
    按照指定格式将数据写入文件
    """
    fout.write(struct.pack(fmt, *values))
    
def default_r():
    return np.diag([1,1,1])

def default_s():
    return np.ones(3)

def default_t():
    return np.zeros(3)
    
######## loader classes ########
@dataclass
class AttPropertyMap:
    attName: str
    parentName: str
    duration: Tuple[int]
    v: np.ndarray
    f: np.ndarray
    axis: np.ndarray = None
    anchor: np.ndarray = None
    isImportObj: int = 2

@dataclass
class Transform:
    """ TODO: 很多和transform有关的方法 """
    r: np.ndarray = field(default_factory=default_r)
    s: np.ndarray = field(default_factory=default_s)
    t: np.ndarray = field(default_factory=default_t)

    def __eq__(self, __value: 'Transform') -> bool:
        return np.all(self.r == __value.r) and np.all(self.s == __value.s) and np.all(self.t == __value.t)

@dataclass
class ToothPerStepData:
    step: int = 0
    axis: np.ndarray = field(default_factory=default_r)
    baryCenter: np.ndarray = field(default_factory=default_t)
    iskeyframe: bool = False
    isOC: bool = False
    visable: bool = False
    scale: np.ndarray = field(default_factory=default_s)


@dataclass
class ToothPlanData:
    name: float
    ponticTag: int

    baryCenter_init: np.ndarray = None
    baryCenter_final: np.ndarray = None
    baryCenter_cur: np.ndarray = None  # 当前的重心，用于存储用户交互改变的结果

    # @brief pca
    # z: 牙尖方向W
    # x：牙齿正面朝向
    # y：z[X]y
    pca_init: np.ndarray = None
    pca_final: np.ndarray = None
    pca_cur: np.ndarray = None  # 当前的三个轴方向，用于存储用户交互改变的结果

    baryCenter_lastStep: np.ndarray = None  # 上一步的重心,用于假体形变
    pca_lastStep: np.ndarray = None  # 上一步的局部坐标轴，用于假体形变

    baryCenter_edit: np.ndarray = None  # 当前的重心，用于存储用户交互改变的结果
    pca_edit: np.ndarray = None

    mesialDistalWidth: float = 0
    transforms: List[Transform] = None # 变换
    perStepDatas: List[ToothPerStepData] = None

    
@dataclass
class IPRData:
    # 片切数据
    t1: str
    t2: str
    step: int
    # vertexHandle: int
    width: int=0
    lock: int=0

@dataclass
class TreatmentPlan:
    planID: int = 0
    recordID: int = 0
    technicianID: int = 0
    doctorID: int = 0
    treatID: int = 0
    version: str = ''
    timestamp: int = 0
    toothNum: int = 0
    # iprNum: int
    ipr: List[IPRData] = None # 片切信息容器
    planStep: Tuple[int] = ()
    hasBone: bool = False # 是否包含咬合跳跃
    hasPontic: bool = False    # 是否包含假牙空泡
    hasAP: bool = False  # 咬合跳跃的变换矩阵
    apMatrix: np.ndarray = None
    planData: Mapping[str, ToothPlanData] = None
    activeStepMax: List[int] = None

    @property
    def iprNum(self):
        return len(self.ipr)
"""
def save_mesh(fileBin, rootdir):
    group = []
    with open(fileBin, 'rb') as fin:
        rid, mnum = read_format('ii', fin)
        # print(f"[I] > RID: {rid}")
        # print(f"[I] > Model Num: {mnum}")
        for mesh_count in range(mnum):
            name = read_str(fin)
            vnum, fnum = read_format('II', fin)
            # print(f"[I]   >> [{mesh_count}]:{name} vnum:{vnum} fnum:{fnum}")
            v = []
            f = []
            for _ in range(vnum):
                v.append(read_format('fff', fin))
            for _ in range(fnum):
                f.append(read_format('III', fin))
        
            v = np.array(v)
            f = np.array(f) - 1
        
            group.append((name, v, f))
    for name, v, f in group:
        filename = name + '.obj'
        filepath = os.path.join(rootdir, filename)
        with open(filepath, 'w') as file:
            for vertex in v:
                file.write('v {0} {1} {2}\n'.format(vertex[0], vertex[1], vertex[2]))
            for face in f:
                file.write('f {0} {1} {2}\n'.format(face[0], face[1], face[2]))
"""

def save_predict_mesh(fileBin, filePlan, trans, rotate, rootdir):
    group = loadBin(fileBin)
    plan = loadPlan(filePlan)
    for name, v, f in group:
#        print(plan.planData.keys())
        if len(name) < 3 or name.startswith('I'):
            continue
        index = calculate_index_lowjaw(name) - 1
        toothPlan = plan.planData[name]
        pred_filename = name + '_pred.obj'
        filepath = os.path.join(rootdir, pred_filename)
        v_pred = v - toothPlan.baryCenter_init
        v_pred = v_pred @ rotate[index]
        v_pred = v_pred + toothPlan.baryCenter_init + trans[index]
        mesh = trimesh.Trimesh(vertices=v_pred, faces=f)
        mesh.export(filepath)

def save_mesh(fileBin, filePlan, rootdir):
    group = loadBin(fileBin)
    plan = loadPlan(filePlan)
    for name, v, f in group:
#        print(plan.planData.keys())
        if len(name) < 3 or name.startswith('I'):
            continue
        start_filename = 'start_' + name + '.obj'
        start_filepath = os.path.join(rootdir, start_filename)
        end_filename = 'end_' + name + '.obj'
        end_filepath = os.path.join(rootdir, end_filename)
        toothPlan = plan.planData[name]
        mesh1 = trimesh.Trimesh(vertices=v, faces=f)
        mesh1.export(start_filepath)
        
        if toothPlan.transforms:
            t0 = toothPlan.transforms[0].t
            r0 = toothPlan.transforms[0].r
            t1 = toothPlan.transforms[-1].t
            r1 = toothPlan.transforms[-1].r
            v_final = (v - toothPlan.baryCenter_init)
            v_final = v_final @ r1 @ r0.T
            v_final = (v_final + toothPlan.baryCenter_init + t1)
            mesh2 = trimesh.Trimesh(vertices=v_final, faces=f)
        else:
            mesh2 = trimesh.Trimesh(vertices=v, faces=f)
        mesh2.export(end_filepath)
        """
        with open(start_filepath, 'w') as start_file:
            for vertex in v:
                start_file.write('v {0} {1} {2}\n'.format(vertex[0], vertex[1], vertex[2]))
            for face in f:
                start_file.write('f {0} {1} {2}\n'.format(face[0] + 1, face[1] + 1, face[2] + 1))

        with open(end_filepath, 'w') as end_file:
            for vertex in v_final:
                end_file.write('v {0} {1} {2}\n'.format(vertex[0], vertex[1], vertex[2]))
        """

def readObjFile(filename):
    f = open(filename, 'r')
    line = f.readline()
    points = []
    while line:
        if line[0] != 'v':
            line = f.readline()
            continue
        flag, a, b, c = line.split(' ')
        if flag == 'v':
            pt = [a, b, c]
            points.append(pt)
        line = f.readline()

    f.close()
    return np.array(points).astype(np.float32)

def calEndPos(fileTooth, filePlan, rootdir):
    plan = loadPlan(filePlan)
    points = readObjFile(fileTooth)
    name = fileTooth.split('\\')[-1].split('.')[0]
    
    if name.startswith('U') or len(name) < 3 or name.startswith('I'):
        return
    
    start_filename = name + '_start.obj'
    start_filepath = os.path.join(rootdir, start_filename)
    end_filename = name + '_end.obj'
    end_filepath = os.path.join(rootdir, end_filename)
    toothPlan = plan.planData[name]
    t0 = toothPlan.transforms[0].t
    r0 = toothPlan.transforms[0].r
    t1 = toothPlan.transforms[-1].t
    r1 = toothPlan.transforms[-1].r
    v_final = (points - toothPlan.baryCenter_init)
    v_final = v_final @ r1 @ r0.T
    v_final = (v_final + toothPlan.baryCenter_init + t1)
    with open(start_filepath, 'w') as start_file:
        for vertex in points:
            start_file.write('v {0} {1} {2}\n'.format(vertex[0], vertex[1], vertex[2]))

    with open(end_filepath, 'w') as end_file:
        for vertex in v_final:
            end_file.write('v {0} {1} {2}\n'.format(vertex[0], vertex[1], vertex[2]))

def apply_transform(vertex, name):
    x, y, z = vertex
    angle = np.radians(15)
    if name[0] == 'U':
        z = z + 5
        rotation_matrix = np.array([
            [np.cos(-angle), 0, np.sin(-angle)],
            [0, 1, 0],
            [-np.sin(-angle), 0, np.cos(-angle)]
        ])
        point = np.array([x, y, z])
        point = rotation_matrix.dot(point)
        x = point[0]
        y = point[1]
        z = point[2]
    if name[0] == 'L':
        z = z - 5
        rotation_matrix = np.array([
            [np.cos(angle), 0, np.sin(angle)],
            [0, 1, 0],
            [-np.sin(angle), 0, np.cos(angle)]
        ])
        point = np.array([x, y, z])
        point = rotation_matrix.dot(point)
        x = point[0]
        y = point[1]
        z = point[2]
        
    return x, y, z

def adjustBin(fileBin, save_path):
    with open(fileBin, 'rb') as fin, open(save_path, 'wb') as fout:
        rid, mnum = read_format('ii', fin)
        write_format('ii', fout, rid, mnum)
        for _ in range(mnum):
            name = read_str(fin)
            write_str(fout, name)
            vnum, fnum = read_format('II', fin)
            write_format('II', fout, vnum, fnum)
            for _ in range(vnum):
                vertex = read_format('fff', fin)
                vertex = apply_transform(vertex, name)
                write_format('fff', fout, *vertex)
            for _ in range(fnum):
                face = read_format('III', fin)
                write_format('III', fout, *face)

def loadBin(fileBin):
    # load bin
    # print("[I] -------- Loading *.bin --------")
    group = []
    with open(fileBin, 'rb') as fin:
        rid, mnum = read_format('ii', fin)
        # print(f"[I] > RID: {rid}")
        # print(f"[I] > Model Num: {mnum}")
        for mesh_count in range(mnum):
            name = read_str(fin)
            vnum, fnum = read_format('II', fin)
            # print(f"[I]   >> [{mesh_count}]:{name} vnum:{vnum} fnum:{fnum}")
            v = []
            f = []
            for _ in range(vnum):
                v.append(read_format('fff', fin))
            for _ in range(fnum):
                f.append(read_format('III', fin))
        
            v = np.array(v)
            f = np.array(f) - 1
        
            group.append((name, v, f))
        # print('[I] ---- Loaded ----')
    return group

def loadAtt(fileAtt):
    print("[I] -------- Loading *.att --------")
    with open(fileAtt, 'rb') as fin:
        # rid: 原本是病例ID，现已改为标志位，如果是1表示文件末尾有附件的局部坐标数据
        # attNum: 附件个数
        # attType: 附件类型
        rid, attNum = read_format('ii', fin)
        print(f"[I] > RID: {rid}")
        print(f"[I] > Model Num: {attNum}")
        group = {}
        for i in range(attNum):
            # 附件类型
            attType = read_format('i', fin)
            # 附件名称
            attName = read_str(fin)
            if len(attName) > 4 and attName[-2:] != 'at':
                # "at"结尾为生产用模型，需要丢掉
                # 父节点名称
                parentName = read_str(fin)
                # 出现的阶段a与消失的阶段b, 在a之前粘贴, 在b之后去除, 全为0表示从始至终
                duration = read_format('ii', fin)
                # 顶点面片
                vnum, fnum = read_format('II', fin)

                v = []
                f = []
                for _ in range(vnum):
                    v.append(read_format('fff', fin))
                for _ in range(fnum):
                    f.append(read_format('III', fin))
            
                v = np.array(v)
                f = np.array(f) - 1
                # 舍弃以上所有数据
            else:
                # 父节点名称
                parentName = read_str(fin)
                # 出现的阶段a与消失的阶段b, 在a之前粘贴, 在b之后去除, 全为0表示从始至终
                duration = read_format('ii', fin)
                # 顶点面片
                vnum, fnum = read_format('II', fin)
                print(f"[I]   >> ATT [{parentName}|{attName}|{attType}]@({duration[0]}~{duration[1]}) vnum:{vnum} fnum:{fnum}")
                v = []
                f = []
                for _ in range(vnum):
                    v.append(read_format('fff', fin))
                for _ in range(fnum):
                    f.append(read_format('III', fin))
            
                v = np.array(v)
                f = np.array(f) - 1
                group[attName] = AttPropertyMap(attName, parentName, duration, v, f)

        if rid == 1:
            for i in range(attNum):
                attType = read_format('i', fin)
                # 附件名称
                attName = read_str(fin)
                if attName in group:
                    # 从MeshNode中取出附件的属性数据
                    axis = np.array(read_format('fffffffff', fin)).reshape(3,3)
                    bc = np.array(read_format('fff', fin))
                    group[attName].axis = axis
                    group[attName].bc = bc
                    # 附件粘贴位置的法向,暂时用不到
                    _ = read_format('fff', fin)
                    
                else:
                    x = read_format('fff', fin)
                    y = read_format('fff', fin)
                    z = read_format('fff', fin)
                    center = read_format('fff', fin)
                    normal = read_format('fff', fin)
        print('[I] ---- Loaded ----')
    return group

def writePlan(readPlan, savePlan, translate = None, rotation = None):
    # print("[I] -------- Loading *.plan3 --------")
    translate = np.load(translate, allow_pickle=True)
    rotation = np.load(rotation, allow_pickle=True)
    with open(readPlan, 'rb') as fin, open(savePlan, 'wb') as fout:
        plan = TreatmentPlan()
        plan.activeStepMax = [0, 0]
        # 读取版本号，固定4个字节
        c_version = read_str_fixed_len(fin, 4)
        write_str_fixed_len(fout, c_version, 4)
        # 病例号
        rid = read_format('i', fin)
        write_format('i', fout, rid)
        # Bolton分析指数，四个float，用不到了，现在bolton指数是加载数据后现算的
        bolton = read_format('ffff', fin)
        write_format('ffff', fout, *bolton)
        # 牙齿个数，不包括牙龈，附件 片切个数
        plan.toothNum, iprNum = read_format('ii', fin)
        write_format('ii', fout, plan.toothNum, iprNum)
        # 牙齿路径数目, U/L
        planStep = read_format('ii', fin)
        write_format('ii', fout, *planStep)

        plan.planStep = (max(0, planStep[0]-1), max(0, planStep[1]-1))

        plan.ipr = []
        for i in range(iprNum):
            step = read_format('i', fin)
            write_format('i', fout, step)
            t1 = read_str_fixed_len(fin, 3)
            write_str_fixed_len(fout, t1, 3)
            t2 = read_str_fixed_len(fin, 3)
            write_str_fixed_len(fout, t2, 3)
            w = read_format('f', fin)
            write_format('f', fout, w)
            width = 0
            if w >= 0.2:
                width = round(w * 10)
            
            d = IPRData(t1, t2, step, width)
            plan.ipr.append(d)
        
        # 加载每颗牙齿的路径数据
        actMax = [-math.inf, math.inf]
        plan.planData = {}
        for i in range(plan.toothNum):
            ponticType = read_format('i', fin)
            write_format('i', fout, ponticType)
            name = read_str(fin)
            write_str(fout, name)
            data = ToothPlanData(name, ponticTag=ponticType)
            data.perStepDatas = []
            data.transforms = []
            plan.planData[name] = data
            tooth_idx = calculate_index_lowjaw(name)
            if ponticType != 0:
                # print(f"[I]   >> Pontic <{name}> type: {ponticType}")
                plan.hasPontic = True
            
            # 缺失牙或拔牙
            if ponticType == 8 or ponticType == 9:
                # 牙齿的初始变换
                # 12*3个float，初始重心和局部坐标
                data.baryCenter_init = np.array(read_format('fff', fin)) # 初始重心
                write_format('fff', fout, *(tuple(data.baryCenter_init)))
                data.pca_init = np.array(read_format('fffffffff', fin)).reshape(3, 3) # 初始x/y/z轴方向
                write_format('fffffffff', fout, *(tuple(data.pca_init.flatten())))
                # 归一化，防止plan数据中存的局部坐标是非归一化数据
                data.pca_init /= (np.linalg.norm(data.pca_init, axis=1)[:,None] + 1e-10)

                # 当前、最终步的重心和局部坐标默认设置成跟初始相同
                data.pca_cur = data.pca_init.copy()
                data.pca_final = data.pca_init.copy()
                data.baryCenter_cur = data.baryCenter_init.copy()
                data.baryCenter_final = data.baryCenter_init.copy()

                # 路径数据，即每一步牙齿的变换
                # 当前牙齿路径个数:
                toothPathNum = read_format('i', fin)
                write_format('i', fout, toothPathNum)
                type_ = 0 if name[0] == 'U' else 1
                stepCount = planStep[type_]
                save_toothPathNum = 1
                transformSize = max(1, stepCount)
                
                for j in range(stepCount):
                    if toothPathNum == 0:
                        # 当前牙齿没有移动
                        # print(f"[I]   >> [{name}] {j}: no move")
                        psd = ToothPerStepData()
                        data.perStepDatas.append(psd)
                    elif j >= toothPathNum:
                        # 当前牙齿移动步数小于当前步，当前步的状态应该跟上一步一样
                        lastStepPsd = data.perStepDatas[-1]
                        data.perStepDatas.append(lastStepPsd)
                        data.transforms.append(data.transforms[-1])
                    else:
                        psd = ToothPerStepData()
                        psd.visable = read_format('?', fin) # 当前步是否可见
                        write_format('?', fout, psd.visable)
                        psd.baryCenter = read_format('fff', fin) # 当前步的重心
                        baryCenter_final = data.baryCenter_init + translate[tooth_idx-1]
                        if j > 1:
                            write_format('fff', fout, *(tuple(baryCenter_final)))
                        else:
                            write_format('fff', fout, *psd.baryCenter)
                        psd.baryCenter = np.array(psd.baryCenter)
                        psd.axis = read_format('fffffffff', fin) #  当前步的局部坐标
                        pca_final = data.pca_init @ rotation[tooth_idx-1]
                        if j > 1:
                            write_format('fffffffff', fout, *(tuple(pca_final.flatten())))
                        else:
                            write_format('fffffffff', fout, *psd.axis)
                        psd.axis = np.array(psd.axis).reshape(3, 3)
                        psd.scale = read_format('fff', fin) # 当前步的缩放
                        write_format('fff', fout, *(psd.scale))
                        psd.scale = np.array(psd.scale)
                        psd.axis /= (np.linalg.norm(psd.axis, axis=1)[:,None] + 1e-10)
                        data.perStepDatas.append(psd)

                        # 根据当前步的重心和局部坐标，生成变换数据
                        data.transforms.append(
                            Transform(r=psd.axis, s=psd.scale, t=psd.baryCenter - data.baryCenter_init)
                        )

                        if j > 0 and actMax[type_] < j and data.transforms[j] != data.transforms[j-1]:
                            actMax[type_] = j

            # 普通牙齿
            else:
                data.baryCenter_init = read_format('fff', fin) # 初始重心
                write_format('fff', fout, *data.baryCenter_init)
                data.baryCenter_init = np.array(data.baryCenter_init)
                data.pca_init = read_format('fffffffff', fin) # 初始x/y/z轴方向
                write_format('fffffffff', fout, *data.pca_init)
                data.pca_init = np.array(data.pca_init).reshape(3,3)
                data.mesialDistalWidth = read_format('f', fin) # 牙齿近远中宽度
                write_format('f', fout, data.mesialDistalWidth)
                # 归一化，防止plan数据中存的局部坐标是非归一化数据
                data.pca_init /= (np.linalg.norm(data.pca_init, axis=1)[:,None] + 1e-10)
                
                data.pca_cur = data.pca_init.copy()
                data.baryCenter_cur = data.baryCenter_init.copy()

                # 路径数据，即每一步牙齿的变换
                # 当前牙齿路径个数 关键位置的个数（包含初始、终末、中间位置）>=2
                toothPathNum, keyFrameNum = read_format('ii', fin)
                write_format('ii', fout, toothPathNum, keyFrameNum)

                # print(f"[I]   >> Tooth <{name}> PathNum: {toothPathNum}, KeyFrameNum: {keyFrameNum}")
                type_ = 0 if name[0] == 'U' else 1
                stepCount = planStep[type_]
                transformSize = max(1, stepCount)
                save_toothPathNum = 1
                for j in range(stepCount):
                    if toothPathNum == 0:
                        # 当前牙齿没有移动
                        psd = ToothPerStepData()
                        data.perStepDatas.append(psd)
                    elif j >= toothPathNum:
                        # 当前牙齿移动步数小于当前步，当前步的状态应该跟上一步一样
                        lastStepPsd = data.perStepDatas[-1]
                        data.perStepDatas.append(lastStepPsd)
                        data.transforms.append(data.transforms[-1])
                    else:
                        psd = ToothPerStepData()
                        psd.iskeyframe = read_format('?', fin) # 是否为关键位置
                        write_format('?', fout, psd.iskeyframe)
                        psd.isOC = read_format('?', fin)   # 是否为过矫正步
                        write_format('?', fout, psd.isOC)
                        psd.baryCenter = read_format('fff', fin) # 当前步的重心
                        baryCenter_final = data.baryCenter_init + translate[tooth_idx-1]
                        if j > 1:
                            write_format('fff', fout, *(tuple(baryCenter_final)))
                        else:
                            write_format('fff', fout, *psd.baryCenter)
                        psd.baryCenter = np.array(psd.baryCenter)
                        psd.axis = read_format('fffffffff', fin) #  当前步的局部坐标
                        pca_final = data.pca_init @ rotation[tooth_idx-1]
                        if j > 1:
                            write_format('fffffffff', fout, *(tuple(pca_final.flatten())))
                        else:
                            write_format('fffffffff', fout, *psd.axis)
                        psd.axis = np.array(psd.axis).reshape(3, 3)
                        psd.axis /= (np.linalg.norm(psd.axis, axis=1)[:,None] + 1e-10)

                        data.perStepDatas.append(psd)

                        data.transforms.append(Transform(
                            r=psd.axis, t = psd.baryCenter - data.baryCenter_init
                        ))

        plan.activeStepMax[0] = actMax[0]
        plan.activeStepMax[1] = actMax[1]
        # print('[I] ---- Loaded ----')
    return plan

def adjustPlan(readPlan, savePlan, trans, rotate):
    # 仅用于ToothMamba的结果读取，修改了baryCenter的计算, cur_baryCenter和cur_pca是从init状态直接计算得到的
    # print("[I] -------- Loading *.plan3 --------")
    with open(readPlan, 'rb') as fin, open(savePlan, 'wb') as fout:
        plan = TreatmentPlan()
        plan.activeStepMax = [0, 0]
        # 读取版本号，固定4个字节
        c_version = read_str_fixed_len(fin, 4)
        write_str_fixed_len(fout, c_version, 4)
        # 病例号
        rid = read_format('i', fin)
        write_format('i', fout, rid)
        # Bolton分析指数，四个float，用不到了，现在bolton指数是加载数据后现算的
        bolton = read_format('ffff', fin)
        write_format('ffff', fout, *bolton)
        # 牙齿个数，不包括牙龈，附件 片切个数
        plan.toothNum, iprNum = read_format('ii', fin)
        write_format('ii', fout, plan.toothNum, iprNum)
        # 牙齿路径数目, U/L
        planStep = read_format('ii', fin)
        adjust_step = trans.shape[0]
        write_format('ii', fout, *(adjust_step + 1, adjust_step + 1))

        plan.planStep = (max(0, planStep[0]-1), max(0, planStep[1]-1))

        plan.ipr = []
        for i in range(iprNum):
            step = read_format('i', fin)
            write_format('i', fout, step)
            t1 = read_str_fixed_len(fin, 3)
            write_str_fixed_len(fout, t1, 3)
            t2 = read_str_fixed_len(fin, 3)
            write_str_fixed_len(fout, t2, 3)
            w = read_format('f', fin)
            write_format('f', fout, w)
            width = 0
            if w >= 0.2:
                width = round(w * 10)
            
            d = IPRData(t1, t2, step, width)
            plan.ipr.append(d)
        
        # 加载每颗牙齿的路径数据
        actMax = [-math.inf, math.inf]
        plan.planData = {}
        for i in range(plan.toothNum):
            ponticType = read_format('i', fin)
            write_format('i', fout, ponticType)
            name = read_str(fin)
            write_str(fout, name)
            data = ToothPlanData(name, ponticTag=ponticType)
            data.perStepDatas = []
            data.transforms = []
            plan.planData[name] = data
            tooth_idx = calculate_index_lowjaw(name) - 1
            if ponticType != 0:
                # print(f"[I]   >> Pontic <{name}> type: {ponticType}")
                plan.hasPontic = True
            
            # 缺失牙或拔牙
            if ponticType == 8 or ponticType == 9:
                # 牙齿的初始变换
                # 12*3个float，初始重心和局部坐标
                data.baryCenter_init = np.array(read_format('fff', fin)) # 初始重心
                cur_baryCenter = data.baryCenter_init
                write_format('fff', fout, *(tuple(data.baryCenter_init)))
                data.pca_init = np.array(read_format('fffffffff', fin)).reshape(3, 3) # 初始x/y/z轴方向
                cur_pca = data.pca_init
                write_format('fffffffff', fout, *(tuple(data.pca_init.flatten())))
                # 归一化，防止plan数据中存的局部坐标是非归一化数据
                data.pca_init /= (np.linalg.norm(data.pca_init, axis=1)[:,None] + 1e-10)

                # 当前、最终步的重心和局部坐标默认设置成跟初始相同
                data.pca_cur = data.pca_init.copy()
                data.pca_final = data.pca_init.copy()
                data.baryCenter_cur = data.baryCenter_init.copy()
                data.baryCenter_final = data.baryCenter_init.copy()

                # 路径数据，即每一步牙齿的变换
                # 当前牙齿路径个数:
                toothPathNum = read_format('i', fin)
                write_format('i', fout, adjust_step)
                type_ = 0 if name[0] == 'U' else 1
                stepCount = planStep[type_]
                save_toothPathNum = 1
                transformSize = max(1, stepCount)
                
                for j in range(max(toothPathNum, adjust_step)):
                    if j >= toothPathNum:
                        write_format('?', fout, True)
                        if tooth_idx != -1:
                            cur_trans = trans[j, tooth_idx]
                        else:
                            cur_trans = np.array([0, 0, 0])
                        cur_baryCenter = data.baryCenter_init + cur_trans
                        write_format('fff', fout, *cur_baryCenter)
                        if tooth_idx != -1:
                            cur_rotate = rotate[j, tooth_idx]
                        else:
                            cur_rotate = np.diag([1, 1, 1])
                        cur_pca = cur_rotate @ data.pca_init
                        cur_pca /= (np.linalg.norm(cur_pca, axis=1)[:,None] + 1e-10)
                        write_format('fffffffff', fout, *(tuple(cur_pca.flatten())))
                        write_format('fff', fout, *(1, 1, 1))
                    elif j >= adjust_step:
                        psd = ToothPerStepData()
                        psd.visable = read_format('?', fin) # 当前步是否可见
                        psd.baryCenter = read_format('fff', fin) # 当前步的重心
                        psd.baryCenter = np.array(psd.baryCenter)
                        psd.axis = read_format('fffffffff', fin) #  当前步的局部坐标
                        psd.axis = np.array(psd.axis).reshape(3, 3)
                        psd.scale = read_format('fff', fin) # 当前步的缩放
                        psd.scale = np.array(psd.scale)
                        psd.axis /= (np.linalg.norm(psd.axis, axis=1)[:,None] + 1e-10)
                        data.perStepDatas.append(psd)

                        # 根据当前步的重心和局部坐标，生成变换数据
                        data.transforms.append(
                            Transform(r=psd.axis, s=psd.scale, t=psd.baryCenter - data.baryCenter_init)
                        )

                        if j > 0 and actMax[type_] < j and data.transforms[j] != data.transforms[j-1]:
                            actMax[type_] = j
                    else:
                        psd = ToothPerStepData()
                        psd.visable = read_format('?', fin) # 当前步是否可见
                        write_format('?', fout, psd.visable)
                        psd.baryCenter = read_format('fff', fin) # 当前步的重心
                        if tooth_idx != -1:
                            cur_trans = trans[j, tooth_idx]
                        else:
                            cur_trans = np.array([0, 0, 0])
                        cur_baryCenter = cur_trans + data.baryCenter_init
                        write_format('fff', fout, *cur_baryCenter)
                        psd.baryCenter = np.array(psd.baryCenter)
                        psd.axis = read_format('fffffffff', fin) #  当前步的局部坐标
                        if tooth_idx != -1:
                            cur_rotate = rotate[j, tooth_idx]
                        else:
                            cur_rotate = np.diag([1, 1, 1])
                        cur_pca = cur_rotate @ data.pca_init
                        cur_pca /= (np.linalg.norm(cur_pca, axis=1)[:,None] + 1e-10)
                        write_format('fffffffff', fout, *(tuple(cur_pca.flatten())))
                        psd.axis = np.array(psd.axis).reshape(3, 3)
                        psd.scale = read_format('fff', fin) # 当前步的缩放
                        write_format('fff', fout, *(psd.scale))
                        psd.scale = np.array(psd.scale)
                        psd.axis /= (np.linalg.norm(psd.axis, axis=1)[:,None] + 1e-10)
                        data.perStepDatas.append(psd)

                        # 根据当前步的重心和局部坐标，生成变换数据
                        data.transforms.append(
                            Transform(r=psd.axis, s=psd.scale, t=psd.baryCenter - data.baryCenter_init)
                        )

                        if j > 0 and actMax[type_] < j and data.transforms[j] != data.transforms[j-1]:
                            actMax[type_] = j

            # 普通牙齿
            else:
                data.baryCenter_init = read_format('fff', fin) # 初始重心
                cur_baryCenter = data.baryCenter_init
                write_format('fff', fout, *data.baryCenter_init)
                data.baryCenter_init = np.array(data.baryCenter_init)
                data.pca_init = np.array(read_format('fffffffff', fin)).reshape(3, 3) # 初始x/y/z轴方向
                cur_pca = data.pca_init
                write_format('fffffffff', fout, *(tuple(data.pca_init.flatten())))
                data.mesialDistalWidth = read_format('f', fin) # 牙齿近远中宽度
                write_format('f', fout, data.mesialDistalWidth)
                # 归一化，防止plan数据中存的局部坐标是非归一化数据
                data.pca_init /= (np.linalg.norm(data.pca_init, axis=1)[:,None] + 1e-10)
                
                data.pca_cur = data.pca_init.copy()
                data.baryCenter_cur = data.baryCenter_init.copy()

                # 路径数据，即每一步牙齿的变换
                # 当前牙齿路径个数 关键位置的个数（包含初始、终末、中间位置）>=2
                toothPathNum, keyFrameNum = read_format('ii', fin)
                write_format('ii', fout, adjust_step, keyFrameNum)

                # print(f"[I]   >> Tooth <{name}> PathNum: {toothPathNum}, KeyFrameNum: {keyFrameNum}")
                type_ = 0 if name[0] == 'U' else 1
                stepCount = planStep[type_]
                transformSize = max(1, stepCount)
                save_toothPathNum = 1
                for j in range(max(toothPathNum, adjust_step)):
                    if j >= toothPathNum:
                        write_format('?', fout, False)
                        write_format('?', fout, False)
                        if tooth_idx != -1:
                            cur_trans = trans[j, tooth_idx]
                        else:
                            cur_trans = np.array([0, 0, 0])
                        cur_baryCenter = cur_trans + data.baryCenter_init
                        write_format('fff', fout, *cur_baryCenter)
                        if tooth_idx != -1:
                            cur_rotate = rotate[j, tooth_idx]
                        else:
                            cur_rotate = np.diag([1, 1, 1])
                        cur_pca = cur_rotate @ data.pca_init
                        cur_pca /= (np.linalg.norm(cur_pca, axis=1)[:,None] + 1e-10)
                        write_format('fffffffff', fout, *(tuple(cur_pca.flatten())))
                    elif j >= adjust_step:
                        psd = ToothPerStepData()
                        psd.iskeyframe = read_format('?', fin) # 是否为关键位置
                        psd.isOC = read_format('?', fin)   # 是否为过矫正步
                        psd.baryCenter = read_format('fff', fin) # 当前步的重心
                        psd.baryCenter = np.array(psd.baryCenter)
                        psd.axis = read_format('fffffffff', fin) #  当前步的局部坐标
                        psd.axis = np.array(psd.axis).reshape(3, 3)
                        psd.axis /= (np.linalg.norm(psd.axis, axis=1)[:,None] + 1e-10)
                        data.perStepDatas.append(psd)

                        data.transforms.append(Transform(
                            r=psd.axis, t = psd.baryCenter - data.baryCenter_init
                        ))
                    else:
                        psd = ToothPerStepData()
                        psd.iskeyframe = read_format('?', fin) # 是否为关键位置
                        write_format('?', fout, psd.iskeyframe)
                        psd.isOC = read_format('?', fin)   # 是否为过矫正步
                        write_format('?', fout, psd.isOC)
                        psd.baryCenter = read_format('fff', fin) # 当前步的重心
                        if tooth_idx != -1:
                            cur_trans = trans[j, tooth_idx]
                        else:
                            cur_trans = np.array([0, 0, 0])
                        cur_baryCenter = cur_trans + data.baryCenter_init
                        write_format('fff', fout, *cur_baryCenter)
                        psd.baryCenter = np.array(psd.baryCenter)
                        psd.axis = read_format('fffffffff', fin) #  当前步的局部坐标
                        if tooth_idx != -1:
                            cur_rotate = rotate[j, tooth_idx]
                        else:
                            cur_rotate = np.diag([1, 1, 1])
                        cur_pca = cur_rotate @ data.pca_init
                        cur_pca /= (np.linalg.norm(cur_pca, axis=1)[:,None] + 1e-10)
                        write_format('fffffffff', fout, *(tuple(cur_pca.flatten())))
                        psd.axis = np.array(psd.axis).reshape(3, 3)
                        psd.axis /= (np.linalg.norm(psd.axis, axis=1)[:,None] + 1e-10)
                        data.perStepDatas.append(psd)

                        data.transforms.append(Transform(
                            r=psd.axis, t = psd.baryCenter - data.baryCenter_init
                        ))

        plan.activeStepMax[0] = actMax[0]
        plan.activeStepMax[1] = actMax[1]
        # print('[I] ---- Loaded ----')
    return plan

def loadPlan(filePlan):
    # print("[I] -------- Loading *.plan3 --------")
    with open(filePlan, 'rb') as fin:
        plan = TreatmentPlan()
        plan.activeStepMax = [0, 0]
        # 读取版本号，固定4个字节
        c_version = read_str_fixed_len(fin, 4)
        # 病例号
        rid = read_format('i', fin)
        # Bolton分析指数，四个float，用不到了，现在bolton指数是加载数据后现算的
        bolton = read_format('ffff', fin)
        # 牙齿个数，不包括牙龈，附件 片切个数
        plan.toothNum, iprNum = read_format('ii', fin)
        # 牙齿路径数目, U/L
        planStep = read_format('ii', fin)

        # plan文件中存储的是每颗牙齿的变换数目，包括第0步，plan中的planStep是移动了多少步，所以需要-1
        plan.planStep = (max(0, planStep[0]-1), max(0, planStep[1]-1))
        # print("[I] +---------------------+")
        # print("[I] | PLAN VER  : %.7s |" % c_version)
        # print("[I] | ID        : %.07d |" % rid)
        # print("[I] | Tooth Num : %.07d |" % plan.toothNum)
        # print("[I] | IPR   Num : %.7d |" %  iprNum)
        # print("[I] | Stage Num : %.3d %.3d |" % (planStep[0], planStep[1]))
        # print("[I] | Plan Step : %.3d %.3d |" % (plan.planStep[0], plan.planStep[1]))
        # print("[I] +---------------------+")
        # 加载片切数据
        plan.ipr = []
        for i in range(iprNum):
            step = read_format('i', fin)
            t1 = read_str_fixed_len(fin, 3)
            t2 = read_str_fixed_len(fin, 3)
            w = read_format('f', fin)
            width = 0
            if w >= 0.2:
                width = round(w * 10)
            
            d = IPRData(t1, t2, step, width)
            plan.ipr.append(d)
        
        # 加载每颗牙齿的路径数据
        actMax = [-math.inf, math.inf]
        plan.planData = {}
        for i in range(plan.toothNum):
            ponticType = read_format('i', fin)
            name = read_str(fin)
            data = ToothPlanData(name, ponticTag=ponticType)
            data.perStepDatas = []
            data.transforms = []
            plan.planData[name] = data
            if ponticType != 0:
                # print(f"[I]   >> Pontic <{name}> type: {ponticType}")
                plan.hasPontic = True
            
            # 缺失牙或拔牙
            if ponticType == 8 or ponticType == 9:
                # 牙齿的初始变换
                # 12*3个float，初始重心和局部坐标
                data.baryCenter_init = np.array(read_format('fff', fin)) # 初始重心
                data.pca_init = np.array(read_format('fffffffff', fin)).reshape(3,3) # 初始x/y/z轴方向
                # 归一化，防止plan数据中存的局部坐标是非归一化数据
                data.pca_init /= (np.linalg.norm(data.pca_init, axis=1)[:,None] + 1e-10)

                # 当前、最终步的重心和局部坐标默认设置成跟初始相同
                data.pca_cur = data.pca_init.copy()
                data.pca_final = data.pca_init.copy()
                data.baryCenter_cur = data.baryCenter_init.copy()
                data.baryCenter_final = data.baryCenter_init.copy()

                # 路径数据，即每一步牙齿的变换
                # 当前牙齿路径个数:
                toothPathNum = read_format('i', fin)
                type_ = 0 if name[0] == 'U' else 1
                stepCount = planStep[type_]
                transformSize = max(1, stepCount)
                
                for j in range(stepCount):
                    if toothPathNum == 0:
                        # 当前牙齿没有移动
                        # print(f"[I]   >> [{name}] {j}: no move")
                        psd = ToothPerStepData()
                        data.perStepDatas.append(psd)
                    elif j >= toothPathNum:
                        # 当前牙齿移动步数小于当前步，当前步的状态应该跟上一步一样
                        lastStepPsd = data.perStepDatas[-1]
                        data.perStepDatas.append(lastStepPsd)
                        data.transforms.append(data.transforms[-1])
                    else:
                        psd = ToothPerStepData()
                        psd.visable = read_format('?', fin) # 当前步是否可见
                        psd.baryCenter = np.array(read_format('fff', fin)) # 当前步的重心
                        psd.axis = np.array(read_format('fffffffff', fin)).reshape(3,3) #  当前步的局部坐标
                        psd.scale = np.array(read_format('fff', fin)) # 当前步的缩放
                        psd.axis /= (np.linalg.norm(psd.axis, axis=1)[:,None] + 1e-10)
                        data.perStepDatas.append(psd)

                        # 根据当前步的重心和局部坐标，生成变换数据
                        data.transforms.append(
                            Transform(r=psd.axis, s=psd.scale, t=psd.baryCenter - data.baryCenter_init)
                        )

                        if j > 0 and actMax[type_] < j and data.transforms[j] != data.transforms[j-1]:
                            actMax[type_] = j

            # 普通牙齿
            else:
                data.baryCenter_init = np.array(read_format('fff', fin)) # 初始重心
                data.pca_init = np.array(read_format('fffffffff', fin)).reshape(3,3) # 初始x/y/z轴方向
                data.mesialDistalWidth = read_format('f', fin) # 牙齿近远中宽度
                # 归一化，防止plan数据中存的局部坐标是非归一化数据
                data.pca_init /= (np.linalg.norm(data.pca_init, axis=1)[:,None] + 1e-10)
                
                data.pca_cur = data.pca_init.copy()
                data.baryCenter_cur = data.baryCenter_init.copy()

                # 路径数据，即每一步牙齿的变换
                # 当前牙齿路径个数 关键位置的个数（包含初始、终末、中间位置）>=2
                toothPathNum, keyFrameNum = read_format('ii', fin)

                # print(f"[I]   >> Tooth <{name}> PathNum: {toothPathNum}, KeyFrameNum: {keyFrameNum}")
                type_ = 0 if name[0] == 'U' else 1
                stepCount = planStep[type_]
                transformSize = max(1, stepCount)
                
                for j in range(stepCount):
                    if toothPathNum == 0:
                        # 当前牙齿没有移动
                        psd = ToothPerStepData()
                        data.perStepDatas.append(psd)
                    elif j >= toothPathNum:
                        # 当前牙齿移动步数小于当前步，当前步的状态应该跟上一步一样
                        lastStepPsd = data.perStepDatas[-1]
                        data.perStepDatas.append(lastStepPsd)
                        data.transforms.append(data.transforms[-1])
                    else:
                        psd = ToothPerStepData()
                        psd.iskeyframe = read_format('?', fin) # 是否为关键位置
                        psd.isOC = read_format('?', fin)   # 是否为过矫正步
                        psd.baryCenter = np.array(read_format('fff', fin)) # 当前步的重心
                        psd.axis = np.array(read_format('fffffffff', fin)).reshape(3,3) #  当前步的局部坐标
                        psd.axis /= (np.linalg.norm(psd.axis, axis=1)[:,None] + 1e-10)

                        data.perStepDatas.append(psd)

                        data.transforms.append(Transform(
                            r=psd.axis, t = psd.baryCenter - data.baryCenter_init
                        ))

        plan.activeStepMax[0] = actMax[0]
        plan.activeStepMax[1] = actMax[1]
        # print('[I] ---- Loaded ----')
    return plan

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

def get_name_from_index(idx):
    name = ''
    if idx <= 7 and idx >= 1:
        name = 'UL' + str(idx)
    if idx <= 14 and idx >= 8:
        name = 'UR' + str(idx - 7)
    if idx <= 21 and idx >= 15:
        name = 'LL' + str(idx - 14)
    if idx <= 28 and idx >= 22:
        name = 'LR' + str(idx - 21)
    return name

def step_from_npy(transFile, rotateFile):
    root = os.getcwd()
    filedir = os.path.join(root, '33216_4')
    fileBin = glob.glob(os.path.join(filedir, '*.bin'))[0]
    filePlan = glob.glob(os.path.join(filedir, '*.plan3'))[0]

    # save_mesh(fileBin, filedir)
    group = loadBin(fileBin)
    plan = loadPlan(filePlan)

    translations = np.load(transFile)
    rotations = np.load(rotateFile)
    stepvs = []
    stepfs = []
    names = []
    
    # every state
    for name, v, f in group:
        if name.startswith('U') or len(name) < 3 or name.startswith('I'):
            continue
        toothPlan = plan.planData[name]
        index = calculate_index_lowjaw(name)
        t0 = translations[0, index]
        r0 = rotations[0, index]
        stepv = []
        stepv.append(v)
        for i in range(translations.shape[0] - 1):
            t2 = translations[i + 1, index]
            r2 = rotations[i + 1, index]
            cur_v = (v - toothPlan.baryCenter_init)
            cur_v = cur_v @ r2 @ r0.T
            cur_v = cur_v + toothPlan.baryCenter_init + t2
            stepv.append(cur_v)
        stepvs.append(stepv)
        stepfs.append(f)
        names.append(name)
    
    return stepvs

def get_near_center(local_points, tooth_idx):
    tooth_name = get_name_from_index(tooth_idx)
    if tooth_name[-2] == 'L':
        idx = np.argmin(local_points[:, 1])
    if tooth_name[-2] == 'R':
        idx = np.argmax(local_points[:, 1])
    return idx

def get_far_center(local_points, tooth_idx):
    tooth_name = get_name_from_index(tooth_idx)
    if tooth_name[-2] == 'L':
        idx = np.argmax(local_points[:, 1])
    if tooth_name[-2] == 'R':
        idx = np.argmin(local_points[:, 1])
    return idx

def get_FAPoint(local_points):
    idx_max = np.argmax(local_points[:, 2])
    idx_min = np.argmin(local_points[:, 2])
    broad_z = local_points[idx_max, 2] - local_points[idx_min, 2]
    mid_z = broad_z / 2
    cal_tmp = local_points[:, 1:]
    cal_tmp[:, 1] = cal_tmp[:, 1] - mid_z
    idx = np.argmin(cal_tmp[:, 0] ** 2 + cal_tmp[:, 1] ** 2)
    #print(local_points[idx])
    return idx

if __name__ == '__main__':
    filedir = 'result/30639'
    fileBin = glob.glob(os.path.join(filedir, '*.bin'))[0]
    fileAtt = glob.glob(os.path.join(filedir, '*.att'))[0]
    filePlan = glob.glob(os.path.join(filedir, '*.plan3'))[0]
    loadPlan(filePlan)
    # save_bin = os.path.join(filedir, 'adjust.bin')
    # loadBin(save_bin)
    # adjustBin(fileBin, save_bin)
    save_mesh(fileBin, filePlan, filedir)
    fileObjs = glob.glob(os.path.join(filedir, '*start.obj'))
    group = loadBin(fileBin)
    plan = loadPlan(filePlan)
    centers = np.zeros(shape=(28, 3))
    FA_points = np.zeros_like(centers)
    near_far_points = np.zeros(shape=(56, 3))
    jawObj = os.path.join(filedir, 'L0.obj')
    for name, v, f in group:
        if name == 'L0':
            mesh = trimesh.Trimesh(vertices=v, faces=f)
            mesh.export(jawObj)
        if name.startswith('U') or len(name) < 3 or name.startswith('I'):
            continue
        idx = calculate_index_lowjaw(name) - 1
        toothplan = plan.planData[name]
        t0 = toothplan.transforms[0].t
        r0 = toothplan.transforms[0].r
        t1 = toothplan.transforms[-1].t
        r1 = toothplan.transforms[-1].r
        v_final = (v - toothplan.baryCenter_init)
        v_final = v_final @ r1 @ r0.T
        v_final = (v_final + toothplan.baryCenter_init + t1)
        centers[idx] = toothplan.baryCenter_init
        local_points = v - toothplan.baryCenter_init
        local_points = local_points @ toothplan.pca_init.T
        FA_idx = get_FAPoint(local_points)
        near_idx = get_near_center(local_points, idx)
        far_idx = get_far_center(local_points, idx)
        FA_point = v_final[FA_idx]
        FA_points[idx] = FA_point
        if name[-2] == 'R':
            near_far_points[2 * idx] = v_final[near_idx]
            near_far_points[2 * idx + 1] = v_final[far_idx]
        if name[-2] == 'L':
            near_far_points[2 * idx] = v_final[far_idx]
            near_far_points[2 * idx + 1] = v_final[near_idx]
        
    np.save('center.npy', centers)
    np.save('FA_points.npy', FA_points)
    np.save('near_far_points_start.npy', near_far_points)

    # save_mesh(fileBin, filePlan, filedir)
    """
    root = os.getcwd()
    filedir = os.path.join(root, '33510_5')
    fileBin = glob.glob(os.path.join(filedir, '*.bin'))[0]
    fileAtt = glob.glob(os.path.join(filedir, '*.att'))[0]
    filePlan = glob.glob(os.path.join(filedir, '*.plan3'))[0]

    save_mesh(fileBin, filePlan, filedir)
    group = loadBin(fileBin)
    att = loadAtt(fileAtt)
    plan = loadPlan(filePlan)

    v1s = []
    fs = []
    v2s = []
    stepvs = []
    stepfs = []
    names = []
    transform_Matrixes = []
    
    # every state
    for name, v, f in group:
        if name.startswith('U') or len(name) < 3 or name.startswith('I'):
            continue
        toothPlan = plan.planData[name]
        t0 = toothPlan.transforms[0].t
        r0 = toothPlan.transforms[0].r
        stepv = []
        stepv.append(v)
        transform_Matrix = []
        for i in range(len(toothPlan.transforms) - 1):
            t1 = toothPlan.transforms[i].t
            r1 = toothPlan.transforms[i].r
            t2 = toothPlan.transforms[i + 1].t
            r2 = toothPlan.transforms[i + 1].r
            rotate_Matrix = r2 @ r1.T
            cur_v = (v - toothPlan.baryCenter_init)
            cur_v = cur_v @ r2 @ r0.T
            cur_v = cur_v + toothPlan.baryCenter_init + t2
            stepv.append(cur_v)
        stepvs.append(stepv)
        stepfs.append(f)
        names.append(name)

    transFile = 'translation.npy'
    rotateFile = 'rotations.npy'
    stepvs_other = step_from_npy(transFile, rotateFile)

    # final state
    for name, v, f in group:
#        print(plan.planData.keys())
        if name.startswith('U') or len(name) < 3 or name.startswith('I'):
            continue
        toothPlan = plan.planData[name]
        t0 = toothPlan.transforms[0].t
        r0 = toothPlan.transforms[0].r
        t1 = toothPlan.transforms[-1].t
        r1 = toothPlan.transforms[-1].r
        v_final = (v - toothPlan.baryCenter_init)
        v_final = v_final @ r1 @ r0.T
        v_final = (v_final + toothPlan.baryCenter_init + t1)
        v1s.append(v)
        v2s.append(v_final)
        fs.append(f)
    """
    # v1s, fs: 排齐前的下牙（L）
    # v2s, fs: 排齐后的下牙（L）


