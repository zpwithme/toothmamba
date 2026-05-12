# 终末位预测脚本说明

## 文件
- `predict_target_position.py` - 新的终末位预测脚本

## 主要修改点

### 1. 模型类型变更
- **原脚本**: 使用 `ProcessPredictor` - 预测每一步的增量移动
- **新脚本**: 使用 `TargetPredictor` - 直接预测从初始位到终末位的总体变换

### 2. 输入输出差异

#### ProcessPredictor (原脚本)
```python
# 输入: 初始位 + 终末位信息
# 输出: 每一步的增量 (trans_mean, rot_mean, trans_std, rot_std, pred_steps)
# 需要自回归推理多步
```

#### TargetPredictor (新脚本)
```python
# 输入: 初始位的牙齿点云 + 初始位姿态
# 输出: 直接到终末位的平移和旋转 (pred_trans, pred_rot)
# 一次前向传播即可
```

### 3. 数据处理流程

```python
# 1. 加载数据
ToothPoints, start_center, start_pca, end_center, end_pca = data_process(fileBin, filePlan, FPS_Sample_Num)

# 2. 归一化（与训练时一致）
raw_tooth_norm = raw_tooth - input_center.unsqueeze(2)
scale = torch.max(torch.sqrt(torch.sum(torch.square(raw_tooth_norm), dim=-1)), dim=-1)[0]
raw_tooth_norm = raw_tooth_norm / (scale.unsqueeze(-1).expand(-1, -1, N).unsqueeze(-1) + 1e-6)

# 3. 编码
start_state = predictor.get_input_state(input_center, input_pca)  # 拼接center和pca
state_embedding, tooth_embedding, tooth_point_embedding = predictor.model(start_state, raw_tooth_norm)

# 4. 预测
pred_trans, pred_rot = predictor.predictor(raw_tooth, state_embedding, tooth_embedding, tooth_point_embedding)
```

### 4. 关键代码对比

#### 原脚本 (ProcessPredictor)
```python
# 需要循环多步
for i in range(total_steps - 1):
    start_state = predictor.get_input_state(input_center, input_pca)
    final_state = torch.flip(start_state, dims=[1])
    start_state = torch.concatenate((start_state, final_state), dim=-1)
    
    state_embedding, tooth_embedding, tooth_point_embedding = predictor.model(start_state, raw_tooth_norm_t)
    trans_mean, rot_mean, trans_std, rot_std, pred_steps = predictor.predictor(...)
    
    # 更新状态
    input_center, input_pca = predictor.bidirection_step(trans_mean, rot_mean, input_center, input_pca, i)
```

#### 新脚本 (TargetPredictor)
```python
# 一次前向传播
start_state = predictor.get_input_state(input_center, input_pca)
state_embedding, tooth_embedding, tooth_point_embedding = predictor.model(start_state, raw_tooth_norm)
pred_trans, pred_rot = predictor.predictor(raw_tool, state_embedding, tooth_embedding, tooth_point_embedding)
```

### 5. 输出格式

TargetPredictor的输出：
- `pred_trans`: (B, T, 3) - 每颗牙齿的平移向量
- `pred_rot`: (B, T, 4) - 每颗牙齿的旋转（quaternion格式）

需要转换为旋转矩阵保存：
```python
pred_rot_matrix = axis_angle_to_matrix(pred_rot)  # (B, T, 3, 3)
```

## 使用方法

### 批量处理模式
```bash
python predict_target_position.py
```
会自动处理 `/home/pzh/ToothMamba/toothmamba/cases/without_bone` 目录下的所有案例

### 单文件处理模式
```bash
python predict_target_position.py <model.bin> <plan.plan3> [output.plan3] [fps_num]
```

示例：
```bash
python predict_target_position.py \
    /home/pzh/ToothMamba/toothmamba/cases/without_bone/20251122134007/model.bin \
    /home/pzh/ToothMamba/toothmamba/cases/without_bone/20251122134007/plan.plan3 \
    /home/pzh/ToothMamba/toothmamba/cases/without_bone/20251122134007/predicted.plan3 \
    512
```

## 配置

在脚本开头修改以下配置：

```python
# 权重路径
CKPT_PATH = '/home/pzh/ToothMamba/toothmamba/log/TargetPredictor/version_35/checkpoints/epoch=15-step=6576.ckpt'

# 案例目录
CASE_DIR = '/home/pzh/ToothMamba/toothmamba/cases/without_bone'
```

## 注意事项

1. **模型输入**: TargetPredictor不需要终末位信息作为条件，只需要初始位
2. **归一化**: 必须与训练时保持一致的归一化方式
3. **旋转格式**: 训练时使用quaternion，保存时需要转换为旋转矩阵
4. **Mask处理**: 需要正确处理缺失牙齿的mask

## 与训练代码的对应关系

参考 `experiment.py` 中的 `TargetPredictor` 类：

- `training_step`: 展示了数据的处理流程
- `get_input_state`: 拼接center和pca作为状态输入
- `forward`: 展示了完整的前向传播流程

训练时的数据格式（来自 `TargetTeethDataset`）：
```python
return raw_points, raw_points_per_tooth, target_trans_tensors, target_rot_tensors, center, pca, patient_id
```

其中：
- `raw_points`: (T, 3, N) - 原始牙齿点云
- `target_trans_tensors`: (T, 3) - 目标平移
- `target_rot_tensors`: (T, 4) - 目标旋转（quaternion）
- `center`: (T, 3) - 初始重心
- `pca`: (T, 4) - 初始姿态（quaternion）
