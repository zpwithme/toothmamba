训练流程：
- python run.py
- 主要参数在run.py里改：
    - --model，设置为target_predictor，训练目标位预测模型；设置为process_predictor，训练路径规划模型；
    - --use_bone，是否使用骨数据；
    - --log_dir，ckpt保存路径；
    - 91行有一个gpus=...，可以修改使用的显卡；
    - 训练启动函数为runner.fit(experiment, datamodule=data)，如果要从ckpt开始，使用runner.fit(experiment, ckpt_path=ckpt_path, datamodule=data)