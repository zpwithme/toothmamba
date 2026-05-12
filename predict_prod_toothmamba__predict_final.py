from experiment import TargetPredictor
from inference.fps import data_process
import torch
from utils import save_result
from pytorch3d.transforms import axis_angle_to_matrix
import math
import os
import sys

CKPT_PATH = os.path.join(
    '/mnt/mydisk1/pzh/toothmamba/log/Predictor/version_2047',
    'checkpoints',
    'epoch=37-step=34200.ckpt'
)

def adjust_by_std(mean, std):
    lower_bound = mean - std
    upper_bound = mean + std
    condition = torch.logical_and(lower_bound < 0, upper_bound > 0)
    all_condition = condition.all(dim=-1, keepdim=True)
    sample_matrix = torch.where(
        all_condition,
        torch.tensor(0.0, device=mean.device, dtype=mean.dtype),
        mean,
    )
    return sample_matrix


def adjust_frontAndback_by_std(mean, std):
    front_mean = mean[:, :, :, :3]
    back_mean = mean[:, :, :, 3:]
    front_std = std[:, :, :, :3]
    back_std = std[:, :, :, 3:]
    sample_front = adjust_by_std(front_mean, front_std)
    sample_back = adjust_by_std(back_mean, back_std)
    return torch.cat((sample_front, sample_back), dim=-1)

def adjust_std_auto(mean, std):
    if mean.shape[-1] == 6:
        return adjust_frontAndback_by_std(mean, std)
    else:
        return adjust_by_std(mean, std)

def enforce_min_step(trans, rot, predictor, trans_thresh_mm=0.2, rot_thresh_deg=1.0):
    step_trans = float(getattr(predictor.args, 'trans_threshold', 1.0) or 1.0)
    step_rot = float(getattr(predictor.args, 'rotate_threshold', 1.0) or 1.0)
    trans_min_mag = trans_thresh_mm / step_trans
    rad_thresh = (rot_thresh_deg * math.pi / 180.0) / step_rot

    if trans.shape[-1] == 6:
        f_t = trans[:, :, :, :3]
        b_t = trans[:, :, :, 3:]
        f_r = rot[:, :, :, :3]
        b_r = rot[:, :, :, 3:]

        f_t = torch.where(torch.norm(f_t, dim=-1, keepdim=True) >= trans_min_mag, f_t, torch.zeros_like(f_t))
        b_t = torch.where(torch.norm(b_t, dim=-1, keepdim=True) >= trans_min_mag, b_t, torch.zeros_like(b_t))
        f_r = torch.where(torch.norm(f_r, dim=-1, keepdim=True) >= rad_thresh, f_r, torch.zeros_like(f_r))
        b_r = torch.where(torch.norm(b_r, dim=-1, keepdim=True) >= rad_thresh, b_r, torch.zeros_like(b_r))

        trans_out = torch.cat((f_t, b_t), dim=-1)
        rot_out = torch.cat((f_r, b_r), dim=-1)
        return trans_out, rot_out
    else:
        t = trans
        r = rot
        t = torch.where(torch.norm(t, dim=-1, keepdim=True) >= trans_min_mag, t, torch.zeros_like(t))
        r = torch.where(torch.norm(r, dim=-1, keepdim=True) >= rad_thresh, r, torch.zeros_like(r))
        return t, r


def _summarize_tensor(name, t):
    try:
        x = t.detach().float().cpu()
    except Exception:
        print(f"{name}: <unable to detach/cpu>")
        return
    shape = tuple(x.shape)
    mean = float(x.mean()) if x.numel() > 0 else 0.0
    abs_mean = float(x.abs().mean()) if x.numel() > 0 else 0.0
    abs_max = float(x.abs().max()) if x.numel() > 0 else 0.0
    nonzero = float((x != 0).float().mean()) if x.numel() > 0 else 0.0
    print(f"{name}: shape={shape}, mean={mean:.6f}, abs_mean={abs_mean:.6f}, abs_max={abs_max:.6f}, nonzero_ratio={nonzero:.2%}")


@torch.no_grad()
def predict_planfile(
    fileBin,
    filePlan,
    FPS_Sample_Num=512,
    steps=32, 
    save_path=None,
    std_filter=False,
    device=None,
    debug=True,
):
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    predictor = TargetPredictor.load_from_checkpoint(CKPT_PATH).to(device).eval()

    ToothPoints, start_center, start_pca, end_center, end_pca = data_process(
        fileBin, filePlan, FPS_Sample_Num
    )

    input_center = (
        torch.tensor(start_center, dtype=torch.float32, device=device)
        .unsqueeze(0)
        .repeat(steps + 1, 1, 1)
        .unsqueeze(0)
    )
    input_pca = (
        torch.tensor(start_pca, dtype=torch.float32, device=device)
        .unsqueeze(0)
        .repeat(steps + 1, 1, 1)
        .unsqueeze(0)
    )
    input_center[:, -1, :, :] = torch.tensor(
        end_center, dtype=torch.float32, device=device
    ).unsqueeze(0)
    input_pca[:, -1, :, :] = torch.tensor(
        end_pca, dtype=torch.float32, device=device
    ).unsqueeze(0)

    raw_tooth = torch.tensor(ToothPoints, dtype=torch.float32, device=device).unsqueeze(0)


    bidir = getattr(predictor, 'bidirection_predict', False)
    provide_final = getattr(predictor, 'provide_final_state', True)


    B, T, N, C = raw_tooth.shape

    raw_tooth_norm = raw_tooth - input_center[:, 0, :, :].unsqueeze(2)
    scale = torch.max(torch.sqrt(torch.sum(torch.square(raw_tooth_norm), dim=-1)), dim=-1)[0]
    raw_tooth_norm = raw_tooth_norm / (scale.unsqueeze(-1).expand(-1, -1, N).unsqueeze(-1) + 1e-6)
    raw_tooth_t = raw_tooth.transpose(-1, -2)
    raw_tooth_norm_t = raw_tooth_norm.transpose(-1, -2).view(-1, C, N)


    start_state = predictor.get_input_state(input_center, input_pca)
    if provide_final:
        if bidir:
            final_state = torch.flip(start_state, dims=[1])
        else:
            final_state = predictor.get_final_state(
                torch.tensor(end_center, dtype=torch.float32, device=device).unsqueeze(0),
                torch.tensor(end_pca, dtype=torch.float32, device=device).unsqueeze(0),
                start_state.shape[1],
            )
        start_state = torch.concatenate((start_state, final_state), dim=-1)
    state_embedding, tooth_embedding, tooth_point_embedding = predictor.model(start_state, raw_tooth_norm_t)

    out = predictor.predictor(raw_tooth_t, state_embedding, tooth_embedding, tooth_point_embedding, input_center[:, 0, :, :])
    if isinstance(out, (list, tuple)) and len(out) >= 5:
        _, _, _, _, pred_steps = out[:5]
    else:
        raise RuntimeError("Loaded predictor does not return pred_steps; please use a checkpoint that supports step prediction.")
    total_steps = int(pred_steps[0, 0, 0].item())
    if bidir and (total_steps % 2 != 0):
        total_steps += 1
    if debug:
        print(f"pred_steps(total) = {total_steps} (bidir={bidir}, provide_final={provide_final})")


    if bidir:
     
        if total_steps <= input_center.shape[1]:
            input_center = input_center[:, :total_steps, :, :]
            input_pca = input_pca[:, :total_steps, :, :]
        else:
            repeat_num = int(total_steps - input_center.shape[1])
            fill_c = input_center[:, -1:, :, :].repeat(1, repeat_num, 1, 1)
            fill_r = input_pca[:, -1:, :, :].repeat(1, repeat_num, 1, 1)
            input_center = torch.cat([input_center, fill_c], dim=1)
            input_pca = torch.cat([input_pca, fill_r], dim=1)
      
        input_center[:, -1, :, :] = torch.tensor(end_center, dtype=torch.float32, device=device).unsqueeze(0)
        input_pca[:, -1, :, :] = torch.tensor(end_pca, dtype=torch.float32, device=device).unsqueeze(0)

        for i in range(total_steps - 1):
            
            start_state = predictor.get_input_state(input_center, input_pca)
            if provide_final:
                final_state = torch.flip(start_state, dims=[1])
                start_state = torch.concatenate((start_state, final_state), dim=-1)
            state_embedding, tooth_embedding, tooth_point_embedding = predictor.model(start_state, raw_tooth_norm_t)
            out = predictor.predictor(raw_tooth_t, state_embedding, tooth_embedding, tooth_point_embedding, input_center[:, 0, :, :])
            trans_mean, rot_mean, trans_std, rot_std = out[:4]
            if debug:
                _summarize_tensor(f"step[{i}] trans_mean (bidir)", trans_mean[:, i, :, :])
                _summarize_tensor(f"step[{i}] rot_mean   (bidir)",  rot_mean[:, i, :, :])
            if std_filter:
                trans_mean = adjust_std_auto(trans_mean, trans_std)
                rot_mean = adjust_std_auto(rot_mean, rot_std)
            trans_mean, rot_mean = enforce_min_step(trans_mean, rot_mean, predictor, 0.2, 1.0)
            input_center, input_pca = predictor.bidirection_step(
                trans_mean, rot_mean, input_center, input_pca, i
            )
    else:

        input_center = (
            torch.tensor(start_center, dtype=torch.float32, device=device)
            .unsqueeze(0) 
            .unsqueeze(1) 
        )
        input_pca = (
            torch.tensor(start_pca, dtype=torch.float32, device=device)
            .unsqueeze(0)
            .unsqueeze(1)
        )
     
        for s in range(total_steps):
         
            start_state = predictor.get_input_state(input_center, input_pca)
            if provide_final:
                final_state = predictor.get_final_state(
                    torch.tensor(end_center, dtype=torch.float32, device=device).unsqueeze(0),
                    torch.tensor(end_pca, dtype=torch.float32, device=device).unsqueeze(0),
                    start_state.shape[1],
                )
                start_state = torch.concatenate((start_state, final_state), dim=-1)
            state_embedding, tooth_embedding, tooth_point_embedding = predictor.model(start_state, raw_tooth_norm_t)
            out = predictor.predictor(raw_tooth_t, state_embedding, tooth_embedding, tooth_point_embedding, input_center[:, 0, :, :])
            trans_mean, rot_mean, trans_std, rot_std = out[:4]
            if debug:
                _summarize_tensor(f"step[{s}] trans_mean", trans_mean[:, -1, :, :])
                _summarize_tensor(f"step[{s}] rot_mean  ", rot_mean[:, -1, :, :])
            if std_filter:
                trans_mean = adjust_std_auto(trans_mean, trans_std)
                rot_mean = adjust_std_auto(rot_mean, rot_std)
            trans_mean, rot_mean = enforce_min_step(trans_mean, rot_mean, predictor, 0.15, 0.1)
            next_center, next_pca = predictor.get_next_step_trans(
                input_center[:, -1, :, :], input_pca[:, -1, :, :], trans_mean[:, -1, :, :], rot_mean[:, -1, :, :]
            )
            if debug:
                delta_c = (next_center - input_center[:, -1, :, :]).detach().float().cpu()
                delta_r = (next_pca - input_pca[:, -1, :, :]).detach().float().cpu()
                print(f"  delta_center L2 mean={float(delta_c.norm(dim=-1).mean()):.6f}, max={float(delta_c.norm(dim=-1).max()):.6f}")
                print(f"  delta_pca    L2 mean={float(delta_r.norm(dim=-1).mean()):.6f}, max={float(delta_r.norm(dim=-1).max()):.6f}")
            input_center = torch.concatenate((input_center, next_center.unsqueeze(1)), dim=1)
            input_pca = torch.concatenate((input_pca, next_pca.unsqueeze(1)), dim=1)

    pred_trans = input_center - input_center[:, 0, :, :].unsqueeze(1)
    pred_rot = axis_angle_to_matrix(input_pca)

    if save_path is not None:
        save_result(filePlan, save_path, pred_trans[0], pred_rot[0])

    return pred_trans[0, 1:, :, :], pred_rot[0, 1:, :, :, :]


if __name__ == "__main__":
    if len(sys.argv) < 4:
        print(
            "usage: python predict.py model.bin plan.plan3 out.plan3 [steps] [fps]"
        )
        sys.exit(1)

    fileBin = sys.argv[1]
    filePlan = sys.argv[2]
    outPlan = sys.argv[3]
    steps = int(sys.argv[4]) if len(sys.argv) > 4 else 32
    fpsn = int(sys.argv[5]) if len(sys.argv) > 5 else 512

    predict_planfile(fileBin, filePlan, FPS_Sample_Num=fpsn, steps=steps, save_path=outPlan)
    print("Done.")

'''
python /mnt/mydisk1/pzh/toothmamba/predict_prod_toothmamba.py "/mnt/mydisk1/pzh/auto_tooth_arrangement-master/dataset/2024-05-29_Train_AutoPlan_03/4217_28008/4217_28008_0_m.bin" "/mnt/mydisk1/pzh/auto_tooth_arrangement-master/dataset/2024-05-29_Train_AutoPlan_03/4217_28008/4217_28008_0_2_1.plan3" "/mnt/mydisk1/pzh/toothmamba/example/predict_28008.plan3"
python predict_prod_toothmamba.py ./57576_7483/57576_7483_0_m.bin ./57576_7483/57576_7483_0_1_1.plan3 ./example/predict_57576.plan3
'''