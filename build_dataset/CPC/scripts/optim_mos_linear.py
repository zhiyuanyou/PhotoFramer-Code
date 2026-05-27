
import os
import json
import numpy as np
import torch
import torch.nn as nn
import time
from datetime import datetime, timedelta
from concurrent.futures import ThreadPoolExecutor, as_completed
from queue import Queue

from copy import deepcopy
from torch.optim import LBFGS, Adam
from torch.optim.lr_scheduler import CosineAnnealingLR


class ScoreModel(nn.Module):
    def __init__(self, p1_obs, p2_obs, gamma, num_best, beta):
        super().__init__()
        self.p1_obs = p1_obs
        self.p2_obs = p2_obs
        self.gamma = gamma
        self.num_best = num_best
        self.beta = beta
        self.score = nn.Parameter(p1_obs + 3 * p2_obs)

    def forward(self):
        # stage‑1
        p1_pred = torch.sigmoid(self.score)

        # stage‑2
        logits = self.gamma * self.score
        logits = logits - logits.max()
        prob = torch.softmax(logits, dim=0)
        p2_pred = torch.clamp(prob * self.num_best, max=1.0)

        loss1 = torch.sum((p1_pred - self.p1_obs) ** 2)
        loss2 = torch.sum((p2_pred - self.p2_obs) ** 2)
        return loss1 + self.beta * loss2, p1_pred, p2_pred


def optimize_lbfgs(model, lr=1.0, max_epochs=10, tol=1e-2):
    opt = LBFGS(model.parameters(), lr=lr, max_iter=200, history_size=10)
    cache = {"p1": None, "p2": None}

    def closure():
        opt.zero_grad()
        loss, p1_pred, p2_pred = model()
        cache["p1"], cache["p2"] = p1_pred, p2_pred
        loss.backward()
        return loss

    final_loss = None
    for epoch in range(max_epochs):
        loss = opt.step(closure)
        final_loss = loss.item()
        if final_loss < tol:
            break

    p1_pred = cache["p1"].detach().numpy()
    p2_pred = cache["p2"].detach().numpy()
    return model.score.detach().numpy(), final_loss, p1_pred, p2_pred


def optimize_adam(model, lr=2e-3, max_epochs=5_000, beta=0.9, tol=1e-2):
    opt = Adam(model.parameters(), lr=lr, betas=(beta, 0.999))
    sched = CosineAnnealingLR(opt, T_max=max_epochs, eta_min=1e-6)

    final_loss = None
    for epoch in range(max_epochs):
        opt.zero_grad()
        loss, p1_pred, p2_pred = model()
        loss.backward()
        opt.step()
        sched.step()
        final_loss = loss.item()

        if final_loss < tol:
            break

    p1_pred = p1_pred.detach().numpy()
    p2_pred = p2_pred.detach().numpy()
    return model.score.detach().numpy(), final_loss, p1_pred, p2_pred


def optimize(p1_np, p2_np, beta, gamma, num_best):
    p1_obs = torch.tensor(p1_np, dtype=torch.float32)
    p2_obs = torch.tensor(p2_np, dtype=torch.float32)

    # ---- 1. LBFGS ----
    model_lbfgs = ScoreModel(p1_obs, p2_obs, gamma, num_best, beta)
    score_lbfgs, loss_lbfgs, p1_pred_lbfgs, p2_pred_lbfgs = optimize_lbfgs(model_lbfgs)

    # ---- 2. Adam ----
    score_adam, loss_adam, p1_pred_adam, p2_pred_adam = None, None, None, None
    if loss_lbfgs > 0.5:
        model_adam = ScoreModel(p1_obs, p2_obs, gamma, num_best, beta)
        score_adam, loss_adam, p1_pred_adam, p2_pred_adam = optimize_adam(model_adam)
    if loss_adam is not None:
        print(f"LBFGS loss: {loss_lbfgs:.6f}, Adam loss: {loss_adam:.6f}")
    else:
        print(f"LBFGS loss: {loss_lbfgs:.6f}, Adam loss: N/A")

    return (
        score_lbfgs, loss_lbfgs, p1_pred_lbfgs, p2_pred_lbfgs,
        score_adam, loss_adam, p1_pred_adam, p2_pred_adam,
    )


def process_single_file(args):
    """Process a single file"""
    fname, input_dir, save_dir, progress_queue = args
    save_path = os.path.join(save_dir, os.path.basename(fname) + ".json")
    if os.path.exists(save_path):
        print(f"File {save_path} already exists")
        return fname, 0, True, None
    
    try:
        file_start_time = time.time()
        
        with open(os.path.join(input_dir, fname), "r", encoding="utf-8") as f:
            data = json.loads(json.loads(f.read()))

        scores = np.asarray(data["scores"])          # 6 × 24
        scores_stage1 = deepcopy(scores)
        scores_stage1[scores_stage1 >= 1.0] = 1.0
        scores_stage2 = deepcopy(scores)
        scores_stage2[scores_stage2 <= 1.0] = 0.0
        scores_stage2[scores_stage2 >= 2.0] = 1.0

        p1 = scores_stage1.mean(axis=0)              # (24,)
        p2 = scores_stage2.mean(axis=0)              # (24,)

        (
            score_lbfgs, loss_lbfgs, p1_pred_lbfgs, p2_pred_lbfgs,
            score_adam, loss_adam, p1_pred_adam, p2_pred_adam,
        ) = optimize(
            p1_np=p1,
            p2_np=p2,
            beta=2.0,
            gamma=2.0,
            num_best=3,
        )

        meta = {
            "p1": p1.tolist(),
            "p2": p2.tolist(),
            "score_lbfgs": score_lbfgs.tolist(),
            "loss_lbfgs": loss_lbfgs,
            "p1_pred_lbfgs": p1_pred_lbfgs.tolist(),
            "p2_pred_lbfgs": p2_pred_lbfgs.tolist(),
            "score_adam": score_adam.tolist() if score_adam is not None else None,
            "loss_adam": loss_adam if loss_adam is not None else None,
            "p1_pred_adam": p1_pred_adam.tolist() if p1_pred_adam is not None else None,
            "p2_pred_adam": p2_pred_adam.tolist() if p2_pred_adam is not None else None,
        }

        with open(save_path, "w", encoding="utf-8") as fw:
            fw.write(json.dumps(meta, indent=2))
        
        file_time = time.time() - file_start_time

        # Put progress info in queue for thread-safe progress reporting
        progress_queue.put((fname, file_time, True))  # True = success
        
        return fname, file_time, True, None
        
    except Exception as e:
        error_msg = str(e)
        progress_queue.put((fname, 0, False, error_msg))  # False = error
        return fname, 0, False, error_msg


if __name__ == "__main__":    
    max_workers = 8
    print(f"Using {max_workers} threads")

    input_dir = "../CollectedAnnotationsRaw"
    save_dir = "../mos_pred_linear"
    os.makedirs(save_dir, exist_ok=True)

    # Get list of files to process
    files_to_process = [fname for fname in os.listdir(input_dir) 
                       if fname.endswith(".txt") and not fname.startswith("._")]
    total_files = len(files_to_process)
    
    print(f"Found {total_files} files to process")
    print(f"Started at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 80)
    
    start_time = time.time()
    completed_files = 0
    progress_queue = Queue()
    
    # Prepare arguments for each file (no GPU assignment needed)
    file_args = []
    for fname in files_to_process:
        file_args.append((fname, input_dir, save_dir, progress_queue))
    
    # Use ThreadPoolExecutor for parallel processing
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        # Submit all tasks
        future_to_file = {executor.submit(process_single_file, args): args[0] for args in file_args}
        
        # Process completed tasks and show progress
        for future in as_completed(future_to_file):
            try:
                fname, file_time, success, error = future.result()
                completed_files += 1
                
                elapsed_total = time.time() - start_time
                progress = completed_files / total_files
                
                if completed_files > 1:
                    # Simple average calculation
                    avg_time_per_file = elapsed_total / completed_files
                    remaining_files = total_files - completed_files
                    estimated_remaining_time = remaining_files * avg_time_per_file
                    estimated_completion = datetime.now() + timedelta(seconds=estimated_remaining_time)
                    
                    # Calculate actual completion rate for display
                    actual_rate = completed_files / elapsed_total
                    
                    status = "✓" if success else "✗"
                    print(f"{status} [{completed_files:3d}/{total_files}] {fname:<30} | "
                          f"File: {file_time:6.1f}s | "
                          f"Rate: {actual_rate:4.2f}f/s | "
                          f"Progress: {progress*100:5.1f}% | "
                          f"ETA: {estimated_completion.strftime('%H:%M:%S')} "
                          f"({estimated_remaining_time/3600:.1f}h)")
                else:
                    status = "✓" if success else "✗"
                    print(f"{status} [{completed_files:3d}/{total_files}] {fname:<30} | "
                          f"File: {file_time:6.1f}s | "
                          f"Progress: {progress*100:5.1f}%")
                
                if not success and error:
                    print(f"    Error: {error}")
                    
            except Exception as e:
                print(f"Unexpected error processing {future_to_file[future]}: {e}")
                completed_files += 1
    
    total_time = time.time() - start_time
    print("=" * 80)
    print(f"Completed at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"Total time: {total_time:.1f}s ({total_time/60:.1f} minutes)")
    print(f"Average time per file: {total_time/total_files:.1f}s")
    print(f"Processed with {max_workers} threads on single GPU")
