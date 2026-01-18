import os
import time
import copy
import random
import itertools
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset, Subset
from sklearn.model_selection import KFold
from sklearn.metrics import auc, roc_curve, precision_recall_curve, average_precision_score
from termcolor import colored

from model_inverse_transform_sampling import ATSFormer

# ---------------- Device ----------------
os.environ["CUDA_VISIBLE_DEVICES"] = "0"
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# -------------------- Encoding function --------------------
def encode_sequence_1mer(sequences, max_seq):
    k = 1
    overlap = False
    all_kmer = [''.join(p) for p in itertools.product(['A', 'T', 'C', 'G', '-'], repeat=k)]
    kmer_dict = {all_kmer[i]: i for i in range(len(all_kmer))}
    encoded_sequences = []
    if overlap:
        max_length = max_seq - k + 1
    else:
        max_length = max_seq // k
    for seq in sequences:
        encoded_seq = []
        start_site = len(seq) // 2 - max_length // 2
        for i in range(start_site, start_site + max_length, k):
            if i < 0 or i + k > len(seq):
                encoded_seq.append(kmer_dict['-'])
            else:
                encoded_seq.append(kmer_dict.get(seq[i:i + k], kmer_dict['-']))
        # pad/truncate to max_length
        if len(encoded_seq) < max_length:
            encoded_seq = encoded_seq + [0] * (max_length - len(encoded_seq))
        else:
            encoded_seq = encoded_seq[:max_length]
        encoded_sequences.append(encoded_seq)
    return np.array(encoded_sequences)


# -------------------- Save log --------------------
def to_log(log, params):
    out_dir = f"results/AtoI/ITS"
    os.makedirs(out_dir, exist_ok=True)
    with open(
        os.path.join(out_dir, f"seed{params['seed']}-seq_len{params['seq_len']}-keep_k{params['keep_k']}-data_type{params['data_type']}.log"),

        "a+"
    ) as f:
        f.write(log + '\n')


# -------------------- Metrics --------------------
def caculate_metric(pred_prob, label_pred, label_real):
    test_num = len(label_real)
    tp = fp = tn = fn = 0
    for index in range(test_num):
        if label_real[index] == 1:
            if label_pred[index] == 1:
                tp += 1
            else:
                fn += 1
        else:
            if label_pred[index] == 0:
                tn += 1
            else:
                fp += 1

    ACC = (tp + tn) / test_num if test_num > 0 else 0
    SE = tp / (tp + fn) if (tp + fn) > 0 else 0
    SP = tn / (tn + fp) if (tn + fp) > 0 else 0
    MCC = (tp * tn - fp * fn) / np.sqrt(
        (tp + fp) * (tp + fn) * (tn + fp) * (tn + fn)
    ) if (tp + fp) * (tp + fn) * (tn + fp) * (tn + fn) > 0 else 0
    try:
        FPR, TPR, _ = roc_curve(label_real, pred_prob, pos_label=1)
        AUC = auc(FPR, TPR)
    except Exception:
        AUC = 0
    BACC = 0.5 * SE + 0.5 * SP
    return [ACC, BACC, SE, SP, MCC, AUC]


def evaluate(data_iter, net):
    net.eval()
    pred_prob, label_pred, label_real = [], [], []
    with torch.no_grad():
        for data, labels in data_iter:
            data, labels = data.to(device), labels.to(device)
            output = net(data)
            probs = F.softmax(output, dim=1)
            pred_prob += probs[:, 1].cpu().tolist()
            label_pred += output.argmax(dim=1).cpu().tolist()
            label_real += labels.cpu().tolist()
    return caculate_metric(pred_prob, label_pred, label_real)


# -------------------- Training function --------------------
def train_model(train_loader, valid_loader, params, fold):
    model = ATSFormer(
        d_model=64,
        n_head=8,
        num_layers=6,
        keep_k=params['keep_k'],
        num_classes=2,
        vocab_size=5,
        max_len=params['seq_len']
    ).to(device)

    opt = optim.Adam(model.parameters(), lr=params['lr'])
    criterion = nn.CrossEntropyLoss()
    best_acc, best_model = 0, None
    patience, no_improve = params['patience'], 0

    for epoch in range(params['epoch']):
        model.train()
        losses = []
        t0 = time.time()
        for seq, label in train_loader:
            seq, label = seq.to(device), label.to(device)
            logits = model(seq)
            loss = criterion(logits, label)
            opt.zero_grad()
            loss.backward()
            opt.step()
            losses.append(loss.item())

        valid_perf = evaluate(valid_loader, model)
        acc = valid_perf[0]

        log = f"\nFold {fold} | Epoch {epoch+1} | Loss: {np.mean(losses):.5f} | Val ACC: {acc:.4f} | Time: {time.time()-t0:.1f}s"
        print(log)
        to_log(log, params)

        if acc > best_acc:
            best_acc = acc
            # save a CPU-copy to avoid GPU memory pinning issues
            best_model = copy.deepcopy(model).cpu()
            no_improve = 0
        else:
            no_improve += 1
            if no_improve > patience:
                print(f"Fold {fold}: Early stopping.")
                break

    # move best_model back to device for evaluation (if found)
    if best_model is not None:
        best_model.to(device)
    else:
        best_model = model
    return best_model


# -------------------- Data loading --------------------
def read_fasta(file):
    seq, label = [], []
    with open(file) as f:
        cur_label = None
        for line in f:
            line = line.strip()
            if line.startswith(">"):
                parts = line.split("|")
                cur_label = int(parts[1]) if len(parts) >= 2 else 0
            else:
                seq.append(line.replace("U", "T"))
                label.append(cur_label)
    return seq, label


# -------------------- K-fold cross-validation --------------------
def kfold_training(params):
    # perform K-fold splitting
    all_x, all_y = read_fasta(f"data/A-to-I/all_ref.fasta")

    all_x = encode_sequence_1mer(all_x, params['seq_len'])
    all_y = np.array(all_y)
    dataset = TensorDataset(torch.tensor(all_x, dtype=torch.long), torch.tensor(all_y, dtype=torch.long))

    kf = KFold(n_splits=params['k_folds'], shuffle=True, random_state=params['seed'])

    all_results = []
    fold = 1
    for train_idx, valid_idx in kf.split(all_x):
        print(f"\n===== Fold {fold}/{params['k_folds']} =====")
        train_loader = DataLoader(Subset(dataset, train_idx), batch_size=params['batch_size'], shuffle=True)
        valid_loader = DataLoader(Subset(dataset, valid_idx), batch_size=params['batch_size'], shuffle=False)
        print(
            f"Train size: {len(train_loader.dataset)}, "
            f"Valid size: {len(valid_loader.dataset)}"
        )
        best_model = train_model(train_loader, valid_loader, params, fold)
        fold_perf = evaluate(valid_loader, best_model)
        print(f"Fold {fold} performance: {fold_perf}")
        to_log(f"Fold {fold} performance: {fold_perf}", params)
        all_results.append(fold_perf)
        fold += 1

    all_results = np.array(all_results)
    mean_results = all_results.mean(axis=0)
    std_results = all_results.std(axis=0)
    print("\n===== K-Fold Performance Summary =====")
    print("[ACC, BACC, SE, SP, MCC, AUC]")
    for i, name in enumerate(["ACC", "BACC", "SE", "SP", "MCC", "AUC"]):
        print(f"{name}: {mean_results[i]:.4f} ± {std_results[i]:.4f}")

    to_log(f"K-Fold Mean: {mean_results.tolist()}", params)
    to_log(f"K-Fold Std:  {std_results.tolist()}", params)


# -------------------- main --------------------
def main():
    params = {
        'lr': 0.001,
        'batch_size': 64,
        'epoch': 100,
        'seq_len': 501,
        'seed': 0,
        'patience': 10,
        'data_type': "AtoI",
        'keep_k': 256,   # Number of ITS reserved tokens
        'k_folds': 5
    }

    # reproducibility
    torch.manual_seed(params['seed'])
    torch.cuda.manual_seed_all(params['seed'])
    np.random.seed(params['seed'])
    random.seed(params['seed'])
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    kfold_training(params)


if __name__ == "__main__":
    main()
