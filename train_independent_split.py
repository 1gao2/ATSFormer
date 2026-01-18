# train_model.py
import os
import time
import copy
import random
import itertools
import numpy as np
import torch
import torch.nn as nn
import torch.optim as  optim
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import auc, roc_curve, precision_recall_curve, average_precision_score
from termcolor import colored
from model import ATSFormer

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
                encoded_seq.append(kmer_dict[seq[i:i + k]])
        encoded_sequences.append(encoded_seq + [0] * (max_length - len(encoded_seq)))
    return np.array(encoded_sequences)


# -------------------- Save log --------------------
def to_log(log, params):
    out_dir = f"results/AtoI/dependent"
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
    Sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0
    Specificity = tn / (tn + fp) if (tn + fp) > 0 else 0
    MCC = (tp * tn - fp * fn) / np.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn)) \
        if (tp + fp) * (tp + fn) * (tn + fp) * (tn + fn) > 0 else 0
    try:
        FPR, TPR, _ = roc_curve(label_real, pred_prob, pos_label=1)
        AUC = auc(FPR, TPR)
    except Exception:
        AUC = 0
    try:
        precision, recall, _ = precision_recall_curve(label_real, pred_prob, pos_label=1)
        AP = average_precision_score(label_real, pred_prob, average='macro')
    except Exception:
        AP = 0
    BACC = 0.5 * Sensitivity + 0.5 * Specificity
    performance = [ACC, BACC, Sensitivity, Specificity, MCC, AUC]
    return performance, [FPR, TPR, AUC], [recall, precision, AP]


def evaluate(data_iter, net):
    net.eval()
    pred_prob, label_pred, label_real = [], [], []
    with torch.no_grad():
        for data, labels in data_iter:
            labels = labels.to(device)
            data = data.to(device)
            output = net(data)
            probs = F.softmax(output, dim=1)
            pred_prob += probs[:, 1].cpu().tolist()
            label_pred += output.argmax(dim=1).cpu().tolist()
            label_real += labels.cpu().tolist()
    return caculate_metric(pred_prob, label_pred, label_real)


# -------------------- Training --------------------
def train_model(train_loader, valid_loader, test_loader, params):
    # use keep_k from params for clarity (fallback to 32 if not provided)
    model = ATSFormer(d_model=64, n_head=8, num_layers=6, keep_k=params['keep_k'],num_classes=2, vocab_size=5, max_len=params['seq_len']).to(device)
    opt = optim.Adam(model.parameters(), lr=params['lr'])
    criterion = nn.CrossEntropyLoss()
    best_acc, now_epoch, patience = 0, 0, params['patience']
    best_model = None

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

        train_perf, _, _ = evaluate(train_loader, model)
        valid_perf, _, _ = evaluate(valid_loader, model)
        results = f"\nepoch: {epoch + 1}, loss: {np.mean(losses):.5f}\n"
        results += f"Train ACC: {train_perf[0]:.4f}, time: {time.time() - t0:.2f}s"
        results += "\n" + "=" * 16 + f" Valid Performance Epoch[{epoch + 1}] " + "=" * 16
        results += "\n[ACC, BACC, SE, SP, MCC, AUC]\n" + \
                   "{:.4f}, {:.4f}, {:.4f}, {:.4f}, {:.4f}, {:.4f}".format(*valid_perf)
        print(results)
        # log with current model.keep_k
        # to_log(results, params, model.keep_k)
        to_log(results, params)
        if valid_perf[0] > best_acc:
            best_acc, now_epoch = valid_perf[0], 0

            best_model = copy.deepcopy(model)
            os.makedirs(f"save/AtoI/dependent", exist_ok=True)
            torch.save({'state_dict': model.state_dict()},
                       f"save/AtoI/dependent/seed{params['seed']}-seq_len{params['seq_len']}-keep_k{params['keep_k']}-data_type{params['data_type']}.pth")

            # log best with model.keep_k
            to_log("here occur best!\n", params)
        else:
            now_epoch += 1
            print("early stop patience:", now_epoch)

        test_perf, _, _ = evaluate(test_loader, model)
        test_results = "\n" + "=" * 16 + colored(f" Test Performance Epoch[{epoch + 1}] ", "red") + "=" * 16
        test_results += "\n[ACC, BACC, SE, SP, MCC, AUC]\n" + \
                        "{:.4f}, {:.4f}, {:.4f}, {:.4f}, {:.4f}, {:.4f}".format(*test_perf)
        print(test_results)
        # log test results with current model.keep_k
        to_log(test_results, params)

        if now_epoch > patience:
            print("early stop!!!")
            best_perf, _, _ = evaluate(test_loader, best_model)
            # choose keep_k for logging: prefer best_model's keep_k if available
            best_results = '\n' + '=' * 16 + colored(' Test Performance. Early Stop ', 'red').format(
                epoch + 1) + '=' * 16 \
                           + '\n[ACC,\tBACC, \tSE,\t\tSP,\t\tMCC,\tAUC]\n' + '{:.4f},\t{:.4f},\t{:.4f},\t{:.4f},\t{:.4f},\t{:.4f}'.format(
                best_perf[0], best_perf[1], best_perf[2], best_perf[3],
                best_perf[4], best_perf[5]) + '\n' + '=' * 60
            print(best_results)
            # log best results with the chosen keep_k
            to_log(best_results, params)
            break


# -------------------- Data loading --------------------
def read_fasta(file):
    """
    Read a FASTA file containing positive and negative samples
    FASTA header format: >chr:start|label|other
    Sequence line: ATGC...
    label: 0 indicates negative sample, 1 indicates positive sample
    """
    seq, label = [], []
    with open(file) as f:
        cur_label = None
        for line in f:
            line = line.strip()
            if line.startswith(">"):

                parts = line.split("|")
                if len(parts) >= 2:
                    cur_label = int(parts[1])  # 0 or 1
                else:
                    raise ValueError(f"FASTA header mistake: {line}")
            else:
                seq.append(line.replace("U", "T"))
                label.append(cur_label)
    return seq, label

def read_file(data_type, file_index):

    file_path = f"data_AtoI/{data_type}/{file_index}.fasta"
    return read_fasta(file_path)


def evaluation_method(params):

    train_x, train_y = read_fasta(f"data/A-to-I/train_ref.fasta")
    valid_x, valid_y = read_fasta(f"data/A-to-I/valid_ref.fasta")
    test_x, test_y = read_fasta(f"data/A-to-I/test_ref.fasta")

    train_x = encode_sequence_1mer(train_x, params['seq_len'])
    valid_x = encode_sequence_1mer(valid_x, params['seq_len'])
    test_x = encode_sequence_1mer(test_x, params['seq_len'])

    train_loader = DataLoader(TensorDataset(torch.tensor(train_x, dtype=torch.long),
                                            torch.tensor(train_y, dtype=torch.long)),
                              batch_size=params['batch_size'], shuffle=True)
    valid_loader = DataLoader(TensorDataset(torch.tensor(valid_x, dtype=torch.long),
                                            torch.tensor(valid_y, dtype=torch.long)),
                              batch_size=params['batch_size'], shuffle=False)
    test_loader = DataLoader(TensorDataset(torch.tensor(test_x, dtype=torch.long),
                                           torch.tensor(test_y, dtype=torch.long)),
                             batch_size=params['batch_size'], shuffle=False)

    print(
        f"Train size: {len(train_loader.dataset)}, Valid size: {len(valid_loader.dataset)}, Test size: {len(test_loader.dataset)}")

    train_model(train_loader, valid_loader, test_loader, params)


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
        'keep_k': 256
    }
    seed = params['seed']
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True
    evaluation_method(params)


if __name__ == "__main__":
    main()
