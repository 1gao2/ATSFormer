import torch
import torch.nn as nn
import torch.nn.functional as F
import math

# ---------------------- PositionalEncoding ----------------------
class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=100000):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len).unsqueeze(1).float()
        div_term = torch.exp(
            torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe.unsqueeze(0))

    def forward(self, x):
        return x + self.pe[:, :x.size(1)].to(x.dtype)


# ----------------- Inverse_Transform_Sampling -------------------
def inverse_transform_sampling(scores, keep_k):
    """
    scores: [B, N]
    return: [B, keep_k] (sampled indices)
    """
    B, N = scores.shape
    probs = F.softmax(scores, dim=-1)
    cdf = torch.cumsum(probs, dim=-1)
    rand = torch.rand(B, keep_k, device=scores.device)
    cdf = cdf.unsqueeze(1).expand(B, keep_k, N)
    rand = rand.unsqueeze(-1).expand_as(cdf)
    sampled = (cdf >= rand).float().argmax(dim=-1)
    return sampled


# ---------------------- MHA ----------------------
class MultiHeadAttention(nn.Module):
    def __init__(self, d_model, n_head):
        super().__init__()
        assert d_model % n_head == 0
        self.d_model = d_model
        self.n_head = n_head
        self.d_k = d_model // n_head

        self.W_q = nn.Linear(d_model, d_model)
        self.W_k = nn.Linear(d_model, d_model)
        self.W_v = nn.Linear(d_model, d_model)
        self.fc = nn.Linear(d_model, d_model)

    def forward(self, Q, K, V, attn_mask=None, need_weights=False):
        B, Lq, _ = Q.size()
        _, Lk, _ = K.size()

        Q = self.W_q(Q).view(B, Lq, self.n_head, self.d_k).transpose(1, 2)
        K = self.W_k(K).view(B, Lk, self.n_head, self.d_k).transpose(1, 2)
        V = self.W_v(V).view(B, Lk, self.n_head, self.d_k).transpose(1, 2)

        scores = Q @ K.transpose(-2, -1) / math.sqrt(self.d_k)
        if attn_mask is not None:
            mask = attn_mask.unsqueeze(1).unsqueeze(2)
            scores = scores.masked_fill(mask == 0, -1e9)

        attn = F.softmax(scores, dim=-1)
        out = attn @ V
        out = out.transpose(1, 2).contiguous().view(B, Lq, self.d_model)
        out = self.fc(out)

        if need_weights:
            return out, attn
        else:
            return out, None


# -------------------- Transformer EncoderLayer --------------------
class EncoderLayer(nn.Module):
    def __init__(self, d_model=64, n_head=8, ffn_hidden=64, drop_prob=0.1):
        super().__init__()
        self.self_attn = MultiHeadAttention(d_model, n_head)
        self.norm1 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, ffn_hidden),
            nn.ReLU(),
            nn.Linear(ffn_hidden, d_model),
        )
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(drop_prob)

    def forward(self, x, key_padding_mask=None, need_weights=False):
        attn_out, attn = self.self_attn(
            x, x, x, attn_mask=key_padding_mask, need_weights=need_weights
        )
        x = self.norm1(x + self.dropout(attn_out))
        ffn_out = self.ffn(x)
        x = self.norm2(x + self.dropout(ffn_out))
        return x, attn


# -------------------- ATSFormer --------------------
class ATSFormer(nn.Module):
    def __init__(self, d_model=64, n_head=8, num_layers=4,
                 keep_k=256, num_classes=2, vocab_size=5, max_len=501):
        super().__init__()
        self.kernel_num = 128
        self.max_len = max_len
        self.keep_k = keep_k

        # CNN module
        self.conv = nn.Sequential(
            nn.Conv1d(vocab_size, self.kernel_num, kernel_size=7, stride=3, padding=3),
            nn.BatchNorm1d(self.kernel_num),
            nn.ReLU(),
            nn.Conv1d(self.kernel_num, self.kernel_num, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm1d(self.kernel_num),
            nn.ReLU(),
        )

        # CNN output is projected to the Transformer dimension
        self.embedding = nn.Linear(self.kernel_num, d_model)
        self.pos_enc = PositionalEncoding(d_model)
        self.layers = nn.ModuleList([EncoderLayer(d_model, n_head) for _ in range(num_layers)])

        self.cls_token = nn.Parameter(torch.zeros(1, 1, d_model))
        nn.init.normal_(self.cls_token, std=0.02)

        # classifier
        self.classifier = nn.Sequential(
            nn.Linear(d_model, 16),
            nn.LayerNorm(16),
            nn.SiLU(),
            nn.Linear(16, num_classes),
        )

    def forward(self, x):
        if x.dim() == 1:
            x = x.unsqueeze(0)
        B, L = x.size()
        device = x.device

        # 1. one-hot
        x_onehot = F.one_hot(x, num_classes=5).float().transpose(1, 2)

        # 2. The CNN extracts features
        cnn_out = self.conv(x_onehot).transpose(1, 2)

        # 3. Mapped to d_model
        emb = self.embedding(cnn_out)

        # 4. add CLS token
        cls_tokens = self.cls_token.expand(B, -1, -1)
        x = torch.cat([cls_tokens, emb], dim=1)

        # 5. add PositionalEncoding
        x = self.pos_enc(x)

        # 6. Transformer Encoder + adaptive sampling
        cur_L = x.size(1)
        key_padding_mask = torch.ones(B, cur_L, dtype=torch.bool, device=device)

        # Iterating through Transformer layers
        for i, layer in enumerate(self.layers):
            x, attn = layer(x, key_padding_mask=key_padding_mask, need_weights=True)

            # The first three layers adopt standard Transformer layers without token sampling
            if i < 3:
                continue

            # The subsequent Transformer layers adopt inverse transform sampling
            attn_mean = attn.mean(dim=1)  # [B, Lq, Lk]
            cls_attn = attn_mean[:, 0, :]  # [B, L]
            cls_attn = torch.nan_to_num(cls_attn, nan=0.0)
            scores = cls_attn[:, 1:]  # excluding the CLS token

            max_available = scores.size(1)
            if max_available <= 0:
                continue
            k_sample = min(self.keep_k, max_available)

            idx_sampled = inverse_transform_sampling(scores, k_sample)  # [B, keep_k]
            idx_sampled = idx_sampled + 1  # +1 to compensate for the CLS offset

            cls_idx = torch.zeros(B, 1, dtype=torch.long, device=device)
            keep_idx = torch.cat([cls_idx, idx_sampled], dim=1)

            # deduplicate and sort
            keep_idx = torch.unique(keep_idx, dim=1)
            keep_idx, _ = torch.sort(keep_idx, dim=1)

            # construct a new sequence
            new_x, max_new_len = [], 0
            for b in range(B):
                seqb = x[b, keep_idx[b]]
                new_x.append(seqb)
                max_new_len = max(max_new_len, seqb.size(0))

            # padding
            padded = []
            new_mask = torch.zeros(B, max_new_len, dtype=torch.bool, device=device)
            for b in range(B):
                seqb = new_x[b]
                len_b = seqb.size(0)
                if len_b < max_new_len:
                    pad_tensor = torch.zeros(max_new_len - len_b, seqb.size(1), device=device)
                    seqb = torch.cat([seqb, pad_tensor], dim=0)
                padded.append(seqb)
                new_mask[b, :len_b] = True

            x = torch.stack(padded, dim=0)
            key_padding_mask = new_mask

        # Classification and output
        cls_token_final = x[:, 0, :]
        logits = self.classifier(cls_token_final)
        return logits
