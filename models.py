"""MLP, MLP+Embeddings, MLP+PLR, training loop, evaluation."""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from config import MLP_PARAMS, PLR_PARAMS, emb_dim


def get_device():
    if torch.cuda.is_available():
        return torch.device('cuda')
    if hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
        return torch.device('mps')
    return torch.device('cpu')


# ---------------------------------------------------------------------------
# Network modules
# ---------------------------------------------------------------------------

def _build_trunk(d_in, d_out, hidden=None, dropout=None):
    """Build a standard MLP trunk: Linear -> ReLU -> BN -> Dropout -> ... -> Linear."""
    hidden = hidden or MLP_PARAMS['hidden']
    dropout = dropout if dropout is not None else MLP_PARAMS['dropout']
    layers = []
    prev = d_in
    for h in hidden:
        layers += [nn.Linear(prev, h), nn.ReLU(), nn.BatchNorm1d(h), nn.Dropout(dropout)]
        prev = h
    layers.append(nn.Linear(prev, d_out))
    return nn.Sequential(*layers)


class MLP(nn.Module):
    """Plain MLP -- all features passed as a single float tensor."""
    def __init__(self, d_in, d_out, hidden=None, dropout=None):
        super().__init__()
        self.net = _build_trunk(d_in, d_out, hidden=hidden, dropout=dropout)

    def forward(self, x):
        return self.net(x)


class MLPWithEmbeddings(nn.Module):
    """MLP with learned embeddings for categorical features.

    forward(x_cont, x_cat)  where
        x_cont : float (batch, d_cont)
        x_cat  : long  (batch, n_cat_features)
    """
    def __init__(self, d_cont, cardinalities, d_out, hidden=None, dropout=None):
        super().__init__()
        self.embeddings = nn.ModuleList(
            [nn.Embedding(card, emb_dim(card)) for card in cardinalities]
        )
        total_emb = sum(emb_dim(c) for c in cardinalities)
        self.net = _build_trunk(d_cont + total_emb, d_out, hidden=hidden, dropout=dropout)

    def forward(self, x_cont, x_cat):
        parts = []
        if x_cont.shape[1] > 0:
            parts.append(x_cont)
        for i, emb in enumerate(self.embeddings):
            parts.append(emb(x_cat[:, i]))
        return self.net(torch.cat(parts, dim=1))


class EmbeddingWrapper(nn.Module):
    """Wraps any DL model (ResNet/FT-Transformer/TabNet) with categorical embeddings.

    Embeds categoricals, concats with continuous, feeds into the wrapped model.

    forward(x_cont, x_cat)
    """
    def __init__(self, d_cont, cardinalities, model_builder, d_out, model_cfg):
        super().__init__()
        self.embeddings = nn.ModuleList(
            [nn.Embedding(card, emb_dim(card)) for card in cardinalities]
        )
        total_emb = sum(emb_dim(c) for c in cardinalities)
        self.net = model_builder(d_cont + total_emb, d_out, model_cfg)

    def forward(self, x_cont, x_cat):
        parts = []
        if x_cont.shape[1] > 0:
            parts.append(x_cont)
        for i, emb in enumerate(self.embeddings):
            parts.append(emb(x_cat[:, i]))
        return self.net(torch.cat(parts, dim=1))


# ---------------------------------------------------------------------------
# ResNet (residual MLP)
# ---------------------------------------------------------------------------

class ResBlock(nn.Module):
    def __init__(self, d, dropout):
        super().__init__()
        self.block = nn.Sequential(
            nn.Linear(d, d), nn.ReLU(), nn.BatchNorm1d(d), nn.Dropout(dropout),
            nn.Linear(d, d), nn.BatchNorm1d(d),
        )
        self.act = nn.ReLU()
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        return self.drop(self.act(x + self.block(x)))


class ResNet(nn.Module):
    """Residual MLP — Linear proj -> N ResBlocks -> Linear head."""
    def __init__(self, d_in, d_out, d_hidden=256, n_blocks=3, dropout=0.1):
        super().__init__()
        self.proj = nn.Linear(d_in, d_hidden)
        self.blocks = nn.Sequential(*[ResBlock(d_hidden, dropout) for _ in range(n_blocks)])
        self.head = nn.Linear(d_hidden, d_out)

    def forward(self, x):
        return self.head(self.blocks(self.proj(x)))


# ---------------------------------------------------------------------------
# FT-Transformer (Feature Tokenizer + Transformer)
# ---------------------------------------------------------------------------

class FTTransformer(nn.Module):
    """Simplified FT-Transformer (Gorishniy et al., 2021).

    Each feature gets a learned linear embedding -> transformer encoder -> [CLS] -> head.
    All features treated as float (no separate categorical handling).
    """
    def __init__(self, d_in, d_out, d_token=64, n_heads=4, n_layers=3, dropout=0.1):
        super().__init__()
        self.d_token = d_token
        # Per-feature linear tokenizer
        self.tokenizer = nn.Linear(1, d_token)
        # [CLS] token
        self.cls_token = nn.Parameter(torch.randn(1, 1, d_token) * 0.02)
        # Positional embedding (learnable)
        self.pos_emb = nn.Parameter(torch.randn(1, d_in + 1, d_token) * 0.02)
        # Transformer encoder
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_token, nhead=n_heads, dim_feedforward=d_token * 4,
            dropout=dropout, batch_first=True, activation='gelu',
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=n_layers)
        self.head = nn.Sequential(nn.LayerNorm(d_token), nn.Linear(d_token, d_out))

    def forward(self, x):
        b = x.shape[0]
        # Tokenize: (batch, n_features) -> (batch, n_features, d_token)
        tokens = self.tokenizer(x.unsqueeze(-1))
        # Prepend [CLS]
        cls = self.cls_token.expand(b, -1, -1)
        tokens = torch.cat([cls, tokens], dim=1)
        tokens = tokens + self.pos_emb[:, :tokens.shape[1], :]
        # Transformer
        out = self.encoder(tokens)
        # [CLS] output
        return self.head(out[:, 0])


# ---------------------------------------------------------------------------
# TabNet (simplified — attention-based feature selection)
# ---------------------------------------------------------------------------

class TabNet(nn.Module):
    """Simplified TabNet (Arik & Pfister, 2021).

    Uses sequential attention to select features at each step.
    Lightweight implementation — no sparsemax, uses softmax instead.
    """
    def __init__(self, d_in, d_out, d_hidden=128, n_steps=3, dropout=0.1):
        super().__init__()
        self.n_steps = n_steps
        self.initial_bn = nn.BatchNorm1d(d_in)

        self.shared_fc = nn.Linear(d_in, d_hidden)
        self.step_attns = nn.ModuleList([
            nn.Sequential(nn.Linear(d_hidden, d_in), nn.BatchNorm1d(d_in))
            for _ in range(n_steps)
        ])
        self.step_fcs = nn.ModuleList([
            nn.Sequential(
                nn.Linear(d_in, d_hidden), nn.BatchNorm1d(d_hidden),
                nn.ReLU(), nn.Dropout(dropout),
            )
            for _ in range(n_steps)
        ])
        self.head = nn.Linear(d_hidden, d_out)

    def forward(self, x):
        x = self.initial_bn(x)
        prior_scales = torch.ones_like(x)
        agg = torch.zeros(x.shape[0], self.step_fcs[0][0].out_features, device=x.device)

        h = torch.relu(self.shared_fc(x))
        for step in range(self.n_steps):
            # Attention mask
            attn_logits = self.step_attns[step](h)
            attn = torch.softmax(attn_logits * prior_scales, dim=-1)
            prior_scales = prior_scales * (1.0 - attn)
            # Feature selection
            masked = attn * x
            h = self.step_fcs[step](masked)
            agg = agg + h

        return self.head(agg)


class MLPPLR(nn.Module):
    """MLP with Piecewise-Linear (PLR) embeddings for all numeric features."""
    def __init__(self, d_in, d_out, bins):
        super().__init__()
        from rtdl_num_embeddings import PiecewiseLinearEmbeddings
        d = PLR_PARAMS['d_embedding']
        self.plr = PiecewiseLinearEmbeddings(bins, d, activation=True)
        self.net = _build_trunk(d_in * d, d_out)

    def forward(self, x):
        return self.net(self.plr(x).flatten(1))


# ---------------------------------------------------------------------------
# Loss
# ---------------------------------------------------------------------------

def _loss(logits, y, task):
    if task == 'regression':
        return F.mse_loss(logits.squeeze(-1), y)
    return F.cross_entropy(logits, y)


# ---------------------------------------------------------------------------
# Generic training loop (handles 1-part and 2-part inputs via *args)
# ---------------------------------------------------------------------------

def train_model(model, X_parts, y, task, seed, lr=None):
    """Train with early stopping on a 20 % held-out val split.

    X_parts : list of arrays, e.g. [X_all] or [X_cont, X_cat].
    """
    device = get_device()
    model = model.to(device)
    cfg = MLP_PARAMS
    lr = lr or cfg['lr']

    # Validation split
    n = len(y)
    rng = np.random.RandomState(seed)
    idx = rng.permutation(n)
    n_val = min(5000, max(100, int(n * 0.2)))
    vi, ti = idx[:n_val], idx[n_val:]

    # Training loader
    train_tensors = [torch.as_tensor(x[ti], device=device) for x in X_parts]
    train_tensors.append(torch.as_tensor(y[ti], device=device))
    loader = DataLoader(TensorDataset(*train_tensors), batch_size=cfg['batch'], shuffle=True)

    # Validation tensors
    val_xs = [torch.as_tensor(x[vi], device=device) for x in X_parts]
    val_y  = torch.as_tensor(y[vi], device=device)

    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=cfg['wd'])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, cfg['epochs'])

    best_loss, best_state, wait = float('inf'), None, 0

    for _ in range(cfg['epochs']):
        model.train()
        for batch in loader:
            *xs, yb = batch
            opt.zero_grad()
            _loss(model(*xs), yb, task).backward()
            opt.step()
        sched.step()

        model.eval()
        with torch.no_grad():
            vl = _loss(model(*val_xs), val_y, task).item()
        if vl < best_loss:
            best_loss = vl
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            wait = 0
        else:
            wait += 1
            if wait >= cfg['patience']:
                break

    model.load_state_dict(best_state)
    return model.eval()


# ---------------------------------------------------------------------------
# Prediction & evaluation
# ---------------------------------------------------------------------------

@torch.no_grad()
def predict_model(model, X_parts):
    """Return numpy predictions.  X_parts is a list of arrays."""
    device = get_device()
    n = len(X_parts[0])
    out = []
    for i in range(0, n, 4096):
        xs = [torch.as_tensor(x[i:i + 4096], device=device) for x in X_parts]
        out.append(model(*xs).cpu())
    out = torch.cat(out)
    if out.dim() == 2 and out.shape[1] > 1:
        return F.softmax(out, -1).numpy()
    return out.squeeze(-1).numpy()


def evaluate(preds, y_true, task):
    """Return dict of metrics.

    Classification: accuracy, roc_auc (binary) or f1_macro (multiclass).
    Regression: rmse.
    """
    from sklearn.metrics import accuracy_score, roc_auc_score, f1_score

    if task == 'regression':
        return {'rmse': float(np.sqrt(((preds - y_true) ** 2).mean()))}

    if preds.ndim == 2:
        y_pred = preds.argmax(1)
        proba = preds
    else:
        y_pred = (preds > 0.5).astype(int)
        proba = preds

    metrics = {'accuracy': float(accuracy_score(y_true, y_pred))}

    if task == 'binary':
        try:
            metrics['roc_auc'] = float(roc_auc_score(y_true, proba if proba.ndim == 1 else proba[:, 1]))
        except (ValueError, IndexError):
            pass
    else:  # multiclass
        metrics['f1_macro'] = float(f1_score(y_true, y_pred, average='macro', zero_division=0))

    return metrics


def evaluate_primary(preds, y_true, task):
    """Return single primary metric (backward compat).

    accuracy for clf, rmse for reg.
    """
    m = evaluate(preds, y_true, task)
    if task == 'regression':
        return m['rmse']
    return m['accuracy']
