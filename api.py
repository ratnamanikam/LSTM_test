import torch
import torch.nn.functional as F
import torch.nn as nn
import pickle
from fastapi import FastAPI
from pydantic import BaseModel
from typing import List

# ------------------------
# 1. Definisi request body
# ------------------------
class VoucherRequest(BaseModel):
    voucher_no: str
    reference_document: List[str]
    debet: List[float]
    credit: List[float]

# ------------------------
# 2. Load mapping & model
# ------------------------
with open("ref2idx.pkl", "rb") as f:
    ref2idx = pickle.load(f)

idx2ref = {v: k for k, v in ref2idx.items()}
num_refs = len(ref2idx) + 1

# Definisi ulang model (sama persis dgn training)
class LSTMValidatorSeq(nn.Module):
    def __init__(self, num_refs, embed_dim=64, hidden_size=128, num_layers=1):
        super().__init__()
        self.ref_embedding = nn.Embedding(num_embeddings=num_refs,
                                          embedding_dim=embed_dim,
                                          padding_idx=0)
        self.lstm = nn.LSTM(input_size=embed_dim + 2,
                            hidden_size=hidden_size,
                            num_layers=num_layers,
                            batch_first=True)

        self.fc_valid = nn.Linear(hidden_size, 2)
        self.fc_account = nn.Linear(hidden_size, num_refs)
        self.fc_dc = nn.Linear(hidden_size, 2)

    def forward(self, ref_ids, debet_credit, lengths=None):
        ref_emb = self.ref_embedding(ref_ids)                  # [B, T, E]
        x = torch.cat([ref_emb, debet_credit], dim=-1)         # [B, T, E+2]
        out, (h, c) = self.lstm(x)                             # out: [B, T, H]
        last_hidden = h[-1]                                    # [B, H]

        logits_valid = self.fc_valid(last_hidden)              # [B, 2]
        logits_account = self.fc_account(out)                  # [B, T, num_refs]
        logits_dc = self.fc_dc(out)                            # [B, T, 2]

        return logits_valid, logits_account, logits_dc

# Load model state
device = "cuda" if torch.cuda.is_available() else "cpu"
model = LSTMValidatorSeq(num_refs=num_refs).to(device)
model.load_state_dict(torch.load("best_lstm.pth", map_location=device))
model.eval()

# ------------------------
# 3. API
# ------------------------
app = FastAPI()

@app.post("/validate")
def validate_voucher(data: VoucherRequest):
    # ---------- 1. Bersihkan debit & credit ----------
    debet_vals = [float(str(d).replace(",", "") or 0) for d in data.debet]
    credit_vals = [float(str(c).replace(",", "") or 0) for c in data.credit]

    # ---------- 2. Numeric features ----------
    # kirim nominal persis seperti di training
    seq_num = torch.tensor(list(zip(debet_vals, credit_vals)),
                        dtype=torch.float32).unsqueeze(0).to(device)  # [1, T, 2]

    # ---------- 3. Mapping reference ke index ----------
    ref_ids = [ref2idx.get(str(r), 0) for r in data.reference_document]
    seq_ref = torch.tensor([ref_ids], dtype=torch.long).to(device)        # [1, T]
    # ---------- 4. Inference ----------
    with torch.no_grad():
        logits_valid, logits_account, logits_dc = model(seq_ref, seq_num)

        pred_valid = torch.argmax(logits_valid, dim=-1).item()            # scalar
        pred_accounts = torch.argmax(logits_account, dim=-1).squeeze(0)   # [T]
        pred_dcs = torch.argmax(logits_dc, dim=-1).squeeze(0)             # [T]

    # ---------- 5. Format hasil ----------
    results = []
    for i, ref in enumerate(data.reference_document):
        results.append({
            "step": i + 1,
            "ref_true": ref,
            "debet_true": debet_vals[i],
            "credit_true": credit_vals[i],
            "ref_recommendation": idx2ref.get(pred_accounts[i].item(), "<UNK>"),
            "dc_recommendation": "debet" if pred_dcs[i].item() == 0 else "credit"
        })

    # ---------- 6. Extra Rule: overlap check ----------
    debet_accounts = {ref for ref, d in zip(data.reference_document, debet_vals) if d > 0}
    credit_accounts = {ref for ref, c in zip(data.reference_document, credit_vals) if c > 0}
    overlap = debet_accounts & credit_accounts

    if overlap:
        return {
            "voucher_no": data.voucher_no,
            "valid_status": "tidak valid",
            "message": f"Akun {', '.join(overlap)} tidak boleh muncul di sisi Debit & Credit sekaligus",
            "results": results
        }

    # ---------- 7. Extra Rule: cek jika semua benar ----------
    all_correct = True
    for r in results:
        if not (
            r["ref_true"] == r["ref_recommendation"] and
            ((r["debet_true"] > 0 and r["dc_recommendation"] == "debet") or
             (r["credit_true"] > 0 and r["dc_recommendation"] == "credit"))
        ):
            all_correct = False
            break

    if all_correct:
        return {
            "voucher_no": data.voucher_no,
            "valid_status": "valid",
            "results": results
        }

    # ---------- 8. Default hasil dari model ----------
    return {
        "voucher_no": data.voucher_no,
        "valid_status": "valid" if pred_valid == 0 else "tidak valid",
        "results": results
    }
