import torch, random
from transformers import AutoTokenizer, AutoModelForSequenceClassification

def load(name, n):
    torch.manual_seed(0)
    return AutoTokenizer.from_pretrained(name), AutoModelForSequenceClassification.from_pretrained(name, num_labels=n, ignore_mismatched_sizes=True)

def enc(tok, pairs, length):
    return tok([a for a, b in pairs], [b for a, b in pairs], truncation=True, max_length=length, padding=True, return_tensors="pt")

@torch.no_grad()
def predict(tok, model, pairs, length=256):
    model.eval()
    return torch.cat([model(**enc(tok, pairs[i:i+32], length)).logits for i in range(0, len(pairs), 32)])

def train_epoch(tok, model, opt, pairs, y, length=256, bs=16, seed=0):
    model.train(); ids = list(range(len(pairs))); random.Random(seed).shuffle(ids); total = 0
    for i in range(0, len(ids), bs):
        b = ids[i:i+bs]; out = model(**enc(tok, [pairs[j] for j in b], length)).logits
        t = torch.tensor([y[j] for j in b])
        loss = (torch.nn.functional.binary_cross_entropy_with_logits(out[:, 0], t.float()) if out.shape[1] == 1
                else torch.nn.functional.cross_entropy(out, t))
        loss.backward(); opt.step(); opt.zero_grad(); total += loss.item()*len(b)
    return total/len(ids)
