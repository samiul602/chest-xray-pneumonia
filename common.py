import torch, torch.nn as nn
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, classification_report, roc_auc_score
from pathlib import Path
from sklearn.model_selection import StratifiedGroupKFold

IMG = 224
MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]

def patient_id(path):
    name = Path(path).stem
    if name.startswith("person"):
        return name.split("_")[0]          # person1003_virus_1685 -> person1003
    return name.rsplit("-", 1)[0]          # IM-0115-0001 -> IM-0115
    
def get_loaders(root="data", batch_size=32):
    train_tfm = transforms.Compose([transforms.Resize((IMG, IMG)), transforms.RandomRotation(10),
                                    transforms.ToTensor(), transforms.Normalize(MEAN, STD)])
    eval_tfm = transforms.Compose([transforms.Resize((IMG, IMG)),
                                   transforms.ToTensor(), transforms.Normalize(MEAN, STD)])

    full_train = datasets.ImageFolder(f"{root}/train", transform=train_tfm)
    full_eval = datasets.ImageFolder(f"{root}/train", transform=eval_tfm)
    test_ds = datasets.ImageFolder(f"{root}/test", transform=eval_tfm)

    groups = [patient_id(p) for p, _ in full_train.samples]
    sgkf = StratifiedGroupKFold(n_splits=7, shuffle=True, random_state=42)   # 1 fold of 7 is about 14% for val
    tr_idx, val_idx = next(sgkf.split(range(len(full_train)), full_train.targets, groups))

    train_dl = DataLoader(Subset(full_train, tr_idx), batch_size=batch_size, shuffle=True)
    val_dl = DataLoader(Subset(full_eval, val_idx), batch_size=64)
    test_dl = DataLoader(test_ds, batch_size=64)

    t = torch.tensor([full_train.targets[i] for i in tr_idx])
    weights = len(t) / (2 * torch.bincount(t).float())
    return train_dl, val_dl, test_dl, weights


def run_epoch(model, dl, loss_fn, optimizer=None, frozen_bn=False):
    train = optimizer is not None
    model.train(train)
    if train and frozen_bn:                      # keep frozen BatchNorm layers in eval mode
        for m in model.modules():
            if isinstance(m, nn.BatchNorm2d):
                m.eval()
    total, correct, n = 0.0, 0, 0
    with torch.set_grad_enabled(train):
        for xb, yb in dl:
            logits = model(xb)
            loss = loss_fn(logits, yb)
            if train:
                optimizer.zero_grad(); loss.backward(); optimizer.step()
            total += loss.item() * len(xb)
            correct += (logits.argmax(1) == yb).sum().item()
            n += len(xb)
    return total / n, correct / n


def evaluate(model, dl):
    model.eval()
    probs, labels = [], []
    with torch.no_grad():
        for xb, yb in dl:
            probs.append(torch.softmax(model(xb), 1)[:, 1]); labels.append(yb)
    probs, labels = torch.cat(probs).numpy(), torch.cat(labels).numpy()
    preds = (probs > 0.5).astype(int)
    print(confusion_matrix(labels, preds))
    print(classification_report(labels, preds, target_names=["NORMAL", "PNEUMONIA"], digits=3))
    print("AUC:", roc_auc_score(labels, probs))
    return probs, labels