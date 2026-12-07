"""AbiOmics training utilities.

v1.1 changes
- EarlyStopping.load: device 'cpu' when CUDA is unavailable (v1.0 passed 'CPU', which torch rejects);
  the epoch of the saved (lowest validation loss) checkpoint is recorded.
- train_one_fold(): one CV fold with the v1.0 training loop (NAdam, BCE on one-hot targets, sigmoid
  outputs, fixed-order mini-batches, early stopping on validation loss after min_epoch). Reported
  validation / test metrics always come from the best checkpoint, also when early stopping never fired
  (v1.0 reported the last-epoch model in that case).
- Accuracy(): labels passed explicitly, so a test set lacking a class no longer breaks the report.
- Loss graphs are written to a given folder; no interactive plt.show().
- The v1.0 multi-fold training() wrapper is replaced by train_one_fold() + pipeline/training.py.
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import classification_report, confusion_matrix
from tqdm import tqdm

from utils.models import SingleLayerPerceptron


def _device(cuda_vis_dev=0):
    return torch.device(f"cuda:{cuda_vis_dev}") if torch.cuda.is_available() else torch.device("cpu")


class EarlyStopping(object):

    def __init__(self, patience=2, save_path="model.pth", norm_min_max_dic=None, cuda_vis_dev=0):
        self._min_loss = np.inf
        self._patience = patience
        self._path = save_path
        self.__counter = 0
        self._norm_min_max_dic = norm_min_max_dic or {}
        self._cuda_vis_dev = cuda_vis_dev
        self.best_epoch = None

    def should_stop(self, model, loss, epoch=None):
        if loss < self._min_loss:
            self._min_loss = loss
            self.__counter = 0
            self.best_epoch = epoch
            self._save(model)
        elif loss > self._min_loss:
            self.__counter += 1
            if self.__counter >= self._patience:
                return True
        return False

    def save_now(self, model, epoch=None):
        self.best_epoch = epoch
        self._save(model)

    def _save(self, model):
        # v1.1: checkpoints are written as CPU tensors so the file is device-independent
        # (it loads on a CPU-only machine and on any GPU index).
        state_dict = {k: v.detach().cpu() for k, v in model.state_dict().items()}
        state_dict.update(self._norm_min_max_dic)
        torch.save(state_dict, self._path)

    def load(self, model, device=None):
        # v1.1: default device is 'cpu' (portable evaluation / SHAP); training passes its own device.
        device = torch.device("cpu") if device is None else torch.device(device)
        state_dict = torch.load(self._path, weights_only=True, map_location=device)
        keys = model.state_dict().keys()
        model.load_state_dict({k: v for k, v in state_dict.items() if k in keys})
        norm_min_max_dic = {k: v for k, v in state_dict.items() if k not in keys}
        return model.to(device), norm_min_max_dic

    @property
    def counter(self):
        return self.__counter

    @property
    def min_loss(self):
        return self._min_loss


def to_one_hot(number, num_classes):
    v = np.zeros(num_classes)
    v[number] = 1
    return v


def Inference(model, data, target):
    device = next(model.parameters()).device
    loss_fn = nn.BCELoss()
    with torch.no_grad():
        model.eval()
        x, y = data.float().to(device), target.to(device)
        output = model(x)
        n_classes = output.shape[1]
        y1 = torch.from_numpy(np.array([to_one_hot(l, n_classes) for l in y.cpu().tolist()], dtype=np.float32)).to(device)
        loss = loss_fn(output, y1).item()
    return output, loss


def Accuracy(output, target, class_names=None):
    y_hat = output.cpu().argmax(dim=1)
    labels = target.cpu()
    n_classes = output.shape[1]
    if class_names is None:
        class_names = ['Control'] + [f'Class_{i}' for i in range(1, n_classes)]
    lab = list(range(n_classes))
    report_str = classification_report(labels, y_hat, labels=lab, target_names=class_names, zero_division=0)
    report_dict = classification_report(labels, y_hat, labels=lab, target_names=class_names, zero_division=0,
                                        output_dict=True)
    return [confusion_matrix(labels, y_hat, labels=lab), report_str, report_dict]


def loss_graph(train_loss_list, val_loss_list, test_loss_list, best_epoch, out_png):
    fig = plt.figure(figsize=(4, 3))
    plt.plot(train_loss_list, label="Train loss")
    plt.plot(val_loss_list, label="Validation loss")
    plt.plot(test_loss_list, label="Test loss")
    if best_epoch is not None:
        plt.axvline(best_epoch, color="grey", linestyle="--", label="Best checkpoint")
    plt.xlabel("Epoch")
    plt.legend(frameon=False, fontsize=6)
    fig.savefig(out_png, dpi=300, bbox_inches="tight")
    plt.close(fig)


def train_one_fold(x_train, y_train, x_val, y_val, x_test, y_test, min_max_dic, save_path,
                   N_EPOCH=4000, early_stop_patience=500, min_epoch=100, learning_rate=0.005, batch_num=84,
                   cuda_vis_dev=0, label_dim=5, class_names=None, loss_png=None, desc="fold"):
    device = _device(cuda_vis_dev)
    model = SingleLayerPerceptron(dim1=x_train.shape[1], label_dim=label_dim).to(device)
    optimizer = torch.optim.NAdam(model.parameters(), lr=learning_rate, betas=(0.9, 0.999))
    loss_fn = nn.BCELoss()
    stopper = EarlyStopping(patience=early_stop_patience, save_path=save_path,
                            norm_min_max_dic=min_max_dic, cuda_vis_dev=cuda_vis_dev)
    n_train = len(x_train)
    batch = min(batch_num, n_train)
    n_iter = max(1, -(-n_train // batch))  # ceil(n_train / batch): every training run enters every epoch (replaces the earlier rounding)
    tr_l, va_l, te_l = [], [], []
    early_stop, last_epoch = False, -1
    for epoch in tqdm(range(N_EPOCH), desc=desc, ncols=100, mininterval=30):
        model.train()
        run_loss = 0.0
        for k in range(n_iter):
            x = x_train[k * batch:(k + 1) * batch].float().to(device)
            y = y_train[k * batch:(k + 1) * batch].to(device)
            if len(x) == 0:
                continue
            optimizer.zero_grad()
            out = model(x)
            y1 = torch.from_numpy(np.array([to_one_hot(l, label_dim) for l in y.cpu().tolist()], dtype=np.float32)).to(device)
            loss = loss_fn(out, y1)
            loss.backward()
            optimizer.step()
            run_loss += loss.item()
        tr_l.append(run_loss / n_iter)
        _, vloss = Inference(model, x_val, y_val)
        _, tloss = Inference(model, x_test, y_test)
        va_l.append(vloss)
        te_l.append(tloss)
        last_epoch = epoch
        if epoch > min_epoch and stopper.should_stop(model, vloss, epoch=epoch):
            early_stop = True
            break
    if stopper.best_epoch is None:            # N_EPOCH too short for any checkpoint: keep the last model
        stopper.save_now(model, epoch=last_epoch)
    best_model, _ = stopper.load(SingleLayerPerceptron(dim1=x_train.shape[1], label_dim=label_dim), device=device)
    v_out, v_loss = Inference(best_model, x_val, y_val)
    t_out, t_loss = Inference(best_model, x_test, y_test)
    v_acc = Accuracy(v_out, y_val, class_names=class_names)
    t_acc = Accuracy(t_out, y_test, class_names=class_names)
    if loss_png:
        loss_graph(tr_l, va_l, te_l, stopper.best_epoch, loss_png)
    return {"best_epoch": stopper.best_epoch, "early_stopped": early_stop, "last_epoch": last_epoch,
            "val_loss": v_loss, "test_loss": t_loss, "val_report": v_acc[2], "test_report": t_acc[2],
            "test_confusion": t_acc[0], "test_output": t_out.cpu().numpy(), "model": best_model}