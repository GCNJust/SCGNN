import os

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

import argparse
import torch
import random
import numpy as np
import gc
import time
import psutil
from typing import Tuple

from model import Model
from utils import load_data, evaluate
from graph_aug import Aug
from gbp import gb_pred_export


def voting(gb_label: torch.Tensor, gnn_label: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    # the number of gb_label is less than gnn_label
    voted_label = torch.full_like(gb_label, -1)   # initialize an empty result tensor
    mask = (gb_label != -1) & (gb_label == gnn_label)   # valid gb_label and two same votes
    voted_label[mask] = gb_label[mask]
    return voted_label, mask


def _generalization_gap(train_loss, test_loss):
    return test_loss - train_loss


def train(model, data, aug_data, pseudo_data, optimizer, criterion, args, epoch):
    model.train()
    optimizer.zero_grad()
    out, fused_out, mix_out = model(aug_data)

    loss = criterion(out[data.train_mask], data.y[data.train_mask])
    loss_supervised = loss.item()

    if args.mode in ['m', 'mp']:
        loss += args.beta * criterion(mix_out[aug_data.anchor_mask], aug_data.y[aug_data.anchor_mask])

    if args.mode in ['mp', 'p']:
        gnn_plabel = torch.argmax(out, dim=1)
        voted_plabel, voted_mask = voting(pseudo_data.y, gnn_plabel)
        loss += args.gamma * criterion(fused_out[voted_mask], voted_plabel[voted_mask])

    loss.backward()
    optimizer.step()
    f1, acc = evaluate(fused_out[data.train_mask].argmax(dim=1).cpu().numpy(), data.y[data.train_mask].cpu().numpy())
    return loss_supervised, f1, acc


def validate(model, data, aug_data, pseudo_data, criterion):
    model.eval()
    with torch.no_grad():
        out, fused_out, mix_out = model(aug_data)
        loss = criterion(fused_out[data.val_mask], data.y[data.val_mask])
        f1, acc = evaluate(fused_out[data.val_mask].argmax(dim=1).cpu().numpy(), data.y[data.val_mask].cpu().numpy())
    return loss.item(), f1, acc


def test(model, data, aug_data, criterion):
    model.eval()
    with torch.no_grad():
        out, fused_out, mix_out = model(aug_data)
        loss = criterion(fused_out[data.test_mask], data.y[data.test_mask])
        f1, acc = evaluate(fused_out[data.test_mask].argmax(dim=1).cpu().numpy(), data.y[data.test_mask].cpu().numpy())
    return loss.item(), f1, acc


def main(args):
    dataset = load_data(args.dataset)
    data = dataset.data

    if args.flag in ['GIN', 'APPNP', 'SAGE', 'H2GCN']:
        if data.x.is_sparse_csr:
            data.x = data.x.to_dense()

    if len(data.train_mask.shape) > 1:
        data.train_mask = data.train_mask[:, 0]
        data.val_mask = data.val_mask[:, 0]
        data.test_mask = data.test_mask[:, 0]

    model = Model(
        input_dim=dataset.num_features,
        hidden_dim=args.hidden,
        output_dim=dataset.num_classes,
        dropout=args.dropout,
        flag=args.flag,
        mode=args.mode
    )

    algo_stime = time.time()
    if args.mode in ['m', 'mp']:
        aug = Aug(
            args=args
        )
        aug_data = aug.anchor_bridging(data)
    else:
        aug_data = data

    if args.mode in ['p', 'mp']:
        pseudo_data = gb_pred_export(args, data)
    else:
        pseudo_data = None

    algo_etime = time.time()
    process = psutil.Process(os.getpid())
    peak = process.memory_info().peak_wset / 1024
    print(f"memory peak: {peak / 1024:.2f} MB")
    rewire_time =  algo_etime - algo_stime
    print(f"Time Taken for Rewiring : {rewire_time*1000}ms")

    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    criterion = torch.nn.CrossEntropyLoss()

    if args.cuda:
        model = model.cuda()
        data = data.cuda()
        if aug_data is not None:
            aug_data = aug_data.cuda()
        if pseudo_data is not None:
            pseudo_data = pseudo_data.cuda()

    t = time.time()
    memory_peak = 0

    best_val = 0
    best_epoch = 0
    selected_epoch_train_loss = 0

    for epoch in range(args.epochs):
        metric_train = train(model, data, aug_data, pseudo_data, optimizer, criterion, args, epoch)

        torch.cuda.synchronize()
        memory_cost = torch.cuda.max_memory_allocated() / 1024**2
        memory_peak = memory_cost if memory_cost >= memory_peak else  memory_peak

        metric_val = validate(model, data, aug_data, pseudo_data, criterion)
        if metric_val[2] > best_val:
            best_val = metric_val[2]
            best_epoch = epoch
            metric_test = test(model, data, aug_data, criterion)
            selected_epoch_train_loss = metric_train[0]
        # print(f'Epoch {epoch},'
        #       f' Train Loss: {metric_train[0]:.4f}, F1: {metric_train[1]:.4f}, Acc: {metric_train[2]:.4f}.'
        #       f' Val Loss: {metric_val[0]:.4f}, F1: {metric_val[1]:.4f}, Acc: {metric_val[2]:.4f}.')

    generalization_gap = _generalization_gap(selected_epoch_train_loss, metric_test[0])

    ave_time_cost = (time.time() - t) / args.epochs

    if args.mode != 'mp':
        msg = (f'Dataset: {args.dataset}, Mode: {args.mode},'
               f' Beta: {args.beta if args.mode == "m" else "N/A"},'
               f' Gamma: {args.gamma if args.mode == "p" else "N/A"}\n'
                f'\tBest Epoch: {best_epoch}, Generalization Gap: {generalization_gap:.4f}, Acc: {metric_test[2]:.4f}\n'
               f'memory_peak: {memory_peak} MB, ave_time_cost: {ave_time_cost*1000} ms')
    if args.mode == 'mp':
        msg = (f'Dataset: {args.dataset}, Mode: {args.mode},'
               f' Beta: {args.beta}, Gamma: {args.gamma}\n'
                f'\tBest Epoch: {best_epoch}, Generalization Gap: {generalization_gap:.4f}, Acc: {metric_test[2]:.4f}\n'
               f'memory_peak: {memory_peak} MB, ave_time_cost: {ave_time_cost*1000} ms')
    print(msg)
    return msg, metric_test[2], generalization_gap


if __name__ == '__main__':
    parse = argparse.ArgumentParser()
    parse.add_argument('--dropout', type=float, default=0.5, help='Dropout rate')
    parse.add_argument('--cuda', default=True, help='use cuda')
    parse.add_argument('--fastmode', default=False, help='Validate during training pass.')
    parse.add_argument('--lr', type=float, default=0.01, help='learning rate')
    parse.add_argument('--epochs', type=int, default=200, help='training epochs')
    parse.add_argument('--seed', type=int, default=42, help='random seed')
    parse.add_argument('--weight_decay', type=float, default=5e-4, help='Weight decay (L2 loss on parameters).')
    parse.add_argument('--hidden', type=int, default=64, help='number of hidden layer neurons')
    parse.add_argument('--flag', type=str, default="GCN", help='choose the model, default is MLP')
    parse.add_argument('--dataset', type=str, default="cora")
    parse.add_argument('--mode', type=str, default="mp", choices=['mp', 'o', 'm', 'p'])
    parse.add_argument('--beta', type=float, default="0", help='ratio for anchor label loss')
    parse.add_argument('--gamma', type=float, default="0.4", help='ratio for lcc label loss')
    parse.add_argument('--kedges', default=False, help='whether to use k random edges')
    parse.add_argument('--purity', default=0.8)
    args = parse.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    for i in range(10):
        main(args)

