from torch_geometric.datasets import (
    Planetoid,
    WebKB,
    AttributedGraphDataset,
    Coauthor,
    HeterophilousGraphDataset)
from sklearn.metrics import f1_score, accuracy_score
from sklearn.model_selection import train_test_split
from ogb.nodeproppred import PygNodePropPredDataset

import numpy as np
import torch


def load_data(dataset_name):
    if dataset_name in ['cora', 'citeseer', 'pubmed']:
        dataset = Planetoid(root='./data/Planetoid', name=dataset_name)
        dataset.data.train_ratio = 'default_split'

    if dataset_name in ['cornell', 'wisconsin', 'texas']:
        dataset = WebKB(root='./data/WebKB', name=dataset_name)
        dataset.data.train_ratio = 'default_split'

    if dataset_name in ['wiki']:
        dataset = AttributedGraphDataset(root='./data/AttributedGraphDataset', name=dataset_name)
        dataset.data.x = dataset.data.x.to(torch.float32)
        train_mask, val_mask, test_mask = split(dataset, 0.2)
        dataset.data.train_ratio = '244_split'
        dataset.data.train_mask = train_mask
        dataset.data.val_mask = val_mask
        dataset.data.test_mask = test_mask

    if dataset_name in ['physics']:
        dataset = Coauthor(root='./data/Coauthor', name=dataset_name)
        train_mask, val_mask, test_mask = split(dataset, 0.2)
        dataset.data.train_ratio = '244_split'
        dataset.data.train_mask = train_mask
        dataset.data.val_mask = val_mask
        dataset.data.test_mask = test_mask

    if dataset_name in ["Roman-empire", "Amazon-ratings"]:
        dataset = HeterophilousGraphDataset(root='./data/HeterophilousGraphDataset', name=dataset_name)
        dataset.data.train_ratio = 'default_split'

    if dataset_name in ['ogbn-arxiv', 'ogbn-products']:
        dataset = PygNodePropPredDataset(name=dataset_name, root='data/')
        dataset.data.y = dataset.data.y.squeeze()
        split_idx = dataset.get_idx_split()

        dataset.data.train_ratio = 'default_split'
        train_mask = torch.zeros(dataset.data.x.shape[0], dtype=torch.bool)
        val_mask = torch.zeros(dataset.data.x.shape[0], dtype=torch.bool)
        test_mask = torch.zeros(dataset.data.x.shape[0], dtype=torch.bool)
        train_mask[split_idx["train"]] = True
        val_mask[split_idx["valid"]] = True
        test_mask[split_idx["test"]] = True
        dataset.data.train_mask = train_mask
        dataset.data.val_mask = val_mask
        dataset.data.test_mask = test_mask

    print("dataset loaded!")
    train_ratio, val_ratio, test_ratio = return_split_ratio(dataset)
    print('=============================================================')
    print(f'`{dataset_name}` dataset loaded! \n'
          f' {dataset.x.shape[0]} nodes, {dataset.x.shape[1]} features,'
          f' {dataset.y.max() + 1} classes, {dataset.edge_index.shape[1]} edges \n'
          f' {train_ratio:.2f} train_ratio, {val_ratio:.2f} val_ratio, {test_ratio:.2f} test_ratio \n'
          f' {(dataset.edge_index.shape[1] * 2 / dataset.x.shape[0]):.2f} average degree,'
          f' {return_feature_density(dataset.data):.2f} feature density')
    print('+++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++')
    return dataset


def split(data, train_ratio):
    N = len(data.x)
    indices = np.arange(N)
    train_idx, val_test_idx = train_test_split(indices, test_size=1 - train_ratio, random_state=42)
    val_idx, test_idx = train_test_split(val_test_idx, test_size=0.5, random_state=42)

    train_mask = np.zeros(N, dtype=bool)
    val_mask = np.zeros(N, dtype=bool)
    test_mask = np.zeros(N, dtype=bool)

    train_mask[train_idx] = True
    val_mask[val_idx] = True
    test_mask[test_idx] = True

    test_mask = torch.from_numpy(test_mask).bool()
    val_mask = torch.from_numpy(val_mask).bool()
    train_mask = torch.from_numpy(train_mask).bool()

    return train_mask, val_mask, test_mask


def evaluate(pred, y):
    f1 = f1_score(y, pred, average='macro')
    acc = accuracy_score(y, pred)
    return f1, acc

def return_split_ratio(data):
    N = len(data.x)
    train_mask, val_mask, test_mask = data.train_mask, data.val_mask, data.test_mask
    if len(train_mask.shape) > 1:
        train_mask = train_mask[:, 0]
        val_mask = val_mask[:, 0]
        test_mask = test_mask[:, 0]
    train_ratio = np.sum(np.array(train_mask).astype(int)) / N
    val_ratio = np.sum(np.array(val_mask).astype(int)) / N
    test_ratio = np.sum(np.array(test_mask).astype(int)) / N
    return train_ratio, val_ratio, test_ratio

def return_feature_density(data):
    x = data.x.to_dense().numpy()
    feature_density = np.mean(np.sum(x, axis=0) / x.shape[0])
    return feature_density

