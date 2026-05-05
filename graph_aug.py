import os
import pickle
import random
from collections import defaultdict

import torch
import numpy as np

from torch_geometric.data import Data
from GB import gb_export


class Aug(object):
    def __init__(self, args):
        self.name = args.dataset
        self.purity = args.purity
        self.kedges = args.kedges


    def get_gbs(self, data, name):
        purity = self.purity
        if os.path.exists(f'./gbs_store/{name}_{purity}_{data.train_ratio}.pkl'):
            with open(f'./gbs_store/{name}_{purity}_{data.train_ratio}.pkl', 'rb') as f:
                gbs = pickle.load(f)
        else:
            gbs = gb_export(data, purity, name)
            with open(f'./gbs_store/{name}_{purity}_{data.train_ratio}.pkl', 'wb') as f:
                pickle.dump(gbs, f)
        return gbs


    def anchor_bridging(self, data):
        x = data.x
        y = data.y
        train_mask = data.train_mask

        if x.is_sparse_csr:
            x = x.to_dense()

        gbs = self.get_gbs(data, self.name)

        gbs_center_mass_feature = []
        gbs_center_mass_label = []
        for gb in gbs:
            if gb[0,1] == -1:
                continue
            gbs_center_mass_feature.append(np.mean(gb[:,4:][np.where(gb[:, 3] != -1) and np.where(gb[:, 3] == gb[:, 1])], 0))  # 保证非噪声的labeled节点
            gbs_center_mass_label.append(gb[0,1])

        cm_idx = data.x.shape[0] - 1
        edge_src = []
        edge_dst = []
        for i, gb in enumerate(gbs):
            if gb[0, 1] == -1:
                continue
            valid_mask = gb[:, 1] != -1
            if not valid_mask.any():
                continue
            gb_inner_ids = torch.as_tensor(gb[valid_mask, 0], dtype=torch.long)
            cm_idx += 1
            cm_nodes = torch.full((gb_inner_ids.size(0),), cm_idx, dtype=torch.long, device=gb_inner_ids.device)
            edge_src.append(cm_nodes)
            edge_dst.append(gb_inner_ids)
            edge_src.append(gb_inner_ids)
            edge_dst.append(cm_nodes)
        edge_src = torch.cat(edge_src)
        edge_dst = torch.cat(edge_dst)
        project_edges = torch.stack([edge_src, edge_dst], dim=0)


        if not self.kedges:
            row = []
            col = []
            offset = data.x.shape[0]
            n = len(gbs_center_mass_label)
            for i in range(n):
                for j in range(n):
                    if i != j and gbs_center_mass_label[j] == gbs_center_mass_label[i]:
                        row.append(i + offset)
                        col.append(j + offset)
                        row.append(j + offset)
                        col.append(i + offset)
            bridging_edges = torch.tensor([row, col], dtype=torch.long)

        elif self.kedges:
            label2nodes = defaultdict(list)
            offset = data.x.shape[0]
            for i, label in enumerate(gbs_center_mass_label):
                label2nodes[label].append(i)
            row = []
            col = []
            for nodes in label2nodes.values():
                for i in nodes:
                    neighbors = random.sample(nodes, min(5, len(nodes)))  # 随机5 edges 采样
                    for j in neighbors:
                        if i != j:
                            row.append(i + offset)
                            col.append(j + offset)
                            row.append(j + offset)
                            col.append(i + offset)
            bridging_edges = torch.tensor([row, col], dtype=torch.long)


        new_edges = torch.cat((project_edges, bridging_edges), dim=1)

        total_x = torch.cat([x, torch.FloatTensor(gbs_center_mass_feature)], dim=0)
        total_y = torch.cat([y, torch.LongTensor(gbs_center_mass_label)], dim=0)
        total_edges = torch.cat([data.edge_index, new_edges], dim=1)

        anchor_mask = torch.ones(total_x.shape[0], dtype=torch.bool)
        anchor_mask[:train_mask.shape[0]] = False

        aug_data = Data(edge_index=total_edges, x=total_x, y=total_y, anchor_mask=anchor_mask,
                        len_vx=x.shape[0], len_ve=data.edge_index.shape[1])

        return aug_data
