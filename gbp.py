import numpy
import pickle
import os

from torch_geometric.data import Data

from utils import *
from GB import gb_export


def nearest_knn_filter(gbs, node_num):
    pred_list = numpy.repeat(-1, node_num)
    for gb in gbs:
        pred_sub_list = gb[:, 1]
        pred_list[gb[:, 0].astype(int)] = pred_sub_list
    return pred_list


def gb_pred_export(args, data):
    purity = args.purity
    name = args.dataset
    if os.path.exists(f'./gbs_store/{name}_{purity}_{data.train_ratio}.pkl'):
        with open(f'./gbs_store/{name}_{purity}_{data.train_ratio}.pkl', 'rb') as f:
            gbs = pickle.load(f)
    else:
        gbs = gb_export(data, purity, name)
        with open(f'./gbs_store/{name}_{purity}_{data.train_ratio}.pkl', 'wb') as f:
            pickle.dump(gbs, f)
    p_label = nearest_knn_filter(gbs, data.x.shape[0])
    p_label = torch.LongTensor(p_label)
    p_mask = p_label != -1
    p_mask[data.train_mask] = False
    data_uc = Data(y=p_label, pseudo_mask=p_mask)
    return data_uc


'''
[node_id, gb_label, full_label, masked_label, features]
'''