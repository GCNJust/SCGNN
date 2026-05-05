import os

os.environ["OMP_NUM_THREADS"] = "1"
from sklearn.cluster import k_means
import numpy
import time
from collections import Counter

import warnings
# warnings.filterwarnings("error")
warnings.filterwarnings("ignore")




def get_label_and_purity(data):
    arr = data[:, 2]
    num_classes_masked = Counter(arr[arr != -1])
    num_classes = Counter(arr)

    purity = max(num_classes_masked.values()) / sum(num_classes_masked.values()) if sum(num_classes_masked.values()) else 1.0

    label, num = num_classes.most_common(1)[0]
    if label == -1:
        if len(Counter(arr)) > 1:
            label, num = num_classes.most_common(2)[1]
    return label, purity



def split_ball(data, splitting_method):
    data_no_label = data[:, 3:]
    if splitting_method == 'k-means':

        labels = data[:, 2]
        labels = labels[labels != -1]
        k = len(numpy.unique(labels))
        label_cluster = k_means(X=data_no_label, n_clusters=k, random_state=5, n_init='auto')[1]
    else:
        return data
    balls = list()
    for i in range(k):
        balls.append(data[label_cluster == i, :])
    return balls


def split_ball_unlabelled(data, splitting_method):
    data_no_label = data[:, 3:]
    if splitting_method == '2-means':
        k = 2
        if data_no_label.shape[0] < k:
            k = data_no_label.shape[0]
        label_cluster = k_means(X=data_no_label, n_clusters=k, random_state=5, n_init='auto')[1]
    else:
        return data
    balls = list()
    for i in range(k):
        balls.append(data[label_cluster == i, :])
    return balls


def splits_semi1(granular_ball_list, purity, num_threshold):
    granular_ball_list_new = []
    for granular_ball in granular_ball_list:
        if len(granular_ball) == 0:
            continue
        label, p = get_label_and_purity(granular_ball)
        num = len(granular_ball)
        if p <= purity:
            granular_ball_list_new.extend(split_ball(granular_ball, 'k-means'))
        elif p >= purity:
            if num >= num_threshold:
                granular_ball_list_new.extend(split_ball_unlabelled(granular_ball, '2-means'))
            else:
                granular_ball_list_new.append(granular_ball)
    return granular_ball_list_new


def compress_gb_label(granular_ball_list):
    """
    压缩粒球列表中的标签，将 粒球标签 压制到 gb_list 中
    """
    for i, gb in enumerate(granular_ball_list):
        gb_label, purity = get_label_and_purity(gb)
        gb_labels = numpy.repeat(gb_label, len(gb))
        granular_ball_list[i] = numpy.hstack((
            gb[:, :1],  # 原第 0 列
            gb_labels[:, None],  # 插入到 index=1
            gb[:, 1:]  # 原第 1 列及以后
        ))
    return granular_ball_list


def gb_export(xy, purity, name):
    '''
    [node_id, gb_label, full_label, masked_label, features]
    '''
    x = xy.x
    y = xy.y

    mask = xy.train_mask
    if len(mask.shape) > 1:
        mask = mask[:, 0]
    if name == 'flickr':
        x = x.to_dense()

    x = numpy.array(x)
    y = numpy.array(y)
    y_masked = numpy.where(mask, y, -1)
    node_id = numpy.arange(len(y))

    data_tmp = numpy.hstack((y_masked[:, None], x))
    data = numpy.hstack((y[:, None], data_tmp))
    data = numpy.hstack((node_id[:, None], data))

    start = time.time()

    granular_ball_list = [data]

    while True:
        ball_number_1 = len(granular_ball_list)
        granular_ball_list = splits_semi1(granular_ball_list, purity=purity,num_threshold=numpy.ceil(numpy.sqrt(data.shape[0])))
        ball_number_2 = len(granular_ball_list)
        if ball_number_1 == ball_number_2:
            break

    end = time.time()

    num_in_gb = []
    num_in_filter_gb = []
    filter_gb = []
    purity_in_filter_gb = []
    for gb in enumerate(granular_ball_list):
        if len(gb[1]) > 1:
            num_in_filter_gb.append(len(gb[1]))
            filter_gb.append(gb[1])
            purity_in_filter_gb.append(get_label_and_purity(gb[1])[1])
        num_in_gb.append(len(gb[1]))

    print('耗费时间（秒）', (end - start))

    '''
    [gb label, full label, masked label, feature]
    '''
    filter_gbs = compress_gb_label(filter_gb)

    return filter_gbs



