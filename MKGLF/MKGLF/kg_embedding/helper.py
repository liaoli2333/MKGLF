import numpy as np, sys, os, random, pdb, json, uuid, time, argparse

import logging, logging.config
from sklearn.metrics import auc,accuracy_score, confusion_matrix, precision_score, recall_score , f1_score , roc_auc_score, roc_curve, average_precision_score, precision_recall_curve,matthews_corrcoef
import torch
from typing import List,Tuple
import pandas as pd
import matplotlib.pyplot as plt
from scipy import interpolate
# PyTorch related imports
import torch
from torch.nn import functional as F
from torch.nn.init import xavier_normal_
from torch.utils.data import DataLoader
from torch.nn import Parameter
from torch_scatter import scatter_add
from torch_geometric.data import Data,HeteroData
from relation_as_node2 import create_pyg_graph as create_rel_graph
from kg_embedding import create_pyg_graph as create_kg_graph
from comp_embedding import create_pyg_graph as create_comp_graph
from mpl_toolkits.axes_grid1.inset_locator import inset_axes,mark_inset

def set_seed(seed):
    random.seed(seed)                     # Python 随机模块
    np.random.seed(seed)                  # Numpy
    torch.manual_seed(seed)               # PyTorch CPU
    torch.cuda.manual_seed(seed)          # PyTorch 当前 GPU
def set_gpu(gpus):
    """
    Sets the GPU to be used for the run

    Parameters
    ----------
    gpus:           List of GPUs to be used for the run

    Returns
    -------

    """
    os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    os.environ["CUDA_VISIBLE_DEVICES"] = gpus


def get_logger(name, log_dir, config_dir):
    config_dict = json.load(open(config_dir + 'log_config.json'))
    config_dict['handlers']['file_handler']['filename'] = log_dir
    logging.config.dictConfig(config_dict)
    logger = logging.getLogger(name)

    std_out_format = '%(asctime)s - [%(levelname)s] - %(message)s'
    consoleHandler = logging.StreamHandler(sys.stdout)
    consoleHandler.setFormatter(logging.Formatter(std_out_format))
    logger.addHandler(consoleHandler)

    return logger
def split_val(ratio , edge_index, label):
    num_edges = edge_index.size(1)
    num_train = int(ratio * num_edges)
    perm = torch.randperm(num_edges)

    edge_index_train = edge_index[:, perm[:num_train]]
    edge_index_val = edge_index[:, perm[num_train:]]

    label_train = label[perm[:num_train]]
    label_val = label[perm[num_train:]]
    return edge_index_train,edge_index_val,label_train,label_val




def read_triplets(file_path: str):
    """读取三元组数据文件
    Args:
        file_path (str): 数据文件路径
    Returns:
        List[Tuple[int, int, int]]: 三元组列表 (src, rel, dst)
    """
    triplets = []
    with open(file_path, 'r') as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) != 4:
                continue  # 跳过格式不规范的行
            src, rel, dst, sim = int(parts[0]), int(parts[1]), int(parts[2]), float(parts[3])
            triplets.append((src, rel, dst,sim))
    return triplets

def get_param(shape):
	param = Parameter(torch.Tensor(*shape));
	xavier_normal_(param.data)
	return param


def com_mult(a, b):
	r1, i1 = a[..., 0], a[..., 1]
	r2, i2 = b[..., 0], b[..., 1]
	return torch.stack([r1 * r2 - i1 * i2, r1 * i2 + i1 * r2], dim = -1)

def conj(a):
    """复数共轭（直接使用 PyTorch 内置函数）"""
    return torch.conj(a)


def cconv(a, b):
    """循环卷积（新版 FFT 实现）"""
    # 沿最后一个维度做 FFT
    a_fft = torch.fft.rfft(a, dim=-1)
    b_fft = torch.fft.rfft(b, dim=-1)

    # 复数乘法 + 逆变换
    product = com_mult(a_fft, b_fft)
    return torch.fft.irfft(product, n=a.size(-1), dim=-1)


def ccorr(a, b):
    """循环相关（新版 FFT 实现）"""
    # 沿最后一个维度做 FFT
    a_fft = torch.fft.rfft(a, dim=-1)
    b_fft = torch.fft.rfft(b, dim=-1)

    # 共轭乘法 + 逆变换
    product = com_mult(conj(a_fft), b_fft)
    return torch.fft.irfft(product, n=a.size(-1), dim=-1)

def create_graph(num_entities , num_relation ,triplets , feature_dim, mode , lbl_smooth , labels, similarity):
    kg_x ,  edge_kg_pos_index = create_kg_graph(num_entities , num_relation ,triplets , feature_dim, mode , lbl_smooth , labels)
    rel_x , edge_rel_pos_index, edge_index , similarity , y = create_rel_graph(num_entities , num_relation ,triplets , feature_dim, mode , lbl_smooth , labels , similarity)
    edge_comp_pos_index , edge_type = create_comp_graph(num_entities , num_relation ,triplets , feature_dim, mode , lbl_smooth , labels)

    return Data(
        x = {'kg_channel': kg_x, 'rel_channel': rel_x , 'comp_channel': kg_x},
        edge_index = edge_index,
        edge_pos_index = {'kg_channel':edge_kg_pos_index, 'rel_channel': edge_rel_pos_index , 'comp_channel': edge_comp_pos_index},
        edge_type = edge_type,
        edge_sim = similarity
    ) , y

def all_eval(labels, pred):
    labels = (labels > 0.5).astype(int)
    pred_bin = (pred > 0.5).astype(int)

    fpr, tpr, _ = roc_curve(labels, pred)
    roc_auc = roc_auc_score(labels, pred)
    accuracy = accuracy_score(labels, pred_bin)
    precision= precision_score(labels, pred_bin, average="binary")
    recall = recall_score(labels, pred_bin, average="binary")
    f1 = f1_score(labels, pred_bin, average="weighted")
    ap_score = average_precision_score(labels, pred)
    # Confusion matrix
    tn, fp, fn, tp = confusion_matrix(labels, pred_bin).ravel()

    # Specificity
    specificity = tn / (tn + fp + 1e-8)

    # MCC
    mcc = matthews_corrcoef(labels, pred_bin)
    return fpr, tpr, roc_auc, accuracy, recall, f1, precision, ap_score , specificity,mcc




def plt_loss(train_loss):
    plt.figure(figsize=(10, 6))
    plt.plot(train_loss, "ro-", label="Train Loss")
    plt.legend()
    plt.grid()
    plt.xlabel("epoch", size=13)
    plt.ylabel("loss", size=13)
    plt.title("Graph Convolutional Networks", size=14)
    plt.show()


def get_average_metrics(fold_metrics):
    avg_metrics = {}
    for key in ['roc_auc', 'accuracy', 'recall', 'f1', 'precision', 'ap_score','specificity','mcc']:
        values = [v for v in fold_metrics[key] if v is not None]
        avg_metrics[key] = np.mean(values) if len(values) > 0 else None
    for key in fold_metrics.keys():
        if key in avg_metrics:
            fold_metrics[key].append(avg_metrics[key])  # 追加到最后一行
        else:
            fold_metrics[key].append(None)  # fpr、tpr 等无法取平均，保持空

def save_fold_metrics_to_csv(fold_metrics, filename='fold_metrics.csv'):
    """
    将 fold_metrics（dict of lists or dicts）保存为 CSV 文件。
    每一行是一个 fold，每一列是一个 metric。
    """
    # 判断每个 metric 的值是 list 还是 dict
    data = {}

    for metric, values in fold_metrics.items():
        if isinstance(values, dict):
            for fold, value in values.items():
                data.setdefault(fold, {})[metric] = value
        elif isinstance(values, list):
            for fold, value in enumerate(values):
                data.setdefault(fold, {})[metric] = value
        else:
            raise TypeError(f"Unsupported type for metric '{metric}': {type(values)}")

    df = pd.DataFrame.from_dict(data, orient='index').sort_index()
    df.to_csv(filename, index_label='Fold')
    print(f"保存成功: {filename}")

def plot_curve(
            y_trues,
            y_scores,
            title="CMI-9905",
            roc_zoom=(0.0, 0.35, 0.7, 1.0),  # x1,x2,y1,y2
            pr_zoom=(0.8, 1.0, 0.6, 1.0),  # x1,x2,y1,y2
            colors=None
    ):
    n_folds = len(y_trues)

    if colors is None:
        colors = ['r', 'orange', 'gold', 'g', 'b']
    if len(colors) < n_folds:
        colors = (colors * (n_folds // len(colors) + 1))[:n_folds]

    roc_curves = []
    pr_curves = []
    aucs = []
    auprs = []

    # 统一插值网格
    mean_fpr = np.linspace(0, 1, 200)
    tprs_interp = []

    mean_recall = np.linspace(0, 1, 200)
    precisions_interp = []

    # ===== 计算每折 ROC / PR =====
    for y, s in zip(y_trues, y_scores):
        y = np.asarray(y)
        s = np.asarray(s)

        # ROC
        fpr, tpr, _ = roc_curve(y, s)
        roc_curves.append((fpr, tpr))
        aucs.append(auc(fpr, tpr))
        tprs_interp.append(np.interp(mean_fpr, fpr, tpr))

        # PR
        precision, recall, _ = precision_recall_curve(y, s)
        pr_curves.append((precision, recall))
        auprs.append(average_precision_score(y, s))
        # recall 单调递增，可以直接插值
        precisions_interp.append(np.interp(mean_recall, recall, precision))

    aucs = np.array(aucs)
    auprs = np.array(auprs)

    mean_auc = float(np.mean(aucs))
    std_auc = float(np.std(aucs))
    mean_aupr = float(np.mean(auprs))
    std_aupr = float(np.std(auprs))

    # 均值 ± 标准差（在统一网格上）
    tprs_interp = np.vstack(tprs_interp)  # [n_folds, 200]
    mean_tpr = tprs_interp.mean(axis=0)
    std_tpr = tprs_interp.std(axis=0)
    tpr_upper = np.minimum(mean_tpr + std_tpr, 1.0)
    tpr_lower = np.maximum(mean_tpr - std_tpr, 0.0)

    precisions_interp = np.vstack(precisions_interp)
    mean_precision = precisions_interp.mean(axis=0)
    std_precision = precisions_interp.std(axis=0)
    prec_upper = np.minimum(mean_precision + std_precision, 1.0)
    prec_lower = np.maximum(mean_precision - std_precision, 0.0)

    # ============ 第一张图：ROC ============
    fig_roc, ax_roc = plt.subplots(figsize=(5, 4))

    for i, (fpr, tpr) in enumerate(roc_curves):
        ax_roc.plot(
            fpr, tpr, color=colors[i], lw=1.5,
            label=f'fold {i + 1} (AUC = {aucs[i]:.4f})'
        )

    # 随机基线
    ax_roc.plot([0, 1], [0, 1], 'k--', lw=1)

    # 均值曲线 + 阴影
    ax_roc.plot(
        mean_fpr, mean_tpr, 'k', lw=2,
        label=f'Mean (AUC = {mean_auc:.4f} ± {std_auc:.4f})'
    )
    ax_roc.fill_between(mean_fpr, tpr_lower, tpr_upper,
                        alpha=0.2, edgecolor='none')

    ax_roc.set_xlabel('False Positive Rate')
    ax_roc.set_ylabel('True Positive Rate')
    ax_roc.set_title(f"{title} - ROC")
    ax_roc.legend(loc='lower right', frameon=False,fontsize=8,handlelength=1.0,borderpad=0.2)

    # ROC 放大：用 mark_inset 保证矩形和放大区域一致
    x_min, x_max, y_min, y_max = roc_zoom
    axins_roc = inset_axes(ax_roc, width="40%", height="40%",
                           loc='lower left', borderpad=1.5)
    axins_roc.tick_params(
        left=False, right=False, bottom=False, top=False,
        labelleft=False, labelbottom=False
    )
    # 放大图画同样的曲线
    for (fpr, tpr), c in zip(roc_curves, colors):
        axins_roc.plot(fpr, tpr, c, lw=1)
    axins_roc.plot(mean_fpr, mean_tpr, 'k', lw=1.5)
    axins_roc.fill_between(mean_fpr, tpr_lower, tpr_upper,
                           alpha=0.2, edgecolor='none')

    axins_roc.set_xlim(x_min, x_max)
    axins_roc.set_ylim(y_min, y_max)

    # 这一步会自动在大图上画框 + 连线，确保放大区域一致
    mark_inset(ax_roc, axins_roc,
               loc1=2, loc2=4,  # 可以调成 1/3/4，看你喜欢哪两个角
               fc="none", ec="0.5", lw=1, ls="--")

    # ============ 第二张图：PR ============
    fig_pr, ax_pr = plt.subplots(figsize=(5, 4))

    # 1. 先画每一折的原始 PR 曲线
    for i, (precision, recall) in enumerate(pr_curves):
        ax_pr.plot(
            recall, precision, color=colors[i], lw=1.5,
            label=f'fold {i + 1} (AUPR = {auprs[i]:.4f})'
        )

    # 2. 用统一的 recall 网格重新算 “均值 ± 标准差”（关键修改在这里）
    mean_recall = np.linspace(0.0, 1.0, 200)
    precisions_interp = []
    for precision, recall in pr_curves:
        # precision_recall_curve 返回的 recall 是 1->0 递减，
        # 插值时先反转成 0->1 递增
        precisions_interp.append(
            np.interp(mean_recall, recall[::-1], precision[::-1])
        )

    precisions_interp = np.vstack(precisions_interp)
    mean_precision = precisions_interp.mean(axis=0)
    std_precision  = precisions_interp.std(axis=0)
    prec_upper = np.minimum(mean_precision + std_precision, 1.0)
    prec_lower = np.maximum(mean_precision - std_precision, 0.0)

    # 3. 画平均曲线 + 阴影带
    ax_pr.plot(
        mean_recall, mean_precision, 'k', lw=2,
        label=f'Mean (AUPR = {mean_aupr:.4f} ± {std_aupr:.4f})'
    )
    ax_pr.fill_between(mean_recall, prec_lower, prec_upper,
                       alpha=0.2, edgecolor='none')
    ax_pr.plot([0, 1], [1, 0], 'k--', lw=1)
    ax_pr.set_xlabel('Recall')
    ax_pr.set_ylabel('Precision')
    ax_pr.set_title(f"{title} - PR")
    ax_pr.legend(loc='lower left', frameon=False,fontsize=8,handlelength=1.0,borderpad=0.2)

    # 4. PR 放大
    x_min, x_max, y_min, y_max = pr_zoom
    axins_pr = inset_axes(ax_pr, width="40%", height="40%",
                          loc='lower right', borderpad=1.5)
    axins_pr.tick_params(
        left=False, right=False, bottom=False, top=False,
        labelleft=False, labelbottom=False
    )

    for (precision, recall), c in zip(pr_curves, colors):
        axins_pr.plot(recall, precision, c, lw=1)
    axins_pr.plot(mean_recall, mean_precision, 'k', lw=1.5)
    axins_pr.fill_between(mean_recall, prec_lower, prec_upper,
                          alpha=0.2, edgecolor='none')

    axins_pr.set_xlim(x_min, x_max)
    axins_pr.set_ylim(y_min, y_max)

    mark_inset(ax_pr, axins_pr,
               loc1=2, loc2=4,
               fc="none", ec="0.5", lw=1, ls="--")
    fig_roc.savefig(f"{title}_ROC.pdf", bbox_inches='tight')
    fig_pr.savefig(f"{title}_PR.pdf", bbox_inches='tight')