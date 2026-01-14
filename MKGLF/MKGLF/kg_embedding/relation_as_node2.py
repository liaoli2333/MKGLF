import random
import numpy as np
import torch
from torch_geometric.data import Data,HeteroData
from typing import List,Tuple
from torch_geometric.utils import to_undirected
from torch_geometric.nn.conv.gcn_conv import gcn_norm
def build_graph_data(num_entities, similarity  ,triplets):
    """单次遍历同时完成实体统计和边构建"""
    edge_index = []

    # 单次遍历完成所有工作
    for src, rel, dst in triplets:
        # 收集实体和关系
        edge_index.append((src, dst))

    edge_index = torch.tensor(edge_index, dtype=torch.long).t().contiguous()
    edge_weight = torch.tensor(similarity, dtype=torch.float)

    edge_index, edge_weight = to_undirected(edge_index, edge_weight)

    return  edge_weight,edge_index

def create_pyg_graph(num_entities , num_relation ,triplets , feature_dim, mode , lbl_smooth , labels ,similarity):
    """创建PyG图数据对象的主函数
    Args:
        file_path: 输入数据文件路径
    Returns:
        Data: PyG图数据对象
    """
    pos_mask = np.array(labels) == 1
    pos_triplets = [t for t,m in zip(triplets, pos_mask) if m]
    neg_triplets = [t for t, m in zip(triplets, pos_mask) if not m]
    pos_similarity = [s for s, m in zip(similarity, pos_mask) if m]
    neg_similarity = [s for s, m in zip(similarity, pos_mask) if not m]

    # 处理正样本构建图结构
    edge_pos_sim, edge_pos_index = build_graph_data(num_entities,pos_similarity ,pos_triplets)
    edge_neg_sim, edge_neg_index = build_graph_data(num_entities,neg_similarity, neg_triplets)


    edge_index = torch.cat([edge_pos_index, edge_neg_index], dim=1)

    # 生成标签
    y = torch.cat([
        torch.ones(edge_pos_index.size(1), dtype=torch.float32),
        torch.zeros(edge_neg_index.size(1), dtype=torch.float32)
    ])
    perm = torch.randperm(edge_index.size(1))
    edge_index = edge_index[:, perm]
    y = y[perm]

    x = torch.randn(num_entities, feature_dim)

    return x , edge_pos_index, edge_index, edge_pos_sim, y
