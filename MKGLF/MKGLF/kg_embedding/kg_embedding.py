import random

import torch
from torch_geometric.data import Data,HeteroData
from typing import List,Tuple
import numpy as np



def build_data_nrel(num_entities,triplets: List[Tuple[int, int, int]]) -> Tuple[int, torch.Tensor]:
    """单次遍历同时完成实体统计和边构建"""
    entities = set()
    relations = set()
    edge_buf = []

    # 单次遍历完成所有工作
    for src, rel, dst in triplets:
        # 收集实体和关系
        entities.update({src, dst})
        relations.add(rel)

        # 缓存原始边数据（此时mid_node_offset尚未确定）
        edge_buf.append((src, rel, dst))


    # 构建最终边索引
    edge_index = []
    for src, rel, dst in edge_buf:
        edge_index.extend([[src, dst]])
        edge_index.extend([[dst, src]])

    return num_entities, torch.tensor(edge_index, dtype=torch.long).t().contiguous()

def create_pyg_graph(num_entities , num_relation ,triplets , feature_dim, mode , lbl_smooth , labels):
    """创建PyG图数据对象的主函数
    Args:
        file_path: 输入数据文件路径
    Returns:
        Data: PyG图数据对象
    """

    pos_mask = np.array(labels) == 1
    pos_triplets = [t for t,m in zip(triplets, pos_mask) if m]
    neg_triplets = [t for t,m in zip(triplets, pos_mask) if not m]

    # 处理正样本构建图结构
    if mode == 'train':
        _, edge_pos_index = build_data_nrel(num_entities,pos_triplets)
        _, edge_neg_index= build_data_nrel(num_entities,neg_triplets)
    else:
        _, edge_pos_index = build_data_nrel(num_entities,pos_triplets)
        _, edge_neg_index = build_data_nrel(num_entities,neg_triplets)

    x = torch.randn(num_entities, feature_dim)

    return  x  , edge_pos_index