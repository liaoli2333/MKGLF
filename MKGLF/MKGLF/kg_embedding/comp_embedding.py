import torch
from typing import List,Tuple
import numpy as np

def build_comp_data(triplets: List[Tuple[int, int, int]] , num_rel):
    edge_index , edge_type = [], []

    for sub, rel , obj in triplets:
        edge_index.extend([[sub, obj]])
        edge_type.append([rel])
        edge_index.extend([[obj, sub]])
        edge_type.append([rel+num_rel])

    edge_index = torch.tensor(edge_index, dtype=torch.long).t()
    edge_type = torch.tensor(edge_type, dtype=torch.long).view(-1)
    return edge_index,edge_type

def create_pyg_graph(num_entities , num_relation ,triplets , feature_dim, mode , lbl_smooth , labels):
    pos_mask = np.array(labels) == 1
    pos_triplets = [t for t,m in zip(triplets, pos_mask) if m]

    edge_pos_index , edge_type = build_comp_data(pos_triplets , num_relation)
    perm = torch.randperm(edge_pos_index.size(1))
    edge_pos_index = edge_pos_index[:, perm]
    edge_type = edge_type[perm]

    return edge_pos_index , edge_type