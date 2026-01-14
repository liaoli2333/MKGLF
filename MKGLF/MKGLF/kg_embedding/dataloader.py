from __future__ import absolute_import
from __future__ import division
from __future__ import print_function

import numpy as np
import torch

from torch.utils.data import Dataset

class RotatE_TrainDataset(Dataset):
    def __init__(self, triples , labels , nrelation, nentity):

        self.reverse_add(triples, labels, nrelation)
        self.nrelation = nrelation
        self.nentity = nentity
        self.len = len(self.triples)
    def __len__(self):
        return self.len

    def __getitem__(self, idx):
        sample = self.triples[idx]
        label = self.labels[idx]

        return sample , label
    def reverse_add(self, triples , labels, nrelation):
        self.triples = []
        self.labels = []

        for (h,r,t), label in zip(triples, labels):
            # 添加原始三元组
            self.triples.append((h, r, t))
            self.labels.append(label)
            #生成逆向三元组
            self.triples.append((t, r+nrelation, h))
            self.labels.append(label)


    @staticmethod
    def collate_fn(data):
        sample = torch.stack([torch.tensor(_[0]) for _ in data], dim = 0)
        label = torch.stack([torch.tensor(_[1]) for _ in data], dim = 0)
        return sample , label




