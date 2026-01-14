import torch.nn
import torch
from MKGLF.kg_embedding.helper import *
from MKGLF.kg_embedding.multi_relation.compgcn_conv import CompGCNConv
from MKGLF.kg_embedding.multi_relation.capsule import CapsuleLayer


class BaseModel(torch.nn.Module):
    def __init__(self, params):
        super(BaseModel, self).__init__()

        self.p = params
        self.act = torch.tanh


class CompGCNBase(BaseModel):
    def __init__(self,num_ent, num_rel , params = None ):
        super(CompGCNBase , self).__init__(params)

        self.gcn_dim = self.p.embed_dim if self.p.gcn_layer == 1 else self.p.gcn_dim
        self.init_embed = Parameter(
            torch.empty(num_ent, self.p.init_dim)  # 创建参数
        )

        self.init_embed = get_param((num_ent, self.p.init_dim))
        self.init_rel = get_param((num_rel*2, self.p.init_dim))

        self.conv1 = CompGCNConv(self.p.init_dim, self.p.gcn_dim, num_rel, act=self.act, params=self.p)
        self.conv2 = CompGCNConv(self.p.gcn_dim, self.p.embed_dim, num_rel, act=self.act,
                                 params=self.p) if self.p.gcn_layer == 2 else None
        self.register_parameter('bias', Parameter(torch.zeros(num_ent)))


    def forward(self , edge_index , edge_type , drop1 , drop2):
        r = self.init_rel
        x , r = self.conv1(self.init_embed, edge_index , edge_type , rel_embed = r)
        x = drop1(x)
        x, r = self.conv2(x , edge_index , edge_type, rel_embed = r)  if self.p.gcn_layer == 2 else (x , r)
        x = drop2(x)            if self.p.gcn_layer == 2 else x

        return x



