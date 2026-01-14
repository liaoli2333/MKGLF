import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GCNConv,GINConv,GATConv,GraphSAGE,SimpleConv
from torch_geometric.utils import add_self_loops
from multi_relation.compgcn import CompGCNBase
class AttentionFusion(nn.Module):
    def __init__(self, hidden_dim):
        super(AttentionFusion, self).__init__()
        self.attn_fc = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1)
        )

    def forward(self, z_list):
        scores = [self.attn_fc(z) for z in z_list]  # (N, 1)
        scores = torch.cat(scores, dim=1)           # (N, 3)
        alpha = F.softmax(scores, dim=1)            # (N, 3)
        z_fused = sum(alpha[:, i].unsqueeze(1) * z for i, z in enumerate(z_list))
        return z_fused, alpha

class MultiHeadFusion(nn.Module):
    def __init__(self, hidden_dim, num_heads=4):
        super().__init__()
        self.num_heads = num_heads
        self.q = nn.Parameter(torch.randn(num_heads, hidden_dim))  # 可学习全局查询，按“哪个模态有用”
        self.kv = nn.ModuleList([nn.Linear(hidden_dim, 2*hidden_dim) for _ in range(0)])  # 占位
        self.Wk = nn.Linear(hidden_dim, hidden_dim)
        self.Wv = nn.Linear(hidden_dim, hidden_dim)
        self.out = nn.Linear(num_heads*hidden_dim, hidden_dim)

    def forward(self, z_list):
        # 简化版：对每个模态做同一线性变换当作 K/V
        Ks = [self.Wk(z) for z in z_list]  # [(N,D)]
        Vs = [self.Wv(z) for z in z_list]  # [(N,D)]
        # (H,D)·(N,D)^T -> (H,N) 对每个 head、每个样本的模态打分
        # 我们按模态堆叠： (M,N,D)
        K = torch.stack(Ks, dim=0)  # (M,N,D)
        V = torch.stack(Vs, dim=0)  # (M,N,D)
        # 计算 head 对各模态的打分
        # q: (H,D), K: (M,N,D) -> scores: (H,N,M)
        scores = torch.einsum('hd,mnd->hnm', self.q, K) / (K.shape[-1] ** 0.5)
        alpha = F.softmax(scores, dim=-1)  # (H,N,M)
        # 融合： (H,N,M) x (M,N,D) -> (H,N,D)
        z_heads = torch.einsum('hnm,mnd->hnd', alpha, V)
        z_heads = z_heads.transpose(0,1).contiguous().view(K.shape[1], -1)  # (N, H*D)
        z_fused = self.out(z_heads)  # (N,D)
        return z_fused, alpha.transpose(1,0)  # 返回 (N,H,M) 的注意力权重


class GatedFusion(nn.Module):
    def __init__(self, hidden_dim):
        super().__init__()
        self.gates = nn.ModuleList([nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim)
        ) for _ in range(0)])  # 占位
        self.proj = nn.Linear(hidden_dim, hidden_dim)  # 共享投影（可选）

    def forward(self, z_list):
        # 如果模态数在构造时未知，用共享门：gate_i = σ(W z_i)
        gates = [torch.sigmoid(self.proj(z)) for z in z_list]     # [(N,D), ...]
        z_fused = torch.stack([g*z for g, z in zip(gates, z_list)], dim=0).sum(0)
        return z_fused, gates  # gates 可用于可解释性





class GCNModel(nn.Module):
    def __init__(self, params, n_entities ,n_relation):
        super(GCNModel, self).__init__()

        self.p = params
        self.convs1 = nn.ModuleList()
        self.convs2 = nn.ModuleList()
        #self.convs3 = nn.ModuleList()

        self.norm1 = torch.nn.LayerNorm(self.p.gcn_dim)
        self.norm2 = torch.nn.LayerNorm(self.p.gcn_dim)
        self.norm3 = torch.nn.LayerNorm(self.p.gcn_dim)

        """initial attention"""
        self.attn_fusion = AttentionFusion(self.p.embed_dim)
        """initial multi_relation"""
        self.compgcn = CompGCNBase(n_entities , n_relation, params )
        self.comp_drop1 = nn.Dropout(self.p.hid_drop)
        self.comp_drop2 = nn.Dropout(self.p.feat_drop)
        ###########################################
        """ RotatE Parameter"""
        self.entity_embedding = nn.Parameter(torch.zeros(n_entities ,self.p.init_dim*2))
        self.relation_embedding = nn.Parameter(torch.zeros(n_relation*2 ,self.p.init_dim))
        self.epsilon = 2.0
        """epsilon 与 gamma一起用于定义嵌入向量的初始化范围   embedding_range = (gamma+epsilon)/hidden_dim"""

        self.gamma = nn.Parameter(
            torch.Tensor([self.p.gamma]),
            requires_grad=False
        )
        self.embedding_range = nn.Parameter(
            torch.Tensor([(self.gamma.item() + self.epsilon) / self.p.init_dim]),
            requires_grad=False
        )


        nn.init.uniform_(
            tensor=self.entity_embedding,
            a=-self.embedding_range.item(),
            b=self.embedding_range.item()
        )
        nn.init.uniform_(
            tensor=self.relation_embedding,
            a=-self.embedding_range.item(),
            b=self.embedding_range.item()
        )

        ###############################################
        for i in range(self.p.gcn_layer):
            in_channels = self.p.init_dim if i == 0 else self.p.gcn_dim
            out_channels = self.p.embed_dim if i == self.p.gcn_layer - 1 else self.p.gcn_dim
            self.convs1.append(GCNConv(in_channels * 2 , out_channels)) if i == 0 else self.convs1.append(GCNConv(in_channels , out_channels))
            self.convs2.append(GCNConv(in_channels , out_channels)) if i != self.p.gcn_layer-1 else self.convs2.append(GATConv(in_channels , out_channels))

        self.edge_mlp = nn.Sequential(
            nn.Linear(self.p.embed_dim, self.p.embed_dim),
            nn.Dropout(0.4),
            nn.ReLU(),
            nn.Linear(self.p.embed_dim, 1)
        )



    def RotatE(self, head_idx, relation_idx, tail_idx):
        pi = 3.14159265358979323846
        head = torch.index_select(
            self.entity_embedding,
            dim=0,
            index=head_idx
        ).unsqueeze(1)
        relation = torch.index_select(
            self.relation_embedding,
            dim=0,
            index=relation_idx
        ).unsqueeze(1)
        tail = torch.index_select(
            self.entity_embedding,
            dim=0,
            index=tail_idx
        ).unsqueeze(1)

        re_head, im_head = torch.chunk(head, 2, dim=2)  # 沿着第二维度分割成两部分
        re_tail, im_tail = torch.chunk(tail, 2, dim=2)

        # Make phases of relations uniformly distributed in [-pi, pi]   将关系的相位映射到[-pi , pi]

        phase_relation = relation / (self.embedding_range.item() / pi)

        re_relation = torch.cos(phase_relation)
        im_relation = torch.sin(phase_relation)


        re_score = re_head * re_relation - im_head * im_relation
        im_score = re_head * im_relation + im_head * re_relation
        re_score = re_score - re_tail
        im_score = im_score - im_tail

        score = torch.stack([re_score, im_score], dim=0)
        score = score.norm(dim=0)

        score = self.gamma.item() - score.sum(dim=2)  # 对应原文中的loss中的gamma
        return score

    def decode(self, z, edge_index):
        # 使用节点特征的点积预测边
        row, col = edge_index
        return (z[row] * z[col]).sum(dim=-1)  # 点积操作
    def classifier(self,z, edge_index):
        src, dst = edge_index  # [2, E]

        # 构造边特征：拼接两端节点表示 [z_i || z_j]
        #edge_feat = torch.cat([z[row], z[col]], dim=-1)  # [E, 2*hidden_dim]
        z_src = z[src]
        z_dst = z[dst]
        h = z_src * z_dst
        # 两层线性层打分，输出 logit
        logits = self.edge_mlp(h).squeeze(-1)  # [E]

        return logits

    def forward(self ,x , edge_index , edge_type, edge_sim):
        """前向传播"""
        z1 = self._kg_mode(edge_index['kg_channel'], self.convs1, self.norm1)
        z2 = self._forward_mode(x['rel_channel'], edge_index['rel_channel'],edge_sim, self.convs2, self.norm2)
        z3 = self._comp_mode(edge_index['comp_channel'],edge_type, self.comp_drop1, self.comp_drop2)

        z_fused, alpha = self.attn_fusion([z1,z2,z3])  #attn_fusion 注意力融合模块
        return z_fused , [z1,z2,z3]

    def _forward_mode(self, x, edge_index, edge_weight, convs, norm):
        for i, conv in enumerate(convs[:-1]):
            x = conv(x, edge_index,edge_weight =edge_weight)
            x = F.relu(norm(x))
            x = F.dropout(x, p=self.p.dropout, training=self.training)
        return convs[-1](x, edge_index)

    def _kg_mode(self, edge_index, convs, norm):
        x = self.entity_embedding
        alpha = 0.1
        for i, conv in enumerate(convs[:-1]):
            out = conv(x, edge_index)
            out = F.relu(norm(out))
            if out.size(-1) != x.size(-1):
                # 动态创建线性投影层（或你也可以在__init__中预定义 self.proj_layers）
                proj = nn.Linear(x.size(-1), out.size(-1), bias = False).to(x.device)
                x = proj(x)
            out = (1-alpha)*out+alpha*x
            x = F.dropout(out, p=self.p.dropout, training=self.training)
        return convs[-1](x, edge_index)
    def _comp_mode(self,edge_index,  edge_type, drop1 , drop2 ):
        x= self.compgcn(edge_index, edge_type , drop1 , drop2)
        return x
    def loss(self,pred ,true_label):
        #return F.binary_cross_entropy(pred,true_label)
        pred = pred.view(-1)
        true_label = true_label.float().view(-1)

        criterion = nn.BCEWithLogitsLoss()
        loss = criterion(pred, true_label)
        return loss

    def rotate_loss(self , pos_score, neg_score):
        pos_logsigmoid = F.logsigmoid(pos_score).squeeze(dim=1)
        neg_logsigmoid = F.logsigmoid(-neg_score).squeeze(dim=1)
        pos_loss = -pos_logsigmoid.mean()
        neg_loss = -neg_logsigmoid.mean()
        loss = (pos_loss + neg_loss) / 2
        return loss

    # contrasive learning
    def contrastive_Loss(self, src, dst):
        scores = torch.matmul(self.norm(src), self.norm(dst.T))
        labels = torch.eye(scores.shape[0]).to(src.device)

        logits = F.sigmoid(scores)
        c_loss = F.binary_cross_entropy(logits.view(1, -1), labels.view(1, -1))

        return c_loss
    def norm(self, x):
        x = F.normalize(x, p=2)
        return x
