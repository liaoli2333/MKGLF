import torch
from torch import nn
import torch.nn.functional as F
def squash(x, dim=-1):
    """Squash activation function"""
    squared_norm = (x ** 2).sum(dim=dim, keepdim=True)
    scale = squared_norm / (1 + squared_norm)  # 缩放因子，保持方向不变
    return scale * x / (torch.sqrt(squared_norm) + 1e-8)

class CapsuleLayer(nn.Module):
    def __init__(self,input_num_capsule, input_dim_vector, capsule_dim, capsule_num, routings=3):
        super(CapsuleLayer,self).__init__()
        self.input_num_capsule = input_num_capsule
        self.input_dim_vector = input_dim_vector
        self.capsule_dim = capsule_dim
        self.capsule_num = capsule_num
        self.routings = routings

        # 共享权重矩阵 (对应 Keras 中的 self.W)
        self.W = nn.Parameter(
            torch.Tensor(input_num_capsule, capsule_num,
                        input_dim_vector, capsule_dim)
        )
        nn.init.xavier_normal_(self.W)  # Glorot 初始化

        # 路由 logits (对应 Keras 中的 self.b)
        self.register_buffer('b', torch.zeros(1, input_num_capsule, capsule_num, 1, 1))
    def forward(self, x):
        """
        Input shape:  [batch_size, input_num_capsule, input_dim_vector]
        Output shape: [batch_size, capsule_num, capsule_dim]
        """
        batch_size = x.size(0)

        # 扩展维度: [batch, in_caps, 1, in_dim, 1]
        x = x.unsqueeze(2).unsqueeze(4)
        # 复制到每个输出胶囊: [batch, in_caps, out_caps, in_dim, 1]
        x = x.repeat(1, 1, self.capsule_num, 1, 1)

        # 变换: u_hat = W * x
        # W.shape = [in_caps, out_caps, in_dim, out_dim]
        # x.shape = [batch, in_caps, out_caps, in_dim, 1]
        # u_hat.shape = [batch, in_caps, out_caps, out_dim, 1]
        u_hat = torch.matmul(self.W, x)  # 矩阵乘法

        # 动态路由迭代
        b = self.b.repeat(batch_size, 1, 1, 1, 1)  # 扩展到 batch 维度

        for i in range(self.routings):
            # 计算耦合系数 c
            c = F.softmax(b, dim=2)  # dim=2 是输出胶囊维度

            # 加权求和: s = sum(c * u_hat)
            s = (c * u_hat).sum(dim=1, keepdim=True)  # [batch, 1, out_caps, out_dim, 1]
            v = squash(s.squeeze(dim=1), dim=-2)      # [batch, out_caps, out_dim, 1]

            # 更新路由 logits
            if i < self.routings - 1:
                # b = b + u_hat * v
                update = torch.matmul(u_hat.transpose(-1, -2), v.unsqueeze(1))  # [batch, in_caps, out_caps, 1, 1]
                b = b + update

        return v.squeeze(-1)  # 输出 [batch, out_caps, out_dim]