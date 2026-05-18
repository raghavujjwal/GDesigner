import torch
import torch.nn.functional as F

try:
    from torch_geometric.nn import GCNConv
except Exception:
    GCNConv = None


class SimpleGCNConv(torch.nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.linear = torch.nn.Linear(in_channels, out_channels)

    def reset_parameters(self):
        self.linear.reset_parameters()

    def forward(self, x, edge_index):
        num_nodes = x.size(0)
        device = x.device
        adjacency = torch.eye(num_nodes, device=device, dtype=x.dtype)
        if edge_index.numel():
            rows, cols = edge_index.to(device)
            adjacency[rows, cols] = 1.0
        degree = adjacency.sum(dim=1).clamp(min=1.0)
        norm = degree.pow(-0.5)
        adjacency = norm[:, None] * adjacency * norm[None, :]
        return self.linear(adjacency @ x)

class GCN(torch.nn.Module):
    def __init__(self, in_channels, hidden_channels, out_channels):
        super().__init__()
        conv_cls = GCNConv or SimpleGCNConv
        self.conv1 = conv_cls(in_channels, hidden_channels)
        self.conv2 = conv_cls(hidden_channels, out_channels)

    def reset_parameters(self):
        self.conv1.reset_parameters()
        self.conv2.reset_parameters()

    def forward(self, x, edge_index):
        x = F.relu(self.conv1(x, edge_index))
        x = F.dropout(x, p=0.5, training=self.training)
        x = self.conv2(x, edge_index)
        return F.log_softmax(x, dim=1)

class MLP(torch.nn.Module):
    def __init__(self, input_size, hidden_size, output_size):
        super(MLP, self).__init__()
        self.fc1 = torch.nn.Linear(input_size, hidden_size)
        self.fc2 = torch.nn.Linear(hidden_size, output_size)
        self.relu = torch.nn.ReLU()

    def forward(self, x):
        x = self.relu(self.fc1(x))
        x = self.fc2(x)
        return x
