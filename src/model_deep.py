
import torch
import torch.nn as nn
import torch.nn.functional as F

from torch_geometric.nn import GATConv

from model import apply_pooling, get_pooling_dim


class DeepGATRegressor(nn.Module):

    def __init__(
        self,
        input_dim=6,
        hidden_dim=64,
        dropout=0.1,
        heads=4,
        pooling="combined"
    ):

        super().__init__()

        if hidden_dim % heads != 0:
            raise ValueError(
                "Hidden dimension must be divisible "
                "by the number of attention heads."
            )

        self.dropout = dropout
        self.pooling = pooling

        # Layer 1: Multi-head graph attention
        self.conv1 = GATConv(
            input_dim,
            hidden_dim // heads,
            heads=heads,
            concat=True
        )

        # Layer 2: Graph attention
        self.conv2 = GATConv(
            hidden_dim,
            hidden_dim,
            heads=1,
            concat=False
        )

        # Layer 3: Additional message passing
        self.conv3 = GATConv(
            hidden_dim,
            hidden_dim,
            heads=1,
            concat=False
        )

        # Layer 4: Additional message passing
        self.conv4 = GATConv(
            hidden_dim,
            hidden_dim,
            heads=1,
            concat=False
        )

        # Same pooling and regression as original GAT
        self.regressor = nn.Linear(
            get_pooling_dim(
                hidden_dim,
                pooling
            ),
            1
        )

    def forward(
        self,
        x,
        edge_index,
        batch,
        edge_attr=None
    ):

        # Four message-passing layers
        x = F.relu(
            self.conv1(x, edge_index)
        )

        x = F.relu(
            self.conv2(x, edge_index)
        )

        x = F.relu(
            self.conv3(x, edge_index)
        )

        x = F.relu(
            self.conv4(x, edge_index)
        )

        # Graph-level representation
        x = apply_pooling(
            x,
            batch,
            self.pooling
        )

        x = F.dropout(
            x,
            p=self.dropout,
            training=self.training
        )

        # Molecular solubility prediction
        return self.regressor(x).view(-1)
