import torch
import torch.nn.functional as F

from torch_geometric.nn import SAGPooling, GCNConv
from src.model.gnn_layer.gat_layer import GATConv
from torch import nn
from torch_geometric.data import HeteroData, Batch
from torch_geometric.nn import HeteroConv, GCNConv, RGCNConv

class GCN(torch.nn.Module):
    def __init__(self, in_channels, hidden_channels, out_channels, num_layers, dropout, num_heads=-1):
        super(GCN, self).__init__()
        self.convs = torch.nn.ModuleList()
        self.convs.append(GCNConv(in_channels, hidden_channels))
        self.bns = torch.nn.ModuleList()
        self.bns.append(torch.nn.BatchNorm1d(hidden_channels))
        for _ in range(num_layers - 2):
            self.convs.append(GCNConv(hidden_channels, hidden_channels))
            self.bns.append(torch.nn.BatchNorm1d(hidden_channels))
        self.convs.append(GCNConv(hidden_channels, out_channels))
        self.dropout = dropout

    def reset_parameters(self):
        for conv in self.convs:
            conv.reset_parameters()
        for bn in self.bns:
            bn.reset_parameters()

    def forward(self, x, adj_t, edge_attr=None):
        for i, conv in enumerate(self.convs[:-1]):
            x = conv(x, adj_t)
            x = self.bns[i](x)
            x = F.relu(x)
            x = F.dropout(x, p=self.dropout, training=self.training)
        x = self.convs[-1](x, adj_t)
        return x, edge_attr


class GAT(torch.nn.Module):
    def __init__(self, in_channels, hidden_channels, out_channels, num_layers, dropout, num_heads=4):
        super(GAT, self).__init__()
        self.convs = torch.nn.ModuleList()
        self.convs.append(GATConv(in_channels, hidden_channels, heads=num_heads, concat=False))
        self.bns = torch.nn.ModuleList()
        self.bns.append(torch.nn.BatchNorm1d(hidden_channels))
        for _ in range(num_layers - 2):
            self.convs.append(GATConv(hidden_channels, hidden_channels, heads=num_heads, concat=False))
            self.bns.append(torch.nn.BatchNorm1d(hidden_channels))
        self.convs.append(GATConv(hidden_channels, out_channels, heads=num_heads, concat=False))
        self.dropout = dropout

    def reset_parameters(self):
        for conv in self.convs:
            conv.reset_parameters()
        for bn in self.bns:
            bn.reset_parameters()

    def forward(self, x, edge_index, edge_attr=None):
        for i, conv in enumerate(self.convs[:-1]):
            x, edge_attr = conv(x, edge_index=edge_index, edge_attr=edge_attr, )
            x = self.bns[i](x)
            x = F.relu(x)
            x = F.dropout(x, p=self.dropout, training=self.training)
        x, edge_attr = self.convs[-1](x, edge_index=edge_index, edge_attr=edge_attr)
        return x, edge_attr


class PyGRelGraphConvLayer(nn.Module):
    """PyTorch Geometric version of your RelGraphConvLayer"""
    def __init__(self, in_feat, out_feat, num_relations, num_bases=None, 
                 bias=True, activation=None, self_loop=False, dropout=0.0):
        super().__init__()
        self.in_feat = in_feat
        self.out_feat = out_feat
        self.num_relations = num_relations
        self.activation = activation
        self.self_loop = self_loop
        self.dropout = nn.Dropout(dropout)
        
        # Create HeteroConv with different relations
        conv_dict = {}
        for i in range(num_relations):
            conv_dict[('node', str(i), 'node')] = GCNConv(in_feat, out_feat, bias=False)
        
        self.conv = HeteroConv(conv_dict, aggr='sum')
        
        # Bias
        if bias:
            self.h_bias = nn.Parameter(torch.Tensor(out_feat))
            nn.init.zeros_(self.h_bias)
        else:
            self.h_bias = None
        
        # Self-loop weight
        if self_loop:
            self.loop_weight = nn.Parameter(torch.Tensor(in_feat, out_feat))
            nn.init.xavier_uniform_(self.loop_weight, gain=nn.init.calculate_gain('relu'))
        else:
            self.loop_weight = None
    
    def forward(self, x_dict, edge_index_dict):
        # Apply convolution
        out = self.conv(x_dict, edge_index_dict)
        
        # Apply self-loop, bias, activation
        if 'node' in out:
            h = out['node']
            
            if self.loop_weight is not None:
                h = h + torch.matmul(x_dict['node'], self.loop_weight)
            
            if self.h_bias is not None:
                h = h + self.h_bias
            
            if self.activation is not None:
                h = self.activation(h)
            
            h = self.dropout(h)
            out['node'] = h
        
        return out



class PyGGCN_layers(nn.Module):
    """PyTorch Geometric version of your GCN_layers"""
    def __init__(self, input_size = 4096,projector_hid_dim = 2048, hidden_size=768, gcn_layers=3, n_edge_types=17):
        super().__init__()
        self.gcn_layers = gcn_layers
        activation_func = nn.ReLU()
        
        self.GCN_layers = nn.ModuleList([
            PyGRelGraphConvLayer(hidden_size, hidden_size, n_edge_types,
                               activation=activation_func, self_loop=False, dropout=0.3)
            for _ in range(gcn_layers)
        ])

        self.input_projector = nn.Sequential(
            nn.Linear(input_size, projector_hid_dim),
            nn.ReLU(),
            nn.Dropout(0.1), 
            nn.Linear(projector_hid_dim, hidden_size),
        )
        
        self.middle_layer = nn.Sequential(
            nn.Linear(hidden_size * (gcn_layers + 1), hidden_size),
            activation_func,
            nn.Dropout(0.1),
            nn.Linear(hidden_size, projector_hid_dim),
            nn.ReLU(),
            nn.Dropout(0.1), 
            nn.Linear(projector_hid_dim, input_size),
        )
    
    def forward(self, batch_data, node_features):
        """
        Args:
            batch_data: Batched PyG HeteroData
            node_features: Node features tensor
        """
        node_features = self.input_projector(node_features)
        feature_bank = [node_features]
        
        # Prepare x_dict for HeteroConv
        x_dict = {'node': node_features}
        
        for layer in self.GCN_layers:
            x_dict = layer(x_dict, batch_data.edge_index_dict)
            feature_bank.append(x_dict['node'])
        
        # Concatenate and apply final layer
        feature_bank = torch.cat(feature_bank, dim=-1)
        feature_bank = self.middle_layer(feature_bank)
        
        return feature_bank



class ImprovedPyGRelGraphConvLayer(nn.Module):
    """Improved version using RGCNConv with basis decomposition"""
    def __init__(self, in_feat, out_feat, num_relations, num_bases=None,
                 bias=True, activation=None, dropout=0.0):
        super().__init__()
        self.in_feat = in_feat
        self.out_feat = out_feat
        self.num_relations = num_relations
        self.activation = activation
        
        # Use basis decomposition for parameter efficiency
        if num_bases is None:
            num_bases = min(num_relations, max(1, num_relations // 4))
        
        # RGCNConv handles multiple relations efficiently
        self.conv = RGCNConv(
            in_feat, 
            out_feat, 
            num_relations,
            num_bases=num_bases,
            bias=bias,
            aggr='mean'  # Mean aggregation is more stable than sum
        )
        
        # Layer normalization for stability
        self.norm = nn.LayerNorm(in_feat)
        
        # Dropout
        self.dropout = nn.Dropout(dropout)
        
    def forward(self, x, edge_index, edge_type):
        """
        Args:
            x: Node features [num_nodes, in_feat]
            edge_index: Edge indices [2, num_edges]
            edge_type: Edge types [num_edges]
        """

        z = self.norm(x)
        if self.activation is not None:
            z = self.activation(z)

        # Conv on normalized/activated input
        h = self.conv(z, edge_index, edge_type)
        
        # Dropout
        h = self.dropout(h)
        
        return h


class ImprovedPyGGCN(nn.Module):
    """Improved GCN with better practices"""
    def __init__(self, input_size=4096, projector_hid_dim=2048, 
                 hidden_size=768, gcn_layers=3, n_edge_types=17):
        super().__init__()
        self.gcn_layers = gcn_layers
        self.hidden_size = hidden_size
        
        # Input projection
        self.input_projector = nn.Sequential(
            nn.Linear(input_size, projector_hid_dim),
            nn.LayerNorm(projector_hid_dim),  # Add normalization
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(projector_hid_dim, hidden_size),
        )
        
        # GCN layers with residual connections
        self.GCN_layers = nn.ModuleList([
            ImprovedPyGRelGraphConvLayer(
                hidden_size, 
                hidden_size, 
                n_edge_types,
                num_bases=max(1, n_edge_types // 4),  # Basis decomposition
                activation=nn.ReLU(),
                dropout=0.3
            )
            for _ in range(gcn_layers)
        ])

        self.pool = SAGPooling(
                hidden_size, 
                ratio=0.5,
                # GNN=RGCNConv,  # Use RGCN for scoring (handles edge types)
                # multiplier=1,
                # nonlinearity=torch.tanh
            )


        # Use weighted combination instead of simple concatenation
        # self.layer_weights = nn.Parameter(torch.ones(gcn_layers + 1))
        
        # Output projection
        self.output_projector = nn.Sequential(
            nn.Linear(hidden_size, projector_hid_dim),
            nn.LayerNorm(projector_hid_dim),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(projector_hid_dim, input_size),
        )
        
    def forward(self, x, edge_index, edge_type,batch):
        """
        Args:
            x: Node features [num_nodes, input_size]
            edge_index: Edge indices [2, num_edges]
            edge_type: Edge types [num_edges]
            batch: Batch assignment for each node (optional)
        """
        # Input validation
        assert x.size(1) == self.input_projector[0].in_features, \
            f"Expected input size {self.input_projector[0].in_features}, got {x.size(1)}"
                # Convert input to fp32 if it's fp16
        # if x.dtype == torch.float16:
        #     x = x.float()
        
        # Project input
        h = self.input_projector(x)
        
        # Store initial features
        h_prev = h
        
        # # Weighted feature aggregation
        # weighted_features = self.layer_weights[0] * h
        
        # Apply GCN layers with residual connections
        for i, layer in enumerate(self.GCN_layers):
            h = layer(h, edge_index, edge_type)
            
            # Residual connection
            h = h + h_prev
            h_prev = h
            
        out = self.output_projector(h)

        
        return out




load_gnn_model = {
    'gcn': GCN,
    'gat': GAT,
    'rgcn': PyGGCN_layers,
    'rgcn_v2': ImprovedPyGGCN,
}