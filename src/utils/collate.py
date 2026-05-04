import torch
from torch_geometric.utils import mask_to_index, index_to_mask
from torch_geometric.data import HeteroData, Batch

def batch_subgraph(edge_index,
                   node_ids,
                   num_nodes,
                   num_hops=3,
                   fans_out=(50, 50, 50)):

    subset_list, edge_index_sub_list, mapping_list, batch_list = [], [], [], []

    row, col = edge_index
    inc_num = 0
    batch_id = 0

    for node_idx in node_ids:
        subsets = [node_idx.flatten()]
        node_mask = row.new_empty(num_nodes, dtype=torch.bool)

        for _ in range(num_hops):
            node_mask.fill_(False)

            node_mask[subsets[-1]] = True
            edge_mask = torch.index_select(node_mask, 0, row)

            neighbors = col[edge_mask]
            if len(neighbors) > fans_out[_]:
                perm = torch.randperm(len(neighbors))[:fans_out[_]]
                neighbors = neighbors[perm]

            subsets.append(neighbors)

        subset, ind = torch.unique(torch.cat(subsets), return_inverse=True)

        node_mask = index_to_mask(subset, size=num_nodes)
        edge_mask = node_mask[edge_index[0]] & node_mask[edge_index[1]]
        edge_index_sub = edge_index[:, edge_mask]

        # Relabel Node
        node_idx = torch.zeros(node_mask.size(0), dtype=torch.long, device=edge_index.device)
        node_idx[subset] = torch.arange(node_mask.sum().item(), device=edge_index.device)
        edge_index_sub = node_idx[edge_index_sub]

        # Batching Graph
        edge_index_sub += inc_num

        subset_list.append(subset)
        edge_index_sub_list.append(edge_index_sub)
        mapping_list.append(inc_num + ind[0].item())
        batch_list.extend([batch_id for _ in range(len(subset))])

        inc_num += len(subset)
        batch_id += 1

    subset = torch.cat(subset_list)
    mapping = torch.as_tensor(mapping_list)
    batch = torch.as_tensor(batch_list)
    edge_index_sub = torch.cat(edge_index_sub_list, dim=1)

    return subset, edge_index_sub, mapping, batch


def batch_graph(graphs, token_id_doc):
    graphs = graphs
    token_id_doc = token_id_doc    #or something else
    all_graphs = []
    all_span_infos = []
    span_info_unbatch_doc = []
    graph_span_mask_list = []
    graph_span_mask_num_list = []
    # all_node_features = [] no need 
    for example_idx, graph_list in enumerate(graphs):
        span_info = [] 
        flat_seq = [i for sublist in token_id_doc[example_idx] for i in sublist]
        seq_len = len(flat_seq)
        for idx, g in enumerate(graph_list):
            
            all_graphs.append(g)
            span_info.append(g['node'].span)
        span_info_unbatch_doc.append(span_info)
        span_info = torch.cat(span_info, dim=0)
        node_num = span_info.size(0)

        all_span_infos.append(span_info)
        graph_span_mask = torch.arange(seq_len).unsqueeze(0).repeat(node_num, 1)
        graph_span_mask = (graph_span_mask >= span_info[:, 0:1]) & (graph_span_mask <= span_info[:, 1:])
        graph_span_mask = graph_span_mask.half()
        graph_span_mask_list.append(graph_span_mask)
        graph_span_mask_num = torch.sum(graph_span_mask, dim=-1, keepdim=True)
        graph_span_mask_num = (graph_span_mask_num == 0).float() + graph_span_mask_num
        graph_span_mask_num_list.append(graph_span_mask_num)
        
    # Batch graphs 
    batched_graph = Batch.from_data_list(all_graphs)  # Same as dgl.batch(all_graphs)


    return batched_graph, graph_span_mask_list, graph_span_mask_num_list,span_info_unbatch_doc



class GraphCollator_v2(object):
    def __init__(self, graph):
        self.graph = graph

    def __call__(self, original_batch):
        mybatch = {}
        for k in original_batch[0].keys():
            mybatch[k] = [d[k] for d in original_batch]
            # print(f"key : {k}:")
            # print([d[k] for d in original_batch])

        graphs = []
        token_id_doc = []
        for doc_id in mybatch['doc_keys']: 
            # print(doc_id)
            doc_index = self.graph['id'].index(doc_id)
            graphs.extend(self.graph['graph'][doc_index])

        mybatch['graph'] = Batch.from_data_list(graphs)

        return mybatch



class GraphCollator_v4(object):
    def __init__(self, graph):
        self.graph = graph

    def __call__(self, original_batch):
        mybatch = {}
        for k in original_batch[0].keys():
            mybatch[k] = [d[k] for d in original_batch]
            # print(f"key : {k}:")
            # print([d[k] for d in original_batch])

        graphs = []
        token_id_doc = []
        for doc_id,dataset in zip(mybatch['idx'], mybatch['dataset']): 
            
            # print(doc_id)
            doc_index = self.graph['id'].index(doc_id)
            graphs.extend(self.graph['graph'][doc_index])
            print(f"{dataset} : {len(self.graph['graph'][doc_index])}")

        mybatch['graph'] = Batch.from_data_list(graphs)

        return mybatch



def collate_fn_multi(batch):
    """
    Custom collate function to handle variable-length sentence and AMR lists
    """
    collated_batch = {
        'doc_keys': [item['doc_keys'] for item in batch],
        'event_id': [item['event_id'] for item in batch],
        'sentence': [item['sentence'] for item in batch],  # Keep as list of lists
        'task_infos': [item['task_infos'] for item in batch],
        'assistant': [item['assistant'] for item in batch],
        'index': [item['index'] for item in batch],
        'amr_linearized': [item['amr_linearized'] for item in batch],  # Keep as list of lists
        'prompt': [item['prompt'] for item in batch],
    }
    
    return collated_batch

collate_funcs = {
    'multi':collate_fn_multi,
    'rgcn_v2':GraphCollator_v2,
    'single': GraphCollator_v4,
}