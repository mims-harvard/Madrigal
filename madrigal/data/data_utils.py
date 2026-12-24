import torch
from torch_geometric.data import HeteroData
from torch_geometric.loader import NeighborLoader


def remove_edges_attached_to_nodes(kg_data: HeteroData, test_drugs_to_remove_edges: torch.LongTensor, node_type: str = 'drug'):
    kg_data_filtered = kg_data.clone()
    for edge_type in kg_data_filtered.edge_types:
        if edge_type[0] == 'drug' and edge_type[-1] == 'drug':
            temp = kg_data_filtered[edge_type]['edge_index']
            kg_data_filtered[edge_type]['edge_index'] = temp[:, (~torch.isin(temp[0], test_drugs_to_remove_edges)) & (~torch.isin(temp[1], test_drugs_to_remove_edges))]
        elif edge_type[0] == 'drug':
            temp = kg_data_filtered[edge_type]['edge_index']
            kg_data_filtered[edge_type]['edge_index'] = temp[:, (~torch.isin(temp[0], test_drugs_to_remove_edges))]
        elif edge_type[-1] == 'drug':
            temp = kg_data_filtered[edge_type]['edge_index']
            kg_data_filtered[edge_type]['edge_index'] = temp[:, (~torch.isin(temp[1], test_drugs_to_remove_edges))]
        else:
            pass
    return kg_data_filtered


def sample_kg_data(all_kg_data: HeteroData, batch_drugs: torch.LongTensor, kg_sampling_num_neighbors: int = None, sampler: str = 'neighborloader', num_layers: int = 2, drug_only: bool = True):
    unique_kg_avail_bool = torch.zeros(all_kg_data.x_dict['drug'].shape[0]).bool()  # NOTE: here we use the fact that drugs are sorted so that those with KG are at the front
    unique_kg_avail_bool[batch_drugs[batch_drugs < unique_kg_avail_bool.shape[0]]] = True
    assert (batch_drugs < unique_kg_avail_bool.shape[0]).sum() == unique_kg_avail_bool.sum()
    
    # remove edges attached to nodes, but keep the original nodes (so as not to reindex everything)
    if kg_sampling_num_neighbors is not None and sampler is not None:
        assert num_layers is not None
        if sampler == 'neighborloader':
            if drug_only:
                kg_loader = NeighborLoader(
                    all_kg_data,
                    # Sample `num_neighbors` for each node and each edge type for `num_layers` iterations
                    num_neighbors=[kg_sampling_num_neighbors] * num_layers,
                    # Use full batch for "drug"
                    batch_size=(batch_drugs < unique_kg_avail_bool.shape[0]).sum().item(),
                    input_nodes=('drug', unique_kg_avail_bool),
                )
                kg_batch_data = next(iter(kg_loader))
                kg_drug_index_map = kg_batch_data['drug']['n_id']
            else:
                raise NotImplementedError
                kg_loader = NeighborLoader(
                    all_kg_data,
                    # Sample `num_neighbors` for each node and each edge type for `num_layers` iterations
                    num_neighbors=[kg_sampling_num_neighbors] * num_layers,
                    # Use full batch for "drug"
                    batch_size=(batch_drugs < unique_kg_avail_bool.shape[0]).sum().item(),
                    input_nodes=('drug', unique_kg_avail_bool),
                )
                kg_batch_data = next(iter(kg_loader))
                kg_drug_index_map = kg_batch_data['drug']['n_id']
        else:
            raise NotImplementedError
    else:  # for the cases where we don't want to sample the KG (and the GPU can hold)
        kg_batch_data = all_kg_data.clone()
        kg_drug_index_map = torch.arange(kg_batch_data.x_dict['drug'].shape[0])
    
    return {
        'data': kg_batch_data,
        'drug_index_map': kg_drug_index_map,
    }
