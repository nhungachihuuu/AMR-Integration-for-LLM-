# from src.model.graph_llm import GraphLLM
from src.model.llm import LLM
from src.model.llm_amr import LLM_amr
from src.model.graph_llm_bart import GraphLLM_BART
from src.model.llm_amr import LLM_amr
from src.model.graph_llm_gnn_32 import GraphLLM_gnn_32
from src.model.single_task.llm import LLM_single
from src.model.single_task.llm_amr import LLM_AMR_single
from src.model.single_task.graph_llm_32 import Graph_LLM_single




load_model = {
    'llm': LLM,
    'llm_amr':LLM_amr,
    'graph_llm_bart':GraphLLM_BART, 
    "GraphLLM_gnn_32" : GraphLLM_gnn_32,
    'llm_single' : LLM_single,
    'llm_amr_single': LLM_AMR_single,
    'graph_llm_single': Graph_LLM_single,
}


llama_model_path = {
    '7b': 'meta-llama/Llama-3.2-1B',
    '13b': 'meta-llama/Llama-3.1-8B-Instruct',
    'qwen-8b': '/scratch/common_models/Qwen3-8B',
    '8b': '/scratch/common_models/Llama-3.1-8B-Instruct',
    'mixtral-8x7b' : '/scratch/common_models/Mixtral-8x7B-v0.1',
    'llama-70b-instruct': '/scratch/common_models/Meta-Llama-3.1-70B-Instruct'
}
