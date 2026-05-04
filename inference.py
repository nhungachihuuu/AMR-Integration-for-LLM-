import torch
import wandb
import copy
import gc
from tqdm import tqdm
from torch.utils.data import DataLoader

from src.utils.seed import seed_everything
from src.utils.lr_schedule import adjust_learning_rate
from torch.nn.utils import clip_grad_norm_
from src.config import parse_args_llama
from src.utils.ckpt import _save_checkpoint, _reload_best_model, _reload_best_model_search
from src.model import load_model, llama_model_path
from src.dataset import load_dataset
from src.utils.evaluate import eval_funcs
from src.utils.post_processing import post_processing_func
from src.utils.collate import collate_funcs
from src.dataset import load_dataset
from torch.utils.data import Subset
from  src.utils import post_processing
import datetime
import os
from torch.utils.data import ConcatDataset
from contextlib import contextmanager
import pickle



def print_snapshot():
    torch.cuda.synchronize()
    print(f"alloc={torch.cuda.memory_allocated()/1e9:.2f}GB "
          f"reserved={torch.cuda.memory_reserved()/1e9:.2f}GB  "
          f"peak={torch.cuda.max_memory_allocated()/1e9:.2f}GB")



def reset_peak():
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()

@contextmanager
def peak_region():
    reset_peak()
    yield
    torch.cuda.synchronize()

def build_filtered_relative_indices(ds, max_sentences=10):
    """
    Build keep indices RELATIVE to ds (0..len(ds)-1).
    Works for any Dataset that returns dicts with 'sentence'.
    Safe for datasets that have internal selected_indices (e.g., Maven).
    """
    keep = []
    for i in range(len(ds)):
        item = ds[i]  # this uses the dataset's index space correctly
        sents = item.get('sentence', None)
        if sents is not None and len(sents) < max_sentences:
            keep.append(i)
    return keep

def build_filtered_relative_indices_fast(ds, max_sentences=10):
    """
    Optional faster version: if ds has selected_indices and text,
    iterate the RELATIVE positions and inspect text via the mapped original indices.
    Returns indices RELATIVE to ds, not global/original.
    """
    if hasattr(ds, 'selected_indices') and hasattr(ds, 'text') and 'sentence' in ds.text:
        keep = []
        for rel_idx, orig_idx in enumerate(ds.selected_indices):
            sents = ds.text['sentence'][orig_idx]
            if sents is not None and len(sents) < max_sentences:
                keep.append(rel_idx)
        return keep
    # fallback to the safe generic version
    return build_filtered_relative_indices(ds, max_sentences=max_sentences)

class SubsetWithAttrs(Subset):
    def __getattr__(self, name):
        # Forward attribute lookups to the original dataset
        return getattr(self.dataset, name) 

def main(args):
    time_inf = datetime.datetime.today().strftime('%m%d%H%M')
    job_id_inf = os.environ.get("JOB_ID")
    wandb.init(project=f"{args.project}",
               name=f"{args.dataset}_{args.model_name}_{args.job_id}_{args.time}_{args.prompt_type}",
               notes = f"{job_id_inf}_{time_inf}",
               config=args)
    seed_everything(seed=args.seed)

    print(args)
    print(f"create dataset: {args.dataset}")

    test_datasets = {}
    len_test_dataset = []
    for ds_name in args.dataset:
        train, val, test = load_dataset[ds_name].load(args.prompt_type)
        print(test[0])
        len_test_dataset.append(len(test))
        test_datasets[ds_name] = test
    
    
    #Field in maven : doc_keys, event_id, sentence, task_infos, assistant,index,  amr_linearized, prompt
    #Field in rams: : doc_keys, sentence, task_infos, assistant, index, amr_linearized, prompt
    #In the end I decided to add pseudo event id into the ramsdataset class. 


    print("create dataset successfully")


    test_indices_list = []
    if args.test_subset < min(len_test_dataset):

        new_test_datasets = {}
        for ds_name in test_datasets.keys():
            if args.max_sentences:
                test_keep  = build_filtered_relative_indices_fast(test_datasets[ds_name],  max_sentences=args.max_sentences)
                print(f"Filtered counts {args.max_sentences} -> test: {len(test_keep)}")
                test_indices = test_keep[:min(args.test_subset, len(test_keep))]
            else:
                test_indices = list(range(args.test_subset))
            test_indices_list.append(test_indices)
            new_ds = SubsetWithAttrs(test_datasets[ds_name], test_indices) #in here I assume this wont happen !!
            new_test_datasets[ds_name]= new_ds
    else:
        # new_test_datasets = test_datasets
        new_test_datasets = {}
        for ds_name in test_datasets.keys():
            if args.max_sentences:
                test_keep  = build_filtered_relative_indices_fast(test_datasets[ds_name],  max_sentences=args.max_sentences)
                print(f"Filtered counts {args.max_sentences} -> test: {len(test_keep)}")
                test_indices = test_keep[:len(test_keep)]
            else:
                test_indices = list(range(len(test_datasets[ds_name]))) 
            test_indices_list.append(test_indices)
            new_ds = SubsetWithAttrs(test_datasets[ds_name], test_indices) #in here I assume this wont happen !!
            new_test_datasets[ds_name]= new_ds

    print(f"Length for running : {test_indices_list}" )

    
    print("create dataloader")
    collate_fn_test_dict = {}
    for ds_name in new_test_datasets.keys():

        collate_fn_test_dict[ds_name] = collate_funcs['rgcn_v2'](new_test_datasets[ds_name].graph)


    test_loaders = {}
    for ds_name in new_test_datasets.keys():
        test_loader = DataLoader(new_test_datasets[ds_name], batch_size=args.eval_batch_size, drop_last=False, pin_memory=True, shuffle=False, collate_fn = collate_fn_test_dict[ds_name])
        test_loaders[ds_name] = test_loader

    print("create dataloader successfully")
    # Step 3: Build Model
    print("create model")
    args.llm_model_path = llama_model_path[args.llm_model_name]
    
    # Block for inspect memories
    torch.cuda.empty_cache()
    reset_peak()


    model = load_model[args.model_name](args=args)
    print("create model succesfully")

    # Block for inspect memories
    print_snapshot()

    
    
    # Step 5. Evaluating and post processing for each dataset
    model = _reload_best_model_search(model, args.job_id, args.time, args)        
    model.eval()

    #Get result for each dataset: 
    for ds_name in test_loaders.keys():
        test_loader = test_loaders[ds_name]
        eval_outputs = [] 
        progress_bar_test = tqdm(range(len(test_loader)))
        for step, batch in enumerate(test_loader):
            with torch.no_grad():
                output = model.inference(batch,args.disable_amr, args.save_amr)
                eval_outputs.append(output)
        
            progress_bar_test.update(1)
        
        prefix = ds_name.split("_")[0]

        post_processing_func[prefix](eval_outputs, args, job_id_inf, time_inf)





if __name__ == "__main__":
    os.environ["TOKENIZERS_PARALLELISM"] = "false"

    args = parse_args_llama()

    main(args)
    torch.cuda.empty_cache()
    torch.cuda.reset_max_memory_allocated()
    gc.collect()
