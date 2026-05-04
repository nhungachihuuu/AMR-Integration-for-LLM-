import os 
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:True'
import torch
import wandb
import copy
import gc
from tqdm import tqdm
from torch.utils.data import DataLoader

from src.utils.seed import seed_everything
from src.utils.lr_schedule import adjust_learning_rate,adjust_lr_step
from torch.nn.utils import clip_grad_norm_
from src.config import parse_args_llama
from src.utils.ckpt import _save_checkpoint_1, _reload_best_model, _reload_best_model_search
from src.model import load_model, llama_model_path
from src.dataset import load_dataset
from src.utils.evaluate import eval_funcs
from src.utils.post_processing import post_processing_func
from src.utils.collate import collate_funcs
from src.dataset_strip import load_dataset
from torch.utils.data import Subset
import datetime
import os
from torch.utils.data import ConcatDataset
from contextlib import contextmanager
import pickle
import numpy as np 
import math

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



def main(args):
    time = datetime.datetime.today().strftime('%m%d%H%M')
    seed = args.seed
    job_id = os.environ.get("JOB_ID")
    wandb.init(project=f"{args.project}",
               name=f"{args.dataset}_{args.model_name}_{job_id}_{time}",
               config=args)
    seed_everything(seed=args.seed)

    print(args)
    print(f"create dataset: {args.dataset}")

    train_datasets, dev_datasets, test_datasets = [], [], {}
    len_test_dataset = []
    for ds_name in args.dataset:
        if args.amr_percentage:
            train, dev, test = load_dataset[ds_name].load(args.prompt_type, args.amr_percentage)
        else:
            train, dev, test = load_dataset[ds_name].load(args.prompt_type)
        train_datasets.append(train)
        dev_datasets.append(dev)
        len_test_dataset.append(len(test))
        test_datasets[ds_name] = test
    

    class SubsetWithAttrs(Subset):
        def __getattr__(self, name):
            # Forward attribute lookups to the original dataset
            return getattr(self.dataset, name) 

    # Create subset for testing if needed:
    train_datasets_subset = []
    for train in train_datasets:
        if args.max_sentences:
            train_keep = build_filtered_relative_indices_fast(train, max_sentences=args.max_sentences)
            train_indices = np.random.choice(
                    train_keep,
                    size=min(args.train_subset, len(train_keep)),
                    replace=False
                ).tolist()

            print(f"Filtered counts {args.max_sentences} -> train: {len(train_keep)}")
        else:
            train_indices = np.random.choice(len(train), 
                                    size=min(args.train_subset, len(train)), 
                                    replace=False).tolist()
        train_dataset = SubsetWithAttrs(train, train_indices)
        train_datasets_subset.append(train_dataset)

    dev_datasets_subset = []
    for dev in dev_datasets:
        if args.max_sentences:
            val_keep   = build_filtered_relative_indices_fast(dev,   max_sentences=args.max_sentences)
            print(f"Filtered counts {args.max_sentences} -> val: {len(val_keep)}")
            dev_indices = val_keep[:min(args.dev_subset, len(val_keep))]
        else:
            dev_indices = list(range(min(args.dev_subset, len(dev))))
        dev_dataset = SubsetWithAttrs(dev, dev_indices)
        dev_datasets_subset.append(dev_dataset)


    #Final train and dev dataset
    train_dataset = ConcatDataset(train_datasets_subset)
    val_dataset   = ConcatDataset(dev_datasets_subset)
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
    

    print(f"Length for running : {len(train_dataset)}, {len(val_dataset)}, {test_indices_list}" )


    print("create dataloader")


    def mixed_collate(batch):
        # union of all keys across samples
        keys = set().union(*(sample.keys() for sample in batch))
        out = {}
        for k in keys:
            vals = []
            for sample in batch:
                vals.append(sample.get(k, ""))  # placeholder when missing
            out[k] = vals
        return out


    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, drop_last=True, pin_memory=True, shuffle=True,collate_fn=mixed_collate)
    val_loader = DataLoader(val_dataset, batch_size=args.eval_batch_size, drop_last=True, pin_memory=True, shuffle=False,collate_fn=mixed_collate)

    test_loaders = {}
    for ds_name in new_test_datasets.keys():
        test_loader = DataLoader(new_test_datasets[ds_name], batch_size=args.eval_batch_size, drop_last=False, pin_memory=True, shuffle=False,collate_fn=mixed_collate)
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

    # Step 4 Set Optimizer
    params = [p for _, p in model.named_parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(
        [{'params': params, 'lr': args.lr, 'weight_decay': args.wd},],
        betas=(0.9, 0.95)
    )
    trainable_params, all_param = model.print_trainable_params()
    print(f"trainable params: {trainable_params} || all params: {all_param} || trainable%: {100 * trainable_params / all_param}")
    
    
    # Block for inspect memories
    print_snapshot()

    # Step 5. Training

    # Before training loop
    updates_per_epoch = len(train_loader) // args.grad_steps  # use ceil to be safe
    total_update_steps = args.num_epochs * updates_per_epoch
    warmup_ratio = 0.03  # set between 0.03 and 0.10
    warmup_steps = max(1, int(round(warmup_ratio * total_update_steps)))    
    global_update_step = 0  # do NOT reset per epoch


    num_training_steps = args.num_epochs * len(train_loader)
    progress_bar = tqdm(range(num_training_steps))
    best_val_loss, best_val_acc = float('inf'), -float('inf')
    best_epoch = 0
    print("start training")
    for epoch in range(args.num_epochs):
        

        model.train()
        epoch_loss, accum_loss = 0., 0.

        for step, batch in enumerate(train_loader):
            print(batch.keys())
            
            reset_peak()
            with peak_region():
                loss = model(batch)
                if torch.isnan(loss):
                    print(f"NaN loss at step {step}")
                    print(batch)
                    raise  # Skip this batch
            
            epoch_loss += loss.item()
            accum_loss += loss.item()
            print('forward mem:')
            print_snapshot()
            with peak_region():
                (loss / args.grad_steps).backward()
            print('backward mem:')
            print_snapshot()

            

            if (step + 1) % args.grad_steps == 0:
                clip_grad_norm_(optimizer.param_groups[0]['params'], 1.0)
                # adjust_learning_rate(optimizer.param_groups[0], step / len(train_loader) + epoch, args)
                adjust_lr_step(
                    optimizer.param_groups[0],
                    update_step=global_update_step,
                    total_steps=total_update_steps,
                    base_lr=args.lr,
                    min_lr=args.min_lr,
                    warmup_steps=warmup_steps,
                )
                optimizer.step()
                optimizer.zero_grad()
                global_update_step += 1

                #logging
                lr = optimizer.param_groups[0]["lr"]
                wandb.log({'Lr': lr})
                wandb.log({'Accum Loss': accum_loss / args.grad_steps})
                accum_loss = 0.

            
            # Block for inspect memories
            print_snapshot()

            progress_bar.update(1)

        print(f"Epoch: {epoch}|{args.num_epochs}: Train Loss (Epoch Mean): {epoch_loss / len(train_loader)}")
        wandb.log({'Train Loss (Epoch Mean)': epoch_loss / len(train_loader)})

        
        val_loss = 0.
        model.eval()
        with torch.no_grad():
            for step, batch in enumerate(val_loader):
                loss = model(batch)
                val_loss += loss.item()
            val_loss = val_loss/len(val_loader)
            print(f"Epoch: {epoch}|{args.num_epochs}: Val Loss: {val_loss}")
            wandb.log({'Val Loss': val_loss})


        if val_loss < best_val_loss:
            best_val_loss = val_loss
            _save_checkpoint_1(model, optimizer, epoch, job_id,time,  args, is_best=True)
            best_epoch = epoch

        print(f'Epoch {epoch} Val Loss {val_loss} Best Val Loss {best_val_loss} Best Epoch {best_epoch}')


        if epoch - best_epoch >= args.patience:
            print(f'Early stop at epoch {epoch}')
            break
    print('Finish training !')
    torch.cuda.empty_cache()
    torch.cuda.reset_max_memory_allocated()

    
    
    # Step 5. Evaluating and post processing for each dataset
    model = _reload_best_model_search(model, job_id,time, args)        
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
        post_processing_func[prefix](eval_outputs, args, job_id, time)





if __name__ == "__main__":
    os.environ["TOKENIZERS_PARALLELISM"] = "false"

    args = parse_args_llama()

    main(args)
    torch.cuda.empty_cache()
    torch.cuda.reset_max_memory_allocated()
    gc.collect()
