import os 
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:True'
import torch
import wandb
import copy
import gc
from tqdm import tqdm
from torch.utils.data import DataLoader

from src.utils.seed import seed_everything
from src.utils.lr_schedule import adjust_learning_rate, adjust_lr_step
from torch.nn.utils import clip_grad_norm_
from src.config import parse_args_llama
from src.utils.ckpt import _save_checkpoint_1, _reload_best_model, _reload_best_model_search
from src.model import load_model, llama_model_path
from src.dataset import load_dataset
from src.utils.evaluate import eval_funcs
from src.utils.post_processing import post_processing_func
from src.utils.collate import collate_funcs
from src.dataset import load_dataset
from torch.utils.data import Subset
from  src.utils import post_processing
import datetime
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
               name=f"{args.dataset[0]}_{args.model_name}_{job_id}_{time}",
               config=args)
    seed_everything(seed=args.seed)

    print(args)
    print("create dataset")
    if args.amr_percentage is not None:
        train_dataset, val_dataset, test_dataset = load_dataset[args.dataset[0]].load(args.prompt_type, args.amr_percentage)
    else:
        train_dataset, val_dataset, test_dataset = load_dataset[args.dataset[0]].load(args.prompt_type)
    print(train_dataset[0])

    print("create dataset successfully")

    # 1) FILTER FIRST: compute keep lists on the BASE datasets
    if args.max_sentences:
        train_keep = build_filtered_relative_indices_fast(train_dataset, max_sentences=args.max_sentences)
        val_keep   = build_filtered_relative_indices_fast(val_dataset,   max_sentences=args.max_sentences)
        test_keep  = build_filtered_relative_indices_fast(test_dataset,  max_sentences=args.max_sentences)

        print(f"Filtered counts {args.max_sentences} -> train: {len(train_keep)}, val: {len(val_keep)}, test: {len(test_keep)}")
    # Create subset for testing if needed:
    if args.max_sentences:
        train_indices = np.random.choice(
                train_keep,
                size=min(args.train_subset, len(train_keep)),
                replace=False
            ).tolist()

        # Val/Test: take the first N from filtered pool (preserve order)
        val_indices = val_keep[:min(args.dev_subset, len(val_keep))]
        test_indices = test_keep[:min(args.test_subset, len(test_keep))]

    else:
        train_indices = np.random.choice(len(train_dataset), 
                                    size=min(args.train_subset, len(train_dataset)), 
                                    replace=False).tolist()
        val_indices = list(range(min(args.dev_subset, len(val_dataset))))
        test_indices = list(range(min(args.test_subset, len(test_dataset))))


    class SubsetWithAttrs(Subset):
        def __getattr__(self, name):
            # Forward attribute lookups to the original dataset
            return getattr(self.dataset, name)

    # Usage
    train_dataset = SubsetWithAttrs(train_dataset, train_indices)
    val_dataset = SubsetWithAttrs(val_dataset, val_indices)
    test_dataset = SubsetWithAttrs(test_dataset, test_indices)




    print(f"Length : {len(train_dataset)}, {len(val_dataset)}, {len(test_dataset)}" )

    collate_fn_train = collate_funcs[args.collate_type](train_dataset.graph)
    collate_fn_dev = collate_funcs[args.collate_type](val_dataset.graph)
    collate_fn_test = collate_funcs[args.collate_type](test_dataset.graph)
    print("create dataloader")
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, drop_last=True, pin_memory=True, shuffle=True, collate_fn = collate_fn_train)
    val_loader = DataLoader(val_dataset, batch_size=args.eval_batch_size, drop_last=True, pin_memory=True, shuffle=False, collate_fn = collate_fn_dev)
    test_loader = DataLoader(test_dataset, batch_size=args.eval_batch_size, drop_last=False, pin_memory=True, shuffle=False, collate_fn = collate_fn_test)
    
    print(f"len of val dataset : {len(val_loader.dataset)}")
    print("create dataloader successfully")
    for step, batch in enumerate(val_loader):
        if step == 2:
            break
        print(step)
        # print(f"token id doc: {batch['token_id_doc']}")
        # print(f"span info unbatch: {batch['span_info_unbatch']}")
        # print(f"mask num: {batch['graph_span_mask_num']}")
        # print(f"mask : {batch['graph_span_mask']}")
        # 3. Check per row (node) - how many 1s each node has
        # print("1s per row:", torch.sum(batch['graph_span_mask'][0], dim=1))
        print(f"doc key {batch['doc_keys']}")
        print(f"sentence : {batch['sentence']}")
        print(f"graph : {batch['graph']}")
        
        print("-"*50)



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
    updates_per_epoch = math.ceil(len(train_loader) / args.grad_steps)  # use ceil to be safe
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
            # print(f"batch {step} : {batch.keys()}")
            

            #block for mem
            reset_peak()
            with peak_region():
                loss = model(batch)
                
            epoch_loss += loss.detach().item()
            accum_loss += loss.detach().item()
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

            progress_bar.update(1)

        print(f"Epoch: {epoch}|{args.num_epochs}: Train Loss (Epoch Mean): {epoch_loss / len(train_loader)}")
        wandb.log({'Train Loss (Epoch Mean)': epoch_loss / len(train_loader)})

        
        val_loss = 0.
        model.eval()
        print("start run on val set")
        with torch.no_grad():
            for step, batch in enumerate(val_loader):
                if args.amr_arrange == 'mixed':
                    loss = model.forward_val(batch)
                else:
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

    
    
    # Step 5. Evaluating
    model = _reload_best_model_search(model, job_id,time, args)        
    model.eval()
    eval_outputs = [] 
    progress_bar_test = tqdm(range(len(test_loader)))
    for step, batch in enumerate(test_loader):
        with torch.no_grad():
            output = model.inference(batch,args.disable_amr, args.save_amr)
            eval_outputs.append(output)
        

        progress_bar_test.update(1)


    # Step 6. Post-processing ??????? dont need for now ???
    
    prefix = args.dataset[0].split("_")[0]
    
    post_processing_func[prefix](eval_outputs, args, job_id, time)


if __name__ == "__main__":
    os.environ["TOKENIZERS_PARALLELISM"] = "false"

    args = parse_args_llama()

    main(args)
    torch.cuda.empty_cache()
    torch.cuda.reset_max_memory_allocated()
    gc.collect()
