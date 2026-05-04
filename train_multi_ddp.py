import os
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:True'
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data.distributed import DistributedSampler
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


# ---------------------------------------------------------------------------
# DDP helpers
# ---------------------------------------------------------------------------

def setup_ddp():
    """Initialise the default process group from env vars set by torchrun."""
    dist.init_process_group(backend="nccl")
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    return local_rank


def cleanup_ddp():
    dist.destroy_process_group()


def is_main_process():
    """True only on rank-0 (or when not running distributed at all)."""
    return not dist.is_available() or not dist.is_initialized() or dist.get_rank() == 0


# ---------------------------------------------------------------------------
# Memory-profiling helpers  (unchanged, but only printed on rank-0)
# ---------------------------------------------------------------------------

def print_snapshot():
    if not is_main_process():
        return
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


# ---------------------------------------------------------------------------
# Dataset helpers  (unchanged)
# ---------------------------------------------------------------------------

def build_filtered_relative_indices(ds, max_sentences=10):
    keep = []
    for i in range(len(ds)):
        item = ds[i]
        sents = item.get('sentence', None)
        if sents is not None and len(sents) < max_sentences:
            keep.append(i)
    return keep


def build_filtered_relative_indices_fast(ds, max_sentences=10):
    if hasattr(ds, 'selected_indices') and hasattr(ds, 'text') and 'sentence' in ds.text:
        keep = []
        for rel_idx, orig_idx in enumerate(ds.selected_indices):
            sents = ds.text['sentence'][orig_idx]
            if sents is not None and len(sents) < max_sentences:
                keep.append(rel_idx)
        return keep
    return build_filtered_relative_indices(ds, max_sentences=max_sentences)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main(args):
    # ------------------------------------------------------------------
    # 1. Initialise DDP
    # ------------------------------------------------------------------
    local_rank = setup_ddp()
    world_size = dist.get_world_size()
    rank = dist.get_rank()

    time_str = datetime.datetime.today().strftime('%m%d%H%M')
    seed = args.seed
    job_id = os.environ.get("JOB_ID")

    # Only rank-0 logs to wandb so metrics aren't duplicated.
    if is_main_process():
        wandb.init(
            project=f"{args.project}",
            name=f"{args.dataset}_{args.model_name}_{job_id}_{time_str}",
            config=args,
        )

    seed_everything(seed=args.seed)

    if is_main_process():
        print(args)
        print(f"create dataset: {args.dataset}")

    # ------------------------------------------------------------------
    # 2. Build datasets  (identical to original)
    # ------------------------------------------------------------------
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
            return getattr(self.dataset, name)

    train_datasets_subset = []
    for train in train_datasets:
        if args.max_sentences:
            train_keep = build_filtered_relative_indices_fast(train, max_sentences=args.max_sentences)
            train_indices = np.random.choice(
                train_keep,
                size=min(args.train_subset, len(train_keep)),
                replace=False,
            ).tolist()
            if is_main_process():
                print(f"Filtered counts {args.max_sentences} -> train: {len(train_keep)}")
        else:
            train_indices = np.random.choice(
                len(train), size=min(args.train_subset, len(train)), replace=False
            ).tolist()
        train_datasets_subset.append(SubsetWithAttrs(train, train_indices))

    dev_datasets_subset = []
    for dev in dev_datasets:
        if args.max_sentences:
            val_keep = build_filtered_relative_indices_fast(dev, max_sentences=args.max_sentences)
            if is_main_process():
                print(f"Filtered counts {args.max_sentences} -> val: {len(val_keep)}")
            dev_indices = val_keep[:min(args.dev_subset, len(val_keep))]
        else:
            dev_indices = list(range(min(args.dev_subset, len(dev))))
        dev_datasets_subset.append(SubsetWithAttrs(dev, dev_indices))

    train_dataset = ConcatDataset(train_datasets_subset)
    val_dataset   = ConcatDataset(dev_datasets_subset)

    test_indices_list = []
    new_test_datasets = {}
    for ds_name in test_datasets.keys():
        if args.max_sentences:
            test_keep = build_filtered_relative_indices_fast(
                test_datasets[ds_name], max_sentences=args.max_sentences
            )
            if is_main_process():
                print(f"Filtered counts {args.max_sentences} -> test: {len(test_keep)}")
            if args.test_subset < len(test_keep):
                test_indices = test_keep[:args.test_subset]
            else:
                test_indices = test_keep
        else:
            n = min(args.test_subset, len(test_datasets[ds_name])) \
                if args.test_subset < min(len_test_dataset) \
                else len(test_datasets[ds_name])
            test_indices = list(range(n))
        test_indices_list.append(test_indices)
        new_test_datasets[ds_name] = SubsetWithAttrs(test_datasets[ds_name], test_indices)

    if is_main_process():
        print(f"Length for running : {len(train_dataset)}, {len(val_dataset)}, {test_indices_list}")

    # ------------------------------------------------------------------
    # 3. Build DataLoaders with DistributedSampler
    # ------------------------------------------------------------------

    def mixed_collate(batch):
        keys = set().union(*(sample.keys() for sample in batch))
        out = {}
        for k in keys:
            out[k] = [sample.get(k, "") for sample in batch]
        return out

    # DistributedSampler replaces shuffle=True for train and gives each
    # rank a non-overlapping shard of the data.
    train_sampler = DistributedSampler(
        train_dataset, num_replicas=world_size, rank=rank, shuffle=True, drop_last=True
    )
    val_sampler = DistributedSampler(
        val_dataset, num_replicas=world_size, rank=rank, shuffle=False, drop_last=True
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,          # per-GPU batch size
        sampler=train_sampler,               # replaces shuffle=True
        pin_memory=True,
        collate_fn=mixed_collate,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.eval_batch_size,
        sampler=val_sampler,
        pin_memory=True,
        collate_fn=mixed_collate,
    )

    # Test loaders: evaluate on rank-0 only (simplest correct approach).
    # If you want multi-GPU inference, add a DistributedSampler here too
    # and gather results with dist.all_gather before scoring.
    test_loaders = {}
    for ds_name, ds in new_test_datasets.items():
        test_loaders[ds_name] = DataLoader(
            ds,
            batch_size=args.eval_batch_size,
            drop_last=False,
            pin_memory=True,
            shuffle=False,
            collate_fn=mixed_collate,
        )

    if is_main_process():
        print("create dataloader successfully")

    # ------------------------------------------------------------------
    # 4. Build model and wrap with DDP
    # ------------------------------------------------------------------
    if is_main_process():
        print("create model")

    args.llm_model_path = llama_model_path[args.llm_model_name]
    torch.cuda.empty_cache()
    reset_peak()

    # Load model onto this rank's GPU
    # dist.barrier()  # sync before model load
    model = load_model[args.model_name](args=args)
    # dist.barrier()  # sync after model load
    model = model.to(local_rank)

    # Wrap with DDP.  find_unused_parameters=True is needed when some
    # parameters aren't used in every forward pass (e.g. LoRA adapters
    # that are frozen).  Set to False if you're sure all params are used
    # to save memory/time.
    model = DDP(model, device_ids=[local_rank], find_unused_parameters=True)

    if is_main_process():
        print("create model successfully")
        print_snapshot()

    # ------------------------------------------------------------------
    # 5. Optimiser  (same as before; access underlying module for params)
    # ------------------------------------------------------------------
    params = [p for _, p in model.module.named_parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(
        [{'params': params, 'lr': args.lr, 'weight_decay': args.wd}],
        betas=(0.9, 0.95),
    )

    if is_main_process():
        trainable_params, all_param = model.module.print_trainable_params()
        print(
            f"trainable params: {trainable_params} || all params: {all_param} "
            f"|| trainable%: {100 * trainable_params / all_param}"
        )
        print_snapshot()

    # ------------------------------------------------------------------
    # 6. Training loop
    # ------------------------------------------------------------------
    updates_per_epoch = len(train_loader) // args.grad_steps
    total_update_steps = args.num_epochs * updates_per_epoch
    warmup_ratio = args.warmup_ratio
    warmup_steps = min(args.warmup_steps, int(round(warmup_ratio * total_update_steps))) 
    global_update_step = 0

    num_training_steps = args.num_epochs * len(train_loader)
    # Only show the progress bar on rank-0 to avoid cluttered output
    progress_bar = tqdm(range(num_training_steps), disable=not is_main_process())

    best_val_loss = float('inf')
    best_epoch = 0

    if is_main_process():
        print("start training")

    for epoch in range(args.num_epochs):

        # Tell the sampler which epoch we're in so shuffling differs each epoch
        train_sampler.set_epoch(epoch)

        model.train()
        epoch_loss, accum_loss = 0., 0.

        for step, batch in enumerate(train_loader):
            reset_peak()
            with peak_region():
                loss = model(batch)
                if torch.isnan(loss):
                    if is_main_process():
                        print(f"NaN loss at step {step}")
                    raise RuntimeError("NaN loss detected")

            epoch_loss += loss.item()
            accum_loss += loss.item()

            if is_main_process():
                print('forward mem:')
                print_snapshot()

            with peak_region():
                (loss / args.grad_steps).backward()

            if is_main_process():
                print('backward mem:')
                print_snapshot()

            if (step + 1) % args.grad_steps == 0:
                clip_grad_norm_(optimizer.param_groups[0]['params'], 1.0)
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

                if is_main_process():
                    lr = optimizer.param_groups[0]["lr"]
                    wandb.log({'Lr': lr})
                    wandb.log({'Accum Loss': accum_loss / args.grad_steps})
                accum_loss = 0.

            if is_main_process():
                print_snapshot()

            progress_bar.update(1)

        # Average epoch loss across all ranks for accurate logging
        epoch_loss_tensor = torch.tensor(epoch_loss, device=local_rank)
        dist.all_reduce(epoch_loss_tensor, op=dist.ReduceOp.AVG)
        epoch_loss_avg = epoch_loss_tensor.item()

        if is_main_process():
            print(f"Epoch: {epoch}|{args.num_epochs}: Train Loss (Epoch Mean): {epoch_loss_avg / len(train_loader)}")
            wandb.log({'Train Loss (Epoch Mean)': epoch_loss_avg / len(train_loader)})

        # ------------------------------------------------------------------
        # Validation
        # ------------------------------------------------------------------
        val_loss = 0.
        model.eval()
        with torch.no_grad():
            for step, batch in enumerate(val_loader):
                loss = model(batch)
                val_loss += loss.item()

        # Average val loss across ranks
        val_loss_tensor = torch.tensor(val_loss, device=local_rank)
        dist.all_reduce(val_loss_tensor, op=dist.ReduceOp.AVG)
        val_loss = val_loss_tensor.item() / len(val_loader)

        if is_main_process():
            print(f"Epoch: {epoch}|{args.num_epochs}: Val Loss: {val_loss}")
            wandb.log({'Val Loss': val_loss})

        # Save checkpoint on rank-0 only
        if is_main_process() and val_loss < best_val_loss:
            best_val_loss = val_loss
            _save_checkpoint_1(model.module, optimizer, epoch, job_id, time_str, args, is_best=True)
            best_epoch = epoch

        if is_main_process():
            print(f'Epoch {epoch} Val Loss {val_loss} Best Val Loss {best_val_loss} Best Epoch {best_epoch}')

        # Broadcast best_epoch from rank-0 so all ranks agree on early-stop
        best_epoch_tensor = torch.tensor(best_epoch, device=local_rank)
        dist.broadcast(best_epoch_tensor, src=0)
        best_epoch = best_epoch_tensor.item()

        if epoch - best_epoch >= args.patience:
            if is_main_process():
                print(f'Early stop at epoch {epoch}')
            break

    if is_main_process():
        print('Finish training!')

    torch.cuda.empty_cache()
    torch.cuda.reset_max_memory_allocated()



    # ---- end of training ----
    dist.barrier()               # everyone finished training cleanly
    rank = dist.get_rank()
    cleanup_ddp()                # destroy process group on ALL ranks

    if rank != 0:
        return  # or sys.exit(0)

    # rank 0 only from here
    del model
    torch.cuda.empty_cache()

    model = load_model[args.model_name](args=args).cuda(0)
    model = _reload_best_model_search(model, job_id, time_str, args)
    model.eval()



    for ds_name, test_loader in test_loaders.items():
        eval_outputs = []
        for step, batch in enumerate(test_loader):
            with torch.no_grad():
                output = model.inference(batch, args.disable_amr, args.save_amr)
                eval_outputs.append(output)
        prefix = ds_name.split("_")[0]
        post_processing_func[prefix](eval_outputs, args, job_id, time_str)




# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    os.environ["TOKENIZERS_PARALLELISM"] = "false"

    args = parse_args_llama()
    main(args)

    torch.cuda.empty_cache()
    torch.cuda.reset_max_memory_allocated()
    gc.collect()