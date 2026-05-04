# Injecting semantic knowledge: AMR Integration for Multi-Sentence Tasks with LLMs
Welcome to my master's thesis project. In this project, I examined the utility of AMR for LLMs across multiple downstream tasks, implementing two distinct integration frameworks: instruction fine-tuning with Penman notation and a specialized AMR graph encoder producing soft embeddings.
## Environment setup
```
conda create -n amr python=3.10 -y

conda activate amr

pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124

pip install -r requirements.txt

pip install penman

pip install torch_geometric

pip install flash-attn --no-build-isolation 

pip install pandas scikit-learn seqeval sacrebleu wandb numpy

pip install rouge_score

pip install tensorboard

pip install wandb
```

## Preprocess
Follow the steps in this repo : https://github.com/nhungachihuuu/gasp


## Training
Replace path in `src/model/__init__.py` and `src/dataset/__init__.py`, then run

### For instruction finetuning with single-sentence task
```
python train_single.py\
    --dataset agnews conll paws pubmed snli spider sst wic wmt\
    --model_name llm_amr_single \
    --llm_model_name 8b 
    --prompt_type user_amr \
```
### For instruction finetuning with multi-sentence task
```
python train_multi.py\
    --dataset rams \
    --model_name llm_amr \
    --llm_model_name 8b \
    --prompt_type user_amr \
```
### For training multi-sentence task with graph encoder. 
```
python train_gnn.py\
    --dataset rams \
    --model_name GraphLLM \
    --llm_model_name 8b \
    --prompt_type user_amr_seq \
    --gnn_type rgcn_v2
```
### For measuring perplexity. 
First run claude_amr_to_nld.py to get amr-nld
```
python claude_amr_to_nld.py  
```
Then run

```
python perplexity.py
```

## Reproduction
You may refer to `run/run.sh` for detailed commands for reproductions.
