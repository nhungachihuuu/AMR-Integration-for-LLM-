import pandas as pd
import os 
import json
import pandas as pd
import re
from src.utils.maven.maven_post_processing import main as maven_post_processing
from src.utils.maven.mavenv2_post_processing import main as maven2_post_processing
import wandb
from src.utils.evaluate import eval_funcs
from src.utils.evaluate_cnn.rouge import evaluate_rouge_from_csv
from sklearn.metrics import precision_recall_fscore_support, accuracy_score, f1_score
from seqeval.metrics import f1_score as f1_score_seqeval
from seqeval.metrics import precision_score as precision_score_seqeval
from seqeval.metrics import recall_score as recall_score_seqeval
from src.utils.legal.legalbench.evaluation import evaluate as evaluate_legal
from sacrebleu import corpus_bleu
import ast
from src.utils.spider.evaluation import get_metrics_spider


HOMEPATH = '/scratch/hoanguyen/thesis/graphprompter-working'
rams_eval_path = '/scratch/hoanguyen/thesis/graphprompter_out/dataset/rams/test_filtered_filtered.jsonlines'
spider_table_dir = '/scratch/hoanguyen/thesis/graphprompter_out/dataset/spider/tables.json'
spider_db_dir = '/scratch/hoanguyen/thesis/graphprompter-working/database'
spider_gold_dir = '/scratch/hoanguyen/thesis/graphprompter_out/dataset/spider/gold_test.sql'

def post_processing_rams(eval_outputs, csv_out_path):
    all_rows = []
    # Decide globally whether to include AMR
    include_amr = all('AMR' in batch for batch in eval_outputs)
    for batch in eval_outputs:
        print(batch.keys())

        indices = batch['Index']
        doc_keys = batch['Doc_keys']
        input = batch['Input']
        # input_amr = batch['AMR']
        outputs = batch['Output']
        golds = batch['Gold']
        if include_amr:
            amrs = batch['AMR']  # safe because include_amr ensures presence
            for i, d, inp, amrs, outp, gold in zip(indices, doc_keys, input, amrs, outputs, golds):
                all_rows.append({
                    'Index': i,
                    'Doc_keys': d,
                    'Input': inp,
                    'AMR': amrs,
                    'Output': outp,
                    'Gold': gold
                    })
        else: 
            # Create individual rows
            for i, d, inp,  o, g in zip(indices, doc_keys, input, outputs, golds):
                all_rows.append({
                    'Index': i,
                    'Doc_keys': d,
                    'Input': inp, 
                    'Output': o,
                    'Gold': g
                })

    # Create DataFrame and save
    df = pd.DataFrame(all_rows)
    parent_dir = os.path.dirname(csv_out_path)
    os.makedirs(parent_dir, exist_ok=True)
    df.to_csv(csv_out_path, index=False)
    return df



def post_processing_rams_new(eval_outputs, args, job_id, time):
    all_rows = []
    # Decide globally whether to include AMR
    include_amr = all('AMR' in batch for batch in eval_outputs)
    for batch in eval_outputs:
        print(batch.keys())

        indices = batch['Index']
        doc_keys = batch['Doc_keys']
        input = batch['Input']
        # input_amr = batch['AMR']
        outputs = batch['Output']
        golds = batch['Gold']
        if include_amr:
            amrs = batch['AMR']  # safe because include_amr ensures presence
            for i, d, inp, amrs, outp, gold in zip(indices, doc_keys, input, amrs, outputs, golds):
                all_rows.append({
                    'Index': i,
                    'Doc_keys': d,
                    'Input': inp,
                    'AMR': amrs,
                    'Output': outp,
                    'Gold': gold
                    })
        else: 
            # Create individual rows
            for i, d, inp,  o, g in zip(indices, doc_keys, input, outputs, golds):
                all_rows.append({
                    'Index': i,
                    'Doc_keys': d,
                    'Input': inp, 
                    'Output': o,
                    'Gold': g
                })

    # Create DataFrame and save
    df = pd.DataFrame(all_rows)
    csv_out_path = f"{HOMEPATH}/prediction/rams_{job_id}_{time}.csv"
    results_save_path = f"{HOMEPATH}/prediction/rams_full_res_{job_id}_{time}.csv"
    metric_save_path = f"{HOMEPATH}/evaluation/rams_{job_id}_{time}.json"
    # parent_dir = os.path.dirname(args.csv_out_path_test)
    # os.makedirs(parent_dir, exist_ok=True)
    df.to_csv(csv_out_path, index=False)
    results, metrics = eval_funcs['rams'](csv_out_path,rams_eval_path, f"{HOMEPATH}/prediction/preds_for_scorer_test_{job_id}_{time}.jsonl")

    with open(results_save_path, 'w') as f:
        json.dump(results, f)  # Pretty-printed JSON
    with open(metric_save_path, 'w') as f:
        json.dump(metrics, f)  # Pretty-printed JSON
    
    print(f"\n✓ Pipeline ended - Evaluation results saved to: {results_save_path}")
    print(metrics)
    wandb.log({
    "rams/test/f1": metrics['f1'],
    "rams/test/precision": metrics['precision'], 
    "rams/test/recall": metrics['recall']
    })

def post_processing_rams_fsdp(all_predictions,test_dataset, prompts, job_id, time):

    results = []
    for i, output in enumerate(all_predictions):
        result = {
            "Index": test_dataset[i]["index"],
            "Doc_keys": test_dataset[i]["doc_keys"],
            "Input": prompts[i],    
            "Output": output,
            "Gold": test_dataset[i]["assistant"],
        }
        # print(result)
        results.append(result)

    df = pd.DataFrame(result)
    csv_out_path = f"{HOMEPATH}/prediction/rams_{job_id}_{time}.csv"
    results_save_path = f"{HOMEPATH}/prediction/rams_full_res_{job_id}_{time}.csv"
    metric_save_path = f"{HOMEPATH}/evaluation/rams_{job_id}_{time}.json"
    # parent_dir = os.path.dirname(args.csv_out_path_test)
    # os.makedirs(parent_dir, exist_ok=True)
    df.to_csv(csv_out_path, index=False)
    results, metrics = eval_funcs['rams'](csv_out_path, rams_eval_path, f"{HOMEPATH}/prediction/preds_for_scorer_test_{job_id}_{time}.jsonl")

    with open(results_save_path, 'w') as f:
        json.dump(results, f)  # Pretty-printed JSON
    with open(metric_save_path, 'w') as f:
        json.dump(metrics, f)  # Pretty-printed JSON
    
    print(f"\n✓ Pipeline ended - Evaluation results saved to: {results_save_path}")
    print(metrics)
    return df,metrics
    # wandb.log({
    # "rams/test/f1": metrics['f1'],
    # "rams/test/precision": metrics['precision'], 
    # "rams/test/recall": metrics['recall']
    # })


def post_processing_maven(eval_outputs, args, job_id, time):
    maven_post_processing(
        eval_outputs=eval_outputs,
        test_questions_path="dataset/maven/test_questions.jsonl",
        args=args,
        job_id = job_id,
        time=time,
    )


def post_processing_maven2(eval_outputs, args, job_id, time):
    maven2_post_processing(
        eval_outputs=eval_outputs,
        test_questions_path="dataset/maven/test_questions_v2.jsonl",
        args=args,
        job_id = job_id,
        time=time,
    )

def post_processing_maven2_v3(eval_outputs, args, job_id, time):
    maven2_post_processing(
        eval_outputs=eval_outputs,
        test_questions_path="dataset/maven/v3/test_questions_v3.jsonl",
        args=args,
        job_id = job_id,
        time=time,
    )

def post_processing_cnn(eval_outputs, args, job_id, time):
    all_rows = []
    # Decide globally whether to include AMR
    include_amr = all('AMR' in batch for batch in eval_outputs)
    for batch in eval_outputs:
        print(batch.keys())

        indices = batch['Index']
        doc_keys = batch['Doc_keys']
        input = batch['Input']
        # input_amr = batch['AMR']
        outputs = batch['Output']
        golds = batch['Gold']
        if include_amr:
            amrs = batch['AMR']  # safe because include_amr ensures presence
            for i, d, inp, amrs, outp, gold in zip(indices, doc_keys, input, amrs, outputs, golds):
                all_rows.append({
                    'Index': i,
                    'Doc_keys': d,
                    'Input': inp,
                    'AMR': amrs,
                    'Output': outp,
                    'Gold': gold
                    })
        else: 
            # Create individual rows
            for i, d, inp,  o, g in zip(indices, doc_keys, input, outputs, golds):
                all_rows.append({
                    'Index': i,
                    'Doc_keys': d,
                    'Input': inp, 
                    'Output': o,
                    'Gold': g
                })

    # Create DataFrame and save
    df = pd.DataFrame(all_rows)


    csv_out_path = f"{HOMEPATH}/prediction/cnn_{job_id}_{time}.csv"
    results_save_path = f"{HOMEPATH}/prediction/cnn_full_res_{job_id}_{time}.csv"
    # parent_dir = os.path.dirname(args.csv_out_path_test)
    # os.makedirs(parent_dir, exist_ok=True)


    df.to_csv(csv_out_path, index=False)
    detailed_results, summary_metrics = evaluate_rouge_from_csv(csv_out_path, "Gold", "Output")

    detailed_results.to_csv(results_save_path, index=False)
    
    print(f"\n✓ Pipeline ended - Evaluation results saved to: {results_save_path}")
    wandb.log({
    "cnn/test/rouge1": summary_metrics['rouge1'],
    "cnn/test/rouge2": summary_metrics['rouge2'], 
    "cnn/test/rougeL": summary_metrics['rougeL']
    })  

def post_processing_anli(eval_outputs, args, job_id, time):
    all_rows = []
    # Decide globally whether to include AMR
    include_amr = all('AMR' in batch for batch in eval_outputs)
    for batch in eval_outputs:
        print(batch.keys())

        indices = batch['Index']
        doc_keys = batch['Doc_keys']
        input = batch['Input']
        # input_amr = batch['AMR']
        outputs = batch['Output']
        golds = batch['Gold']
        if include_amr:
            amrs = batch['AMR']  # safe because include_amr ensures presence
            for i, d, inp, amrs, outp, gold in zip(indices, doc_keys, input, amrs, outputs, golds):
                all_rows.append({
                    'Index': i,
                    'Doc_keys': d,
                    'Input': inp,
                    'AMR': amrs,
                    'Output': outp,
                    'Gold': gold
                    })
        else: 
            # Create individual rows
            for i, d, inp,  o, g in zip(indices, doc_keys, input, outputs, golds):
                all_rows.append({
                    'Index': i,
                    'Doc_keys': d,
                    'Input': inp, 
                    'Output': o,
                    'Gold': g
                })

    # Create DataFrame and save
    df = pd.DataFrame(all_rows)


    csv_out_path = f"{HOMEPATH}/anli_{job_id}_{time}.csv"
    results_save_path = f"{HOMEPATH}/anli_full_res_{job_id}_{time}.csv"
    # parent_dir = os.path.dirname(args.csv_out_path_test)
    # os.makedirs(parent_dir, exist_ok=True)


    df.to_csv(csv_out_path, index=False)
    references = df['Gold'].to_list()
    predictions = df['Output'].to_list()
    acc = accuracy_score(references, predictions)
    macro_p, macro_r, macro_f1, _ = precision_recall_fscore_support(
        references, predictions, average='macro', zero_division=0
    )
    results =  {
        'accuracy': acc,
        'macro_precision': macro_p,
        'macro_recall': macro_r,
        'macro_f1': macro_f1
    }

    with open(results_save_path, 'w') as f:
        json.dump(results, f)  # Pretty-printed JSON
    
    print(f"\n✓ Pipeline ended - Evaluation results saved to: {results_save_path}")
    wandb.log({
    "anli/test/f1": results['macro_f1'],
    "anli/test/precision": results['macro_precision'], 
    "anli/test/recall": results['macro_recall'],
    "anli/test/acc": results['accuracy'],
    })  

def post_processing_legal(eval_outputs, args, job_id, time):
    all_rows = []
    # Decide globally whether to include AMR
    include_amr = all('AMR' in batch for batch in eval_outputs)
    for batch in eval_outputs:
        print(batch.keys())

        indices = batch['Index']
        doc_keys = batch['Doc_keys']
        input = batch['Input']
        # input_amr = batch['AMR']
        outputs = batch['Output']
        golds = batch['Gold']
        if include_amr:
            amrs = batch['AMR']  # safe because include_amr ensures presence
            for i, d, inp, amrs, outp, gold in zip(indices, doc_keys, input, amrs, outputs, golds):
                all_rows.append({
                    'Index': i,
                    'Doc_keys': d,
                    'Input': inp,
                    'AMR': amrs,
                    'Output': outp,
                    'Gold': gold
                    })
        else: 
            # Create individual rows
            for i, d, inp,  o, g in zip(indices, doc_keys, input, outputs, golds):
                all_rows.append({
                    'Index': i,
                    'Doc_keys': d,
                    'Input': inp, 
                    'Output': o,
                    'Gold': g
                })

    # Create DataFrame and save
    df = pd.DataFrame(all_rows)


    csv_out_path = f"{HOMEPATH}/prediction/legal_{job_id}_{time}.csv"
    results_save_path = f"{HOMEPATH}/prediction/legal_full_res_{job_id}_{time}.csv"
    # parent_dir = os.path.dirname(args.csv_out_path_test)
    # os.makedirs(parent_dir, exist_ok=True)


    df.to_csv(csv_out_path, index=False)

    results = {}
    # no no, in here u need to calculate each score for each task , need 6 score here 
    task_list = ['consumer_contracts_qa', 'contract_qa', 'privacy_policy_entailment', 'insurance_policy_interpretation', 'function_of_decision_section', 'supply_chain_disclosure_best_practice_accountability']
    df["clean_name"] = df["Doc_keys"].str.rsplit("_", n=1).str[0]
    for task in task_list:
        filtered_df = df[df["clean_name"] == task]
        references = filtered_df['Gold'].to_list()
        predictions = filtered_df['Output'].to_list()
        acc = evaluate_legal(task, predictions, references)
        results[task]= acc

    with open(results_save_path, 'w') as f:
        json.dump(results, f)  # Pretty-printed JSON
    
    print(f"\n✓ Pipeline ended - Evaluation results saved to: {results_save_path}")
    wandb.log({
    "legal/consumer_contracts_qa": results['consumer_contracts_qa'],
    "legal/contract_qa": results['contract_qa'],
    "legal/privacy_policy_entailment": results['privacy_policy_entailment'],
    "legal/insurance_policy_interpretation": results['insurance_policy_interpretation'],
    "legal/function_of_decision_section": results['function_of_decision_section'],
    "legal/supply_chain_disclosure_best_practice_accountability": results['supply_chain_disclosure_best_practice_accountability'],
    }) 

def post_processing_logiqa(eval_outputs, args, job_id, time):
    all_rows = []
    # Decide globally whether to include AMR
    include_amr = all('AMR' in batch for batch in eval_outputs)
    for batch in eval_outputs:
        print(batch.keys())

        indices = batch['Index']
        doc_keys = batch['Doc_keys']
        input = batch['Input']
        # input_amr = batch['AMR']
        outputs = batch['Output']
        golds = batch['Gold']
        if include_amr:
            amrs = batch['AMR']  # safe because include_amr ensures presence
            for i, d, inp, amrs, outp, gold in zip(indices, doc_keys, input, amrs, outputs, golds):
                all_rows.append({
                    'Index': i,
                    'Doc_keys': d,
                    'Input': inp,
                    'AMR': amrs,
                    'Output': outp,
                    'Gold': gold
                    })
        else: 
            # Create individual rows
            for i, d, inp,  o, g in zip(indices, doc_keys, input, outputs, golds):
                all_rows.append({
                    'Index': i,
                    'Doc_keys': d,
                    'Input': inp, 
                    'Output': o,
                    'Gold': g
                })

    # Create DataFrame and save
    df = pd.DataFrame(all_rows)


    csv_out_path = f"{HOMEPATH}/prediction/logiqa_{job_id}_{time}.csv"
    results_save_path = f"{HOMEPATH}/prediction/logiqa_full_res_{job_id}_{time}.csv"
    # parent_dir = os.path.dirname(args.csv_out_path_test)
    # os.makedirs(parent_dir, exist_ok=True)


    df.to_csv(csv_out_path, index=False)
    references = df['Gold'].str.lower().to_list()
    predictions = df['Output'].str.lower().to_list()
    accuracy = sum(p == r for p, r in zip(predictions, references)) / len(predictions)

    results =  {
        'accuracy': accuracy,
    }

    with open(results_save_path, 'w') as f:
        json.dump(results, f)  # Pretty-printed JSON
    
    print(f"\n✓ Pipeline ended - Evaluation results saved to: {results_save_path}")
    wandb.log({
    "logiqa/accuracy": results['accuracy'],
    })  


def post_processing_snli(eval_outputs, args, job_id, time):
    all_rows = []
    # Decide globally whether to include AMR
    include_amr = all('AMR' in batch for batch in eval_outputs)
    for batch in eval_outputs:
        print(batch.keys())

        indices = batch['Idx']
        input = batch['Input']
        # input_amr = batch['AMR']
        outputs = batch['Output']
        golds = batch['Gold']
        if include_amr:
            amrs = batch['AMR']  # safe because include_amr ensures presence
            for i, inp, amrs, outp, gold in zip(indices, input, amrs, outputs, golds):
                all_rows.append({
                    'Idx': i,
                    'Input': inp,
                    'AMR': amrs,
                    'Output': outp,
                    'Gold': gold
                    })
        else: 
            # Create individual rows
            for i, inp,  o, g in zip(indices, input, outputs, golds):
                all_rows.append({
                    'Idx': i,
                    'Input': inp, 
                    'Output': o,
                    'Gold': g
                })

    # Create DataFrame and save
    df = pd.DataFrame(all_rows)


    csv_out_path = f"{HOMEPATH}/snli_{job_id}_{time}.csv"
    results_save_path = f"{HOMEPATH}/snli_full_res_{job_id}_{time}.csv"
    # parent_dir = os.path.dirname(args.csv_out_path_test)
    # os.makedirs(parent_dir, exist_ok=True)


    df.to_csv(csv_out_path, index=False)
    references = df['Gold'].str.lower().str.strip().to_list()
    predictions = df['Output'].str.lower().str.strip().to_list()
    acc = accuracy_score(references, predictions)
    f1_macro = f1_score(references, predictions, average='macro')
    results =  {
        'accuracy': acc,
        'f1': f1_macro
    }

    with open(results_save_path, 'w') as f:
        json.dump(results, f)  # Pretty-printed JSON
    
    print(f"\n✓ Pipeline ended - Evaluation results saved to: {results_save_path}")
    wandb.log({
    "snli/test/accuracy": results['accuracy'],
    "snli/test/f1": results['f1'],
    })  


def post_processing_paws_fsdp(all_predictions,test_dataset, prompts, job_id, time):

    results = []
    for i, output in enumerate(all_predictions):
        result = {
            "Input": prompts[i],    
            "Output": output,
            "Gold": test_dataset[i]["assistant"],
        }
        # print(result)
        results.append(result)

    df = pd.DataFrame(results)

    csv_out_path = f"{HOMEPATH}/prediction/paws_{job_id}_{time}.csv"
    results_save_path = f"{HOMEPATH}/prediction/paws_full_res_{job_id}_{time}.csv"

    df.to_csv(csv_out_path, index=False)
    references = df['Gold'].str.lower().str.strip().to_list()
    predictions = df['Output'].str.lower().str.strip().to_list()
    acc = accuracy_score(references, predictions)
    metrics =  {
        'accuracy': acc,
    }

    with open(results_save_path, 'w') as f:
        json.dump(metrics, f)  # Pretty-printed JSON
    
    print(f"\n✓ Pipeline ended - Evaluation results saved to: {results_save_path}")
    return df, metrics

def post_processing_paws(eval_outputs, args, job_id, time):
    all_rows = []
    # Decide globally whether to include AMR
    include_amr = all('AMR' in batch for batch in eval_outputs)
    for batch in eval_outputs:
        print(batch.keys())

        indices = batch['Idx']
        input = batch['Input']
        # input_amr = batch['AMR']
        outputs = batch['Output']
        golds = batch['Gold']
        if include_amr:
            amrs = batch['AMR']  # safe because include_amr ensures presence
            for i, inp, amrs, outp, gold in zip(indices, input, amrs, outputs, golds):
                all_rows.append({
                    'Idx': i,
                    'Input': inp,
                    'AMR': amrs,
                    'Output': outp,
                    'Gold': gold
                    })
        else: 
            # Create individual rows
            for i, inp,  o, g in zip(indices, input, outputs, golds):
                all_rows.append({
                    'Idx': i,
                    'Input': inp, 
                    'Output': o,
                    'Gold': g
                })

    # Create DataFrame and save
    df = pd.DataFrame(all_rows)


    csv_out_path = f"{HOMEPATH}/prediction/paws_{job_id}_{time}.csv"
    results_save_path = f"{HOMEPATH}/prediction/paws_full_res_{job_id}_{time}.csv"

    df.to_csv(csv_out_path, index=False)
    references = df['Gold'].str.lower().str.strip().to_list()
    predictions = df['Output'].str.lower().str.strip().to_list()
    acc = accuracy_score(references, predictions)
    results =  {
        'accuracy': acc,
    }

    with open(results_save_path, 'w') as f:
        json.dump(results, f)  # Pretty-printed JSON
    
    print(f"\n✓ Pipeline ended - Evaluation results saved to: {results_save_path}")
    wandb.log({
    "paws/test/accuracy": results['accuracy'],
    })  




def post_processing_agnews(eval_outputs, args, job_id, time):
    all_rows = []
    # Decide globally whether to include AMR
    include_amr = all('AMR' in batch for batch in eval_outputs)
    for batch in eval_outputs:
        print(batch.keys())

        indices = batch['Idx']
        input = batch['Input']
        # input_amr = batch['AMR']
        outputs = batch['Output']
        golds = batch['Gold']
        if include_amr:
            amrs = batch['AMR']  # safe because include_amr ensures presence
            for i, inp, amrs, outp, gold in zip(indices, input, amrs, outputs, golds):
                all_rows.append({
                    'Idx': i,
                    'Input': inp,
                    'AMR': amrs,
                    'Output': outp,
                    'Gold': gold
                    })
        else: 
            # Create individual rows
            for i, inp,  o, g in zip(indices, input, outputs, golds):
                all_rows.append({
                    'Idx': i,
                    'Input': inp, 
                    'Output': o,
                    'Gold': g
                })

    # Create DataFrame and save
    df = pd.DataFrame(all_rows)


    csv_out_path =      f"{HOMEPATH}/prediction/agnews_{job_id}_{time}.csv"
    results_save_path = f"{HOMEPATH}/prediction/agnews_full_res_{job_id}_{time}.csv"

    df.to_csv(csv_out_path, index=False)
    references = df['Gold'].str.lower().str.strip().to_list()
    predictions = df['Output'].str.lower().str.strip().to_list()
    acc = accuracy_score(references, predictions)
    # Calculate macro F1-score
    f1_macro = f1_score(references, predictions, average='macro')
    results =  {
        'accuracy': acc,
        'f1': f1_macro
    }

    with open(results_save_path, 'w') as f:
        json.dump(results, f)  # Pretty-printed JSON
    
    print(f"\n✓ Pipeline ended - Evaluation results saved to: {results_save_path}")
    wandb.log({
    "agnews/test/accuracy": results['accuracy'],
    "agnews/test/f1": results['f1'],
    })  



def post_processing_sst(eval_outputs, args, job_id, time):
    all_rows = []
    # Decide globally whether to include AMR
    include_amr = all('AMR' in batch for batch in eval_outputs)
    for batch in eval_outputs:
        print(batch.keys())

        indices = batch['Idx']
        input = batch['Input']
        # input_amr = batch['AMR']
        outputs = batch['Output']
        golds = batch['Gold']
        if include_amr:
            amrs = batch['AMR']  # safe because include_amr ensures presence
            for i, inp, amrs, outp, gold in zip(indices, input, amrs, outputs, golds):
                all_rows.append({
                    'Idx': i,
                    'Input': inp,
                    'AMR': amrs,
                    'Output': outp,
                    'Gold': gold
                    })
        else: 
            # Create individual rows
            for i, inp,  o, g in zip(indices, input, outputs, golds):
                all_rows.append({
                    'Idx': i,
                    'Input': inp, 
                    'Output': o,
                    'Gold': g
                })

    # Create DataFrame and save
    df = pd.DataFrame(all_rows)


    csv_out_path =      f"{HOMEPATH}/prediction/sst_{job_id}_{time}.csv"
    results_save_path = f"{HOMEPATH}/prediction/sst_full_res_{job_id}_{time}.csv"

    df.to_csv(csv_out_path, index=False)
    references = df['Gold'].str.lower().str.strip().to_list()
    predictions = df['Output'].str.lower().str.strip().to_list()
    acc = accuracy_score(references, predictions)
    # Calculate macro F1-score
    f1_macro = f1_score(references, predictions, average='macro')
    results =  {
        'accuracy': acc,
        'f1': f1_macro
    }

    with open(results_save_path, 'w') as f:
        json.dump(results, f)  # Pretty-printed JSON
    
    print(f"\n✓ Pipeline ended - Evaluation results saved to: {results_save_path}")
    wandb.log({
    "sst/test/accuracy": results['accuracy'],
    "sst/test/f1": results['f1'],
    })  

def post_processing_pubmed(eval_outputs, args, job_id, time):
    all_rows = []
    # Decide globally whether to include AMR
    include_amr = all('AMR' in batch for batch in eval_outputs)
    for batch in eval_outputs:
        print(batch.keys())

        indices = batch['Idx']
        input = batch['Input']
        # input_amr = batch['AMR']
        outputs = batch['Output']
        golds = batch['Gold']
        if include_amr:
            amrs = batch['AMR']  # safe because include_amr ensures presence
            for i, inp, amrs, outp, gold in zip(indices, input, amrs, outputs, golds):
                all_rows.append({
                    'Idx': i,
                    'Input': inp,
                    'AMR': amrs,
                    'Output': outp,
                    'Gold': gold
                    })
        else: 
            # Create individual rows
            for i, inp,  o, g in zip(indices, input, outputs, golds):
                all_rows.append({
                    'Idx': i,
                    'Input': inp, 
                    'Output': o,
                    'Gold': g
                })

    # Create DataFrame and save
    df = pd.DataFrame(all_rows)


    csv_out_path =      f"{HOMEPATH}/prediction/pubmed_{job_id}_{time}.csv"
    results_save_path = f"{HOMEPATH}/prediction/pubmed_full_res_{job_id}_{time}.csv"

    df.to_csv(csv_out_path, index=False)
    references = df['Gold'].str.lower().str.strip().to_list()
    predictions = df['Output'].str.lower().str.strip().to_list()
    acc = accuracy_score(references, predictions)
    # Calculate macro F1-score
    f1_macro = f1_score(references, predictions, average='macro')
    results =  {
        'accuracy': acc,
        'f1': f1_macro
    }

    with open(results_save_path, 'w') as f:
        json.dump(results, f)  # Pretty-printed JSON
    
    print(f"\n✓ Pipeline ended - Evaluation results saved to: {results_save_path}")
    wandb.log({
    "pubmed/test/accuracy": results['accuracy'],
    "pubmed/test/f1": results['f1'],
    })  

def post_processing_wic(eval_outputs, args, job_id, time):
    all_rows = []
    # Decide globally whether to include AMR
    include_amr = all('AMR' in batch for batch in eval_outputs)
    for batch in eval_outputs:
        print(batch.keys())

        indices = batch['Idx']
        input = batch['Input']
        # input_amr = batch['AMR']
        outputs = batch['Output']
        golds = batch['Gold']
        if include_amr:
            amrs = batch['AMR']  # safe because include_amr ensures presence
            for i, inp, amrs, outp, gold in zip(indices, input, amrs, outputs, golds):
                all_rows.append({
                    'Idx': i,
                    'Input': inp,
                    'AMR': amrs,
                    'Output': outp,
                    'Gold': gold
                    })
        else: 
            # Create individual rows
            for i, inp,  o, g in zip(indices, input, outputs, golds):
                all_rows.append({
                    'Idx': i,
                    'Input': inp, 
                    'Output': o,
                    'Gold': g
                })

    # Create DataFrame and save
    df = pd.DataFrame(all_rows)


    csv_out_path =      f"{HOMEPATH}/prediction/wic_{job_id}_{time}.csv"
    results_save_path = f"{HOMEPATH}/prediction/wic_full_res_{job_id}_{time}.csv"

    df.to_csv(csv_out_path, index=False)
    references = df['Gold'].str.lower().str.strip().to_list()
    predictions = df['Output'].str.lower().str.strip().to_list()
    acc = accuracy_score(references, predictions)
    # Calculate macro F1-score
    f1_macro = f1_score(references, predictions, average='macro')
    results =  {
        'accuracy': acc,
        'f1': f1_macro
    }

    with open(results_save_path, 'w') as f:
        json.dump(results, f)  # Pretty-printed JSON
    
    print(f"\n✓ Pipeline ended - Evaluation results saved to: {results_save_path}")
    wandb.log({
    "wic/test/accuracy": results['accuracy'],
    "wic/test/f1": results['f1'],
    })  

def post_processing_wmt(eval_outputs, args, job_id, time):
    all_rows = []
    # Decide globally whether to include AMR
    include_amr = all('AMR' in batch for batch in eval_outputs)
    for batch in eval_outputs:
        print(batch.keys())

        indices = batch['Idx']
        input = batch['Input']
        # input_amr = batch['AMR']
        outputs = batch['Output']
        golds = batch['Gold']
        if include_amr:
            amrs = batch['AMR']  # safe because include_amr ensures presence
            for i, inp, amrs, outp, gold in zip(indices, input, amrs, outputs, golds):
                all_rows.append({
                    'Idx': i,
                    'Input': inp,
                    'AMR': amrs,
                    'Output': outp,
                    'Gold': gold
                    })
        else: 
            # Create individual rows
            for i, inp,  o, g in zip(indices, input, outputs, golds):
                all_rows.append({
                    'Idx': i,
                    'Input': inp, 
                    'Output': o,
                    'Gold': g
                })

    # Create DataFrame and save
    df = pd.DataFrame(all_rows)


    csv_out_path =      f"{HOMEPATH}/prediction/wmt_{job_id}_{time}.csv"
    results_save_path = f"{HOMEPATH}/prediction/wmt_full_res_{job_id}_{time}.csv"

    df.to_csv(csv_out_path, index=False)
    predictions = df['Output'].str.strip().tolist()

    # ✅ Correct format: list of reference streams
    # If you have 1 reference per sentence, wrap all of them in one list
    references = [df['Gold'].tolist()]  # shape: [num_refs, num_sentences]
    bleu = corpus_bleu(predictions, references)
    # Calculate macro F1-score
    results =  {
        'bleu': float(bleu.score)
    }

    with open(results_save_path, 'w') as f:
        json.dump(results, f)  # Pretty-printed JSON
    
    print(f"\n✓ Pipeline ended - Evaluation results saved to: {results_save_path}")
    wandb.log({
    "wmt/test/bleu": results['bleu'],
    }) 


# Manually parse string representations to actual lists
def parse_list_string(s):
    """Parse a string representation of a list into an actual list."""
    s = s.strip()
    if not s.startswith('[') or not s.endswith(']'):
        raise ValueError(f"Invalid list format: {s}")
    
    # Remove outer brackets
    s = s[1:-1].strip()
    
    if not s:  # Empty list
        return []
    
    result = []
    current = []
    in_quotes = False
    quote_char = None
    i = 0
    
    while i < len(s):
        char = s[i]
        
        if char in ('"', "'") and (i == 0 or s[i-1] != '\\'):
            if not in_quotes:
                in_quotes = True
                quote_char = char
            elif char == quote_char:
                in_quotes = False
                quote_char = None
        elif char == ',' and not in_quotes:
            item = ''.join(current).strip()
            if item:
                # Remove quotes if present
                if (item.startswith('"') and item.endswith('"')) or \
                   (item.startswith("'") and item.endswith("'")):
                    item = item[1:-1]
                result.append(item)
            current = []
            i += 1
            continue
        
        current.append(char)
        i += 1
    
    # Add last item
    item = ''.join(current).strip()
    if item:
        if (item.startswith('"') and item.endswith('"')) or \
           (item.startswith("'") and item.endswith("'")):
            item = item[1:-1]
        result.append(item)
    
    return result


def post_processing_conll(eval_outputs, args, job_id, time):
    all_rows = []
    # Decide globally whether to include AMR
    include_amr = all('AMR' in batch for batch in eval_outputs)
    for batch in eval_outputs:
        print(batch.keys())

        indices = batch['Idx']
        input = batch['Input']
        # input_amr = batch['AMR']
        outputs = batch['Output']
        golds = batch['Gold']
        if include_amr:
            amrs = batch['AMR']  # safe because include_amr ensures presence
            for i, inp, amrs, outp, gold in zip(indices, input, amrs, outputs, golds):
                all_rows.append({
                    'Idx': i,
                    'Input': inp,
                    'AMR': amrs,
                    'Output': outp,
                    'Gold': gold
                    })
        else: 
            # Create individual rows
            for i, inp,  o, g in zip(indices, input, outputs, golds):
                all_rows.append({
                    'Idx': i,
                    'Input': inp, 
                    'Output': o,
                    'Gold': g
                })

    # Create DataFrame and save
    df = pd.DataFrame(all_rows)




    csv_out_path =      f"{HOMEPATH}/prediction/conll_{job_id}_{time}.csv"
    results_save_path = f"{HOMEPATH}/prediction/conll_full_res_{job_id}_{time}.csv"

    df.to_csv(csv_out_path, index=False)


    # Count and filter problematic samples
    # problematic_count = 0
    predictions = [x.strip().split(',') for x in df['Output']]
    references  = [x.strip().split(',') for x in df['Gold']]

    valid_refs = []
    valid_preds = []
    skipped = 0

    for i, (r, p) in enumerate(zip(references, predictions)):
        if len(r) == len(p):
            valid_refs.append(r)
            valid_preds.append(p)
        else:
            skipped += 1

    print(f"Skipping {skipped} mismatched samples, evaluating on {len(valid_refs)} samples")

    f1        = f1_score_seqeval(valid_refs, valid_preds)
    precision = precision_score_seqeval(valid_refs, valid_preds)
    recall    = recall_score_seqeval(valid_refs, valid_preds)
    print(f"\nMetrics (on {len(predictions)} valid samples):")
    print(f"F1: {f1:.4f}, Precision: {precision:.4f}, Recall: {recall:.4f}")

    # for i, (pred, ref) in enumerate(zip(predictions_raw, references_raw)):
    #     if pred is None or ref is None:
    #         problematic_count += 1
    #         print(f"Skipping sample {i}: pred={'None' if pred is None else 'OK'}, ref={'None' if ref is None else 'OK'}")
    #     else:
    #         predictions.append(pred)
    #         references.append(ref)

    # print(f"\nTotal samples: {len(df)}")
    # print(f"Problematic samples skipped: {problematic_count}")
    # print(f"Valid samples for evaluation: {len(predictions)}")

    # Calculate metrics on valid samples only
    # if len(predictions) > 0:
    #     f1 = f1_score_seqeval(references, predictions)
    #     precision = precision_score_seqeval(references, predictions)
    #     recall = recall_score_seqeval(references, predictions)
    #     print(f"\nMetrics (on {len(predictions)} valid samples):")
    #     print(f"F1: {f1:.4f}, Precision: {precision:.4f}, Recall: {recall:.4f}")
    # else:
    #     print("No valid samples to evaluate!")

    #temp commnet out

    # predictions = df['Output'].apply(parse_list_string).tolist()
    # references = df['Gold'].apply(parse_list_string).tolist()
    # # Calculate metrics
    # f1 = f1_score_seqeval(references, predictions)
    # precision = precision_score_seqeval(references, predictions)
    # recall = recall_score_seqeval(references, predictions)


    # Calculate macro F1-score
    results =  {
        'f1': f1,
        'precision': precision,
        'recall': recall,

    }

    with open(results_save_path, 'w') as f:
        json.dump(results, f)  # Pretty-printed JSON
    
    print(f"\n✓ Pipeline ended - Evaluation results saved to: {results_save_path}")
    wandb.log({
    "conll/test/f1": results['f1'],
    "conll/test/precision": results['precision'],
    "conll/test/recall": results['recall'],
    }) 


def post_processing_spider(eval_outputs, args, job_id, time):
    all_rows = []
    # Decide globally whether to include AMR
    include_amr = all('AMR' in batch for batch in eval_outputs)
    for batch in eval_outputs:
        print(batch.keys())

        indices = batch['Idx']
        input = batch['Input']
        # input_amr = batch['AMR']
        outputs = batch['Output']
        golds = batch['Gold']
        if include_amr:
            amrs = batch['AMR']  # safe because include_amr ensures presence
            for i, inp, amrs, outp, gold in zip(indices, input, amrs, outputs, golds):
                all_rows.append({
                    'Idx': i,
                    'Input': inp,
                    'AMR': amrs,
                    'Output': outp,
                    'Gold': gold
                    })
        else: 
            # Create individual rows
            for i, inp,  o, g in zip(indices, input, outputs, golds):
                all_rows.append({
                    'Idx': i,
                    'Input': inp, 
                    'Output': o,
                    'Gold': g
                })

    # Create DataFrame and save
    df = pd.DataFrame(all_rows)

    df['sort_key'] = df['Idx'].apply(lambda x: int(x.split('_')[0]))
    df = df.sort_values('sort_key').reset_index(drop=True)
    df = df.drop(columns='sort_key')  # clean up after sorting
    # Clean newlines from Output
    df['Output'] = df['Output'].apply(lambda x: str(x).strip().replace("\n", " ").replace("\r", " "))

    csv_out_path =      f"{HOMEPATH}/prediction/spider_{job_id}_{time}.csv"
    results_save_path = f"{HOMEPATH}/prediction/spider_full_res_{job_id}_{time}.csv"

    df.to_csv(csv_out_path, index=False)

    with open(f"{HOMEPATH}/prediction/spider_{job_id}_{time}.sql", "w") as f:
        for _, row in df.iterrows():
            query = str(row["Output"]).strip()
            f.write(f"{query}\n")

    etype = 'match'
    
    pred_dir = f"{HOMEPATH}/prediction/spider_{job_id}_{time}.sql"
    new_score_dict = get_metrics_spider(spider_gold_dir,pred_dir,spider_db_dir, etype,spider_table_dir)

    with open(results_save_path, 'w') as f:
        json.dump(new_score_dict, f)  # Pretty-printed JSON

    print(f"\n✓ Pipeline ended - Evaluation results saved to: {results_save_path}")
    wandb.log({
    "spider/all/EM": new_score_dict['all'],
    }) 

post_processing_func = {
    'rams': post_processing_rams_new,
    'maven':post_processing_maven,
    'maven2': post_processing_maven2,
    'cnn' : post_processing_cnn,
    'anli' : post_processing_anli,
    'legal': post_processing_legal,
    'logiqa': post_processing_logiqa,
    'snli': post_processing_snli,
    'paws': post_processing_paws,
    'agnews': post_processing_agnews,
    'sst': post_processing_sst,
    'pubmed': post_processing_pubmed,
    'wic': post_processing_wic,
    'wmt': post_processing_wmt,
    'conll':post_processing_conll,
    'spider': post_processing_spider,
}

post_processing_func_fsdp = {
    'rams': post_processing_rams_fsdp,
    'paws': post_processing_paws_fsdp,
}