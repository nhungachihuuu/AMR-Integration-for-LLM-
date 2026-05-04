import argparse


def parse_args_llama():
    parser = argparse.ArgumentParser(description="AMR")

    parser.add_argument("--model_name", type=str, default='llm')
    parser.add_argument("--project", type=str, default="AMR")
    parser.add_argument("--seed", type=int, default=0)

    #ppl 
    parser.add_argument("--amr_pseudo", action="store_true")
    parser.add_argument("--prompt_type_ppl", default=None)
    parser.add_argument("--prefinetune", action="store_true")


    # Model Training
    parser.add_argument("--prompt_type", type=str, default='user_amr')
    parser.add_argument("--warmup_ratio", type=float, default=0.03)
    parser.add_argument("--warmup_steps", type=float, default=100000000)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--wd", type=float, default=0.01)
    parser.add_argument("--patience", type=float, default=2)
    parser.add_argument("--min_lr", type=float, default=5e-5)
    parser.add_argument("--resume", type=str, default='')
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--grad_steps", type=int, default=4)
    parser.add_argument('--resume_checkpoint', type=str, default=None)
    parser.add_argument("--num_epochs", type=int, default=10)
    parser.add_argument("--warmup_epochs", type=float, default=1)


    # LLM related
    parser.add_argument("--llm_model_name", type=str, default='mixtral-8x7b')
    parser.add_argument("--llm_model_path", type=str, default='')
    parser.add_argument("--llm_frozen", action="store_true")
    parser.add_argument("--llm_num_virtual_tokens", type=int, default=10)
    parser.add_argument("--output_dir", type=str, default='/scratch/hoanguyen/thesis/graphprompter_out/output')
    parser.add_argument("--output_data_dir", type=str, default='prediction')
    parser.add_argument("--max_txt_len", type=int, default=None)
    parser.add_argument("--max_new_tokens", type=int, default=100)
    parser.add_argument("--lora", type=int)
    parser.add_argument("--disable_flash_atten", action="store_true")
    parser.add_argument("--frozen", action="store_true") #If --frozen is provided on the command line, set the corresponding variable to True
    parser.add_argument("--unsloth", action="store_true") #If --unsloth is provided on the command line, set the corresponding variable to True
    parser.add_argument("--mixed_dev_test", action="store_true") #If --mixed_dev_test is provided on the command line, set the corresponding variable to True


    # GNN related
    parser.add_argument("--gnn_model_name", type=str, default='gat')
    parser.add_argument("--gnn_type", type=str, default='rgcn_v2')
    parser.add_argument("--collate_type", type=str, default='rgcn_v2')
    parser.add_argument("--gnn_num_layers", type=int, default=4)
    parser.add_argument("--gnn_in_dim", type=int, default=1024)
    parser.add_argument("--gnn_hidden_dim", type=int, default=1024)
    parser.add_argument("--gnn_out_dim", type=int, default=1024)
    parser.add_argument("--projector_hid_dim", type=int, default=2048)
    parser.add_argument("--hidden_size", type=int, default=1024)
    parser.add_argument("--gnn_num_heads", type=int, default=4)
    parser.add_argument("--gnn_dropout", type=float, default=0.0)
    parser.add_argument("--commpressed_tokens", type=int, default=5)
    parser.add_argument("--amr_extract_method", type=str, choices=["last_token", "attention", "all_amr_tokens", "pooling"], default="all_amr_tokens", help="AMR extraction method to use")
    parser.add_argument("--amr_arrange", type=str, choices=[ "mixed" ,"in-between", "after", "before", "amr_only"], default="in-between", help="How to arrange amr")
    parser.add_argument("--inf_amr_arrange", type=str, choices=[ "mixed" ,"in-between", "after", "before", "amr_only"], default="in-between", help="How to arrange amr")
    parser.add_argument("--gate_reg_weight", type=float, default=0.001)
    parser.add_argument("--AMR_model_path", type=str, default="xfbai/AMRBART-large-finetuned-AMR3.0-AMR2Text-v2")
    
    
    
    #dataset    
    parser.add_argument("--dataset", type=str,choices=["wmt", "conll" ,"spider", "pubmed" , "wic","sst", "agnews" ,"paws","snli", "rams_half" ,"rams_2" ,"rams_1", "logiqa_1", "logiqa_2", "logiqa_amr" , "legal_amr", "anli_amr", "rams_amr" ,"logiqa","legal","anli","cnn", "rams", "maven","maven2","maven2_v3" , "maven_test_full", "maven_unique", "rams_v3", "maven_v3", 'maven_v4','paws_nld'],  nargs='+', default=['maven'])
    parser.add_argument("--amr_percentage", type=float, default=None)
    parser.add_argument("--csv_out_path_dev", type=str, default="prediction/dev_output")
    parser.add_argument("--csv_out_path_test", type=str, default="prediction/test_output")
    parser.add_argument("--processed_file_path_test", type=str, default="prediction/dev_output.csv")
    parser.add_argument("--train_dataset_path", type=str, default='dataset/rams/rams_processed_train.pkl')
    parser.add_argument("--dev_dataset_path", type=str, default='dataset/rams/rams_processed_dev.pkl')
    parser.add_argument("--test_dataset_path", type=str, default='dataset/rams/rams_processed_test.pkl')
    parser.add_argument("--rams_file_test", type=str, default="dataset/rams/test_filtered_filtered.jsonlines")
    parser.add_argument("--rams_file_dev", type=str, default="dataset/rams/dev_filtered_filtered.jsonlines")
    parser.add_argument("--rams_file_devtest", type=str, default="dataset/rams/devtest.jsonlines")    
    parser.add_argument("--train_subset", type=int, default=10000000)
    parser.add_argument("--dev_subset", type=int, default=10000000)
    parser.add_argument("--test_subset", type=int, default=10000000)
    parser.add_argument("--max_sentences", type=int, default=15)
    # parser.add_argument("--projector_hid_dim", type=int, default=2048)
    parser.add_argument("--model_emb_dim", type=int, default=4096)


    # Inference
    parser.add_argument("--eval_batch_size", type=int, default=8)
    parser.add_argument("--pretrained", action="store_true")
    parser.add_argument("--job_id", type=str)
    parser.add_argument("--time", type=str)
    parser.add_argument("--disable_amr", action="store_true") #If --disable_amr is provided on the command line, set the corresponding variable to True
    parser.add_argument("--save_amr", action="store_true") #If --save_amr is provided on the command line, set the corresponding variable to True

    #phase 2
    parser.add_argument("--phase2", action="store_true")
    parser.add_argument("--phase2_checkpoint", type=str, default=None)


    #amr2text
    parser.add_argument("--amr2text_using_paws_when_testing", action="store_true")


    args = parser.parse_args()

    return args
