import contextlib
import torch
from torch.cuda.amp import autocast as autocast
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import (
    LoraConfig,
    get_peft_model,
    # get_peft_model_state_dict,
    # prepare_model_for_int8_training,
    # set_peft_model_state_dict,
)
from src.model.gnn import load_gnn_model
import math



ignore_index = -100

#32
class Graph_LLM_single(torch.nn.Module):

    def __init__(
        self,
        args,
    ):
        super().__init__()
        self.args = args
        self.max_txt_len = args.max_txt_len
        self.max_new_tokens = args.max_new_tokens

        lora_r: int = 8
        lora_alpha: int = 16
        lora_dropout: float = 0.05
        if args.lora == 7: 
                lora_target_modules = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
        else:
            lora_target_modules = [
                "q_proj",
                "v_proj",
            ]

        print('Loading LLAMA')
        kwargs = {
            "max_memory": {0: '40GiB'},
            "device_map": "auto",
            "revision": "main",
        }
        self.tokenizer = AutoTokenizer.from_pretrained(args.llm_model_path, use_fast=False, revision=kwargs["revision"])
        self.tokenizer.pad_token_id = 0
        self.tokenizer.padding_side = 'left'

        model = AutoModelForCausalLM.from_pretrained(
            args.llm_model_path,
            # torch_dtype=torch.float16,
            low_cpu_mem_usage=True,
            # attn_implementation="flash_attention_2",
            **kwargs
        )
        model.config.use_cache = False   # Disable during training
        if args.llm_frozen == 'True':
            print("Freezing LLAMA!")
            for name, param in model.named_parameters():
                param.requires_grad = False
        else:
            print("Training LLAMA with LORA!")
            config = LoraConfig(
            r=lora_r,
            lora_alpha=lora_alpha,
            target_modules=lora_target_modules,
            lora_dropout=lora_dropout,
            bias="none",
            task_type="CAUSAL_LM",
            )
            model = get_peft_model(model, config)

        model.gradient_checkpointing_enable()
        model.enable_input_require_grads()
        self.model = model
        print('Finish loading LLAMA!')

        self.word_embedding = self.model.model.get_input_embeddings()

        self.graph_encoder = load_gnn_model[args.gnn_type](hidden_size = args.hidden_size,
                                                           projector_hid_dim = args.projector_hid_dim).to(self.model.device)
        self.args = args 


    @property
    def device(self):
        return list(self.parameters())[0].device

    def maybe_autocast(self, dtype=torch.float16):
        # if on cpu, don't use autocast
        # if on gpu, use autocast with dtype if provided, otherwise use torch.float16
        enable_autocast = self.device != torch.device("cpu")

        if enable_autocast:
            return torch.cuda.amp.autocast(dtype=dtype)
        else:
            return contextlib.nullcontext()

    def encode_graphs(self, samples):
        
        batched_graph = samples['graph'].to(self.model.device)    
        print(f"number of ori graphs : {batched_graph.num_graphs}")
        # batched_graph.x = batched_graph.x.float()
        feature_bank = self.graph_encoder(batched_graph.x, batched_graph.edge_index, batched_graph.edge_type,batched_graph.batch)
        # print(feature_bank.shape)
        
        
        # # feature_bank = feature_bank.to(dtype=self.model.dtype)
    
        graph_outputs = []
        for i in range(batched_graph.num_graphs):
            start_idx = batched_graph.ptr[i]
            end_idx = batched_graph.ptr[i + 1]
            graph_output = feature_bank[start_idx:end_idx]
            # Check if the slice is empty
            if graph_output.size(0) == 0:
                raise ValueError(f"Graph {i} has no corresponding features in feature_bank")
            graph_outputs.append(graph_output)


        each_graph_feature_doc = []
        cur_idx = 0
        print(f"total graphs : {len(graph_outputs)}")
        #group graph_outputs by document: 
        for i, (doc, dataset) in enumerate(zip(samples['idx'], samples['dataset'])):
            print(f"sample {i}: {dataset}, cur_idx: {cur_idx}")
            if dataset in ('paws', 'snli', 'wic'):
                n_sent =2 
            else:
                n_sent = 1
            this_doc = graph_outputs[cur_idx:cur_idx + n_sent]
            each_graph_feature_doc.append(this_doc)
            cur_idx += n_sent

        return each_graph_feature_doc

    def generate_final_user_emb(self,dataset,train_label,samples,i,graph_feature_doc, start_amr_embeds, end_amr_embeds):
        if dataset == 'snli':
            if train_label =='amr_text':

                user_mes_text2 = f"\nHypothesis: {samples['hypothesis'][i]}\nHypothesis AMR: "               
                user_mes_text1 = f"Premise: {samples['premise'][i]}\nPremise AMR: "
                user_mes1 = self.tokenizer(user_mes_text1, add_special_tokens=False)
                user_emb1 = self.word_embedding(torch.tensor(user_mes1.input_ids).to(self.model.device))

                user_mes2 = self.tokenizer(user_mes_text2, add_special_tokens=False)
                user_emb2 = self.word_embedding(torch.tensor(user_mes2.input_ids).to(self.model.device))
                
                user_mes = user_mes1.input_ids + user_mes2.input_ids
                final_user_emb = torch.cat([user_emb1,start_amr_embeds,graph_feature_doc[0],end_amr_embeds,user_emb2,start_amr_embeds,graph_feature_doc[1],end_amr_embeds], dim =0)
                
            elif train_label == 'text_only':
                user_mes_text = f"Premise: {samples['premise'][i]}\nHypothesis: {samples['hypothesis'][i]}\n"
                user_mes = self.tokenizer(user_mes_text, add_special_tokens=False)
                final_user_emb = self.word_embedding(torch.tensor(user_mes.input_ids).to(self.model.device))

            elif train_label == 'amr_only':
                user_mes_text2 = f"\nHypothesis AMR: "               
                user_mes_text1 = f"\nPremise AMR: "
                user_mes1 = self.tokenizer(user_mes_text1, add_special_tokens=False)
                user_emb1 = self.word_embedding(torch.tensor(user_mes1.input_ids).to(self.model.device))

                user_mes2 = self.tokenizer(user_mes_text2, add_special_tokens=False)
                user_emb2 = self.word_embedding(torch.tensor(user_mes2.input_ids).to(self.model.device))
                
                user_mes = user_mes1.input_ids + user_mes2.input_ids
                final_user_emb = torch.cat([user_emb1,start_amr_embeds,graph_feature_doc[0],end_amr_embeds,user_emb2,start_amr_embeds,graph_feature_doc[1],end_amr_embeds], dim =0)
        if dataset == 'paws':
            if train_label =='amr_text':
                user_mes_text2 = f"\nSentence 2: {samples['sentence2'][i]}\nSetence 2 AMR: "               
                user_mes_text1 = f"Sentence 1: {samples['sentence1'][i]}\nSentence 1 AMR: "
                user_mes1 = self.tokenizer(user_mes_text1, add_special_tokens=False)
                user_emb1 = self.word_embedding(torch.tensor(user_mes1.input_ids).to(self.model.device))

                user_mes2 = self.tokenizer(user_mes_text2, add_special_tokens=False)
                user_emb2 = self.word_embedding(torch.tensor(user_mes2.input_ids).to(self.model.device))
                
                user_mes = user_mes1.input_ids + user_mes2.input_ids
                final_user_emb = torch.cat([user_emb1,start_amr_embeds,graph_feature_doc[0],end_amr_embeds,user_emb2,start_amr_embeds,graph_feature_doc[1],end_amr_embeds], dim =0)
                
            elif train_label == 'text_only':
                user_mes_text = f"Sentence 1: {samples['sentence1'][i]}\nSentence 2: {samples['sentence2'][i]}\n"
                user_mes = self.tokenizer(user_mes_text, add_special_tokens=False)
                final_user_emb = self.word_embedding(torch.tensor(user_mes.input_ids).to(self.model.device))

            elif train_label == 'amr_only':
                user_mes_text2 = f"\nSentence 2 AMR: "               
                user_mes_text1 = f"\nSentence 1 AMR: "
                user_mes1 = self.tokenizer(user_mes_text1, add_special_tokens=False)
                user_emb1 = self.word_embedding(torch.tensor(user_mes1.input_ids).to(self.model.device))

                user_mes2 = self.tokenizer(user_mes_text2, add_special_tokens=False)
                user_emb2 = self.word_embedding(torch.tensor(user_mes2.input_ids).to(self.model.device))
                
                user_mes = user_mes1.input_ids + user_mes2.input_ids
                final_user_emb = torch.cat([user_emb1,start_amr_embeds,graph_feature_doc[0],end_amr_embeds,user_emb2,start_amr_embeds,graph_feature_doc[1],end_amr_embeds], dim =0)      


        if dataset == 'wic':
            if train_label =='amr_text':
                target_text = f"Target : {samples['target'][i]}\n"
                user_mes_text2 = f"\nSentence 2: {samples['sentence2'][i]}\nSetence 2 AMR: "               
                user_mes_text1 = f"Sentence 1: {samples['sentence1'][i]}\nSentence 1 AMR: "


                target = self.tokenizer(target_text, add_special_tokens=False)
                target_emb =  self.word_embedding(torch.tensor(target.input_ids).to(self.model.device))
                user_mes1 = self.tokenizer(user_mes_text1, add_special_tokens=False)
                user_emb1 = self.word_embedding(torch.tensor(user_mes1.input_ids).to(self.model.device))

                user_mes2 = self.tokenizer(user_mes_text2, add_special_tokens=False)
                user_emb2 = self.word_embedding(torch.tensor(user_mes2.input_ids).to(self.model.device))
                
                user_mes = target.input_ids  + user_mes1.input_ids + user_mes2.input_ids
                final_user_emb = torch.cat([target_emb, user_emb1,start_amr_embeds,graph_feature_doc[0],end_amr_embeds,user_emb2,start_amr_embeds,graph_feature_doc[1],end_amr_embeds], dim =0)
                
            elif train_label == 'text_only':
                user_mes_text = f"Target : {samples['target'][i]}\nSentence 1: {samples['sentence1'][i]}\nSentence 2: {samples['sentence2'][i]}\n"
                user_mes = self.tokenizer(user_mes_text, add_special_tokens=False)
                final_user_emb = self.word_embedding(torch.tensor(user_mes.input_ids).to(self.model.device))

            elif train_label == 'amr_only':
                target_text = f"Target : {samples['target'][i]}"
                user_mes_text2 = f"\nSentence 2 AMR: "               
                user_mes_text1 = f"\nSentence 1 AMR: "

                target = self.tokenizer(target_text, add_special_tokens=False)
                target_emb =  self.word_embedding(torch.tensor(target.input_ids).to(self.model.device))


                user_mes1 = self.tokenizer(user_mes_text1, add_special_tokens=False)
                user_emb1 = self.word_embedding(torch.tensor(user_mes1.input_ids).to(self.model.device))

                user_mes2 = self.tokenizer(user_mes_text2, add_special_tokens=False)
                user_emb2 = self.word_embedding(torch.tensor(user_mes2.input_ids).to(self.model.device))
                
                user_mes = target.input_ids+ user_mes1.input_ids + user_mes2.input_ids
                final_user_emb = torch.cat([target_emb, user_emb1,start_amr_embeds,graph_feature_doc[0],end_amr_embeds,user_emb2,start_amr_embeds,graph_feature_doc[1],end_amr_embeds], dim =0)      

        if dataset == 'agnews':
            if train_label =='amr_text':
                            
                user_mes_text1 = f"Title: {samples['title'][i]}\n"
                user_mes_text2 = f"\nDescription: {samples['description'][i]}\nDescription AMR: "   


                user_mes1 = self.tokenizer(user_mes_text1, add_special_tokens=False)
                user_emb1 = self.word_embedding(torch.tensor(user_mes1.input_ids).to(self.model.device))

                user_mes2 = self.tokenizer(user_mes_text2, add_special_tokens=False)
                user_emb2 = self.word_embedding(torch.tensor(user_mes2.input_ids).to(self.model.device))
                
                user_mes = user_mes1.input_ids + user_mes2.input_ids
                final_user_emb = torch.cat([user_emb1,user_emb2,start_amr_embeds,graph_feature_doc[0],end_amr_embeds], dim =0)
                
            elif train_label == 'text_only':
                user_mes_text = f"Title: {samples['title'][i]}\nDescription: {samples['description'][i]}\n"
                user_mes = self.tokenizer(user_mes_text, add_special_tokens=False)
                final_user_emb = self.word_embedding(torch.tensor(user_mes.input_ids).to(self.model.device))

            elif train_label == 'amr_only':
                user_mes_text1 = f"Title: {samples['title'][i]}"             
                user_mes_text2 = f"\nDescription AMR: "
                user_mes1 = self.tokenizer(user_mes_text1, add_special_tokens=False)
                user_emb1 = self.word_embedding(torch.tensor(user_mes1.input_ids).to(self.model.device))

                user_mes2 = self.tokenizer(user_mes_text2, add_special_tokens=False)
                user_emb2 = self.word_embedding(torch.tensor(user_mes2.input_ids).to(self.model.device))
                
                user_mes = user_mes1.input_ids + user_mes2.input_ids
                final_user_emb = torch.cat([user_emb1,user_emb2,start_amr_embeds,graph_feature_doc[0],end_amr_embeds], dim =0)      


        if dataset == 'conll':
            if train_label =='amr_text':
                            
                user_mes_text1 = f"Sentence: {samples['sentence'][i]}\nSentence AMR: "
                user_mes_text2 = f"\nTokens: {samples['tokens'][i]}\n"   


                user_mes1 = self.tokenizer(user_mes_text1, add_special_tokens=False)
                user_emb1 = self.word_embedding(torch.tensor(user_mes1.input_ids).to(self.model.device))

                user_mes2 = self.tokenizer(user_mes_text2, add_special_tokens=False)
                user_emb2 = self.word_embedding(torch.tensor(user_mes2.input_ids).to(self.model.device))
                
                user_mes = user_mes1.input_ids + user_mes2.input_ids
                final_user_emb = torch.cat([user_emb1,start_amr_embeds,graph_feature_doc[0],end_amr_embeds,user_emb2], dim =0)
                
            elif train_label == 'text_only':
                user_mes_text = f"Sentence: {samples['sentence'][i]}\nTokens: {samples['tokens'][i]}\n"
                user_mes = self.tokenizer(user_mes_text, add_special_tokens=False)
                final_user_emb = self.word_embedding(torch.tensor(user_mes.input_ids).to(self.model.device))

            elif train_label == 'amr_only':
                user_mes_text1 = f"Sentence AMR: "             
                user_mes_text2 = f"\nTokens: {samples['tokens'][i]}"
                user_mes1 = self.tokenizer(user_mes_text1, add_special_tokens=False)
                user_emb1 = self.word_embedding(torch.tensor(user_mes1.input_ids).to(self.model.device))

                user_mes2 = self.tokenizer(user_mes_text2, add_special_tokens=False)
                user_emb2 = self.word_embedding(torch.tensor(user_mes2.input_ids).to(self.model.device))
                
                user_mes = user_mes1.input_ids + user_mes2.input_ids
                final_user_emb = torch.cat([user_emb1,start_amr_embeds,graph_feature_doc[0],end_amr_embeds,user_emb2], dim =0)      

        if dataset == 'pubmed':
            if train_label =='amr_text':
                            
                user_mes_text1 = f"Sentence: {samples['sentence'][i]}\nSentence AMR: "
                user_mes_text2 = f"\nInteraction tuple: {samples['interaction_tuple'][i]}\n"   


                user_mes1 = self.tokenizer(user_mes_text1, add_special_tokens=False)
                user_emb1 = self.word_embedding(torch.tensor(user_mes1.input_ids).to(self.model.device))

                user_mes2 = self.tokenizer(user_mes_text2, add_special_tokens=False)
                user_emb2 = self.word_embedding(torch.tensor(user_mes2.input_ids).to(self.model.device))
                
                user_mes = user_mes1.input_ids + user_mes2.input_ids
                final_user_emb = torch.cat([user_emb1,start_amr_embeds,graph_feature_doc[0],end_amr_embeds,user_emb2], dim =0)
                
            elif train_label == 'text_only':
                user_mes_text = f"Sentence: {samples['sentence'][i]}\nInteraction tuple: {samples['interaction_tuple'][i]}\n"
                user_mes = self.tokenizer(user_mes_text, add_special_tokens=False)
                final_user_emb = self.word_embedding(torch.tensor(user_mes.input_ids).to(self.model.device))

            elif train_label == 'amr_only':
                user_mes_text1 = f"Sentence AMR: "             
                user_mes_text2 = f"\nInteraction tuple: {samples['interaction_tuple'][i]}"
                user_mes1 = self.tokenizer(user_mes_text1, add_special_tokens=False)
                user_emb1 = self.word_embedding(torch.tensor(user_mes1.input_ids).to(self.model.device))

                user_mes2 = self.tokenizer(user_mes_text2, add_special_tokens=False)
                user_emb2 = self.word_embedding(torch.tensor(user_mes2.input_ids).to(self.model.device))
                
                user_mes = user_mes1.input_ids + user_mes2.input_ids
                final_user_emb = torch.cat([user_emb1,start_amr_embeds,graph_feature_doc[0],end_amr_embeds,user_emb2], dim =0)      


        if dataset == 'agnews':
            if train_label =='amr_text':
                            
                user_mes_text1 = f"Title: {samples['title'][i]}\n"
                user_mes_text2 = f"\nDescription: {samples['description'][i]}\nDescription AMR: "   


                user_mes1 = self.tokenizer(user_mes_text1, add_special_tokens=False)
                user_emb1 = self.word_embedding(torch.tensor(user_mes1.input_ids).to(self.model.device))

                user_mes2 = self.tokenizer(user_mes_text2, add_special_tokens=False)
                user_emb2 = self.word_embedding(torch.tensor(user_mes2.input_ids).to(self.model.device))
                
                user_mes = user_mes1.input_ids + user_mes2.input_ids
                final_user_emb = torch.cat([user_emb1,user_emb2,start_amr_embeds,graph_feature_doc[0],end_amr_embeds], dim =0)
                
            elif train_label == 'text_only':
                user_mes_text = f"Title: {samples['title'][i]}\nDescription: {samples['description'][i]}\n"
                user_mes = self.tokenizer(user_mes_text, add_special_tokens=False)
                final_user_emb = self.word_embedding(torch.tensor(user_mes.input_ids).to(self.model.device))

            elif train_label == 'amr_only':
                user_mes_text1 = f"Title: {samples['title'][i]}"             
                user_mes_text2 = f"\nDescription AMR: "
                user_mes1 = self.tokenizer(user_mes_text1, add_special_tokens=False)
                user_emb1 = self.word_embedding(torch.tensor(user_mes1.input_ids).to(self.model.device))

                user_mes2 = self.tokenizer(user_mes_text2, add_special_tokens=False)
                user_emb2 = self.word_embedding(torch.tensor(user_mes2.input_ids).to(self.model.device))
                
                user_mes = user_mes1.input_ids + user_mes2.input_ids
                final_user_emb = torch.cat([user_emb1,user_emb2,start_amr_embeds,graph_feature_doc[0],end_amr_embeds], dim =0)      



        if dataset == 'spider':
            if train_label =='amr_text':
                            
                user_mes_text1 = f"Database: {samples['db_id'][i]}\n"
                user_mes_text2 = f"\nQuestion: {samples['question'][i]}\nQuestion AMR: "   


                user_mes1 = self.tokenizer(user_mes_text1, add_special_tokens=False)
                user_emb1 = self.word_embedding(torch.tensor(user_mes1.input_ids).to(self.model.device))

                user_mes2 = self.tokenizer(user_mes_text2, add_special_tokens=False)
                user_emb2 = self.word_embedding(torch.tensor(user_mes2.input_ids).to(self.model.device))
                
                user_mes = user_mes1.input_ids + user_mes2.input_ids
                final_user_emb = torch.cat([user_emb1,user_emb2,start_amr_embeds,graph_feature_doc[0],end_amr_embeds], dim =0)
                
            elif train_label == 'text_only':
                user_mes_text = f"Database: {samples['db_id'][i]}\nQuestion: {samples['question'][i]}\n"
                user_mes = self.tokenizer(user_mes_text, add_special_tokens=False)
                final_user_emb = self.word_embedding(torch.tensor(user_mes.input_ids).to(self.model.device))

            elif train_label == 'amr_only':
                user_mes_text1 = f"Database: {samples['db_id'][i]}"             
                user_mes_text2 = f"\nQuestion AMR: "
                user_mes1 = self.tokenizer(user_mes_text1, add_special_tokens=False)
                user_emb1 = self.word_embedding(torch.tensor(user_mes1.input_ids).to(self.model.device))

                user_mes2 = self.tokenizer(user_mes_text2, add_special_tokens=False)
                user_emb2 = self.word_embedding(torch.tensor(user_mes2.input_ids).to(self.model.device))
                
                user_mes = user_mes1.input_ids + user_mes2.input_ids
                final_user_emb = torch.cat([user_emb1,user_emb2,start_amr_embeds,graph_feature_doc[0],end_amr_embeds], dim =0)      

        if dataset == 'sst':
            if train_label =='amr_text':
                            
                user_mes_text1 = f"Sentence: {samples['sentence'][i]}\nSentence AMR: " 


                user_mes1 = self.tokenizer(user_mes_text1, add_special_tokens=False)
                user_emb1 = self.word_embedding(torch.tensor(user_mes1.input_ids).to(self.model.device))
                
                user_mes = user_mes1.input_ids 
                final_user_emb = torch.cat([user_emb1,start_amr_embeds,graph_feature_doc[0],end_amr_embeds], dim =0)
                
            elif train_label == 'text_only':
                user_mes_text = f"Sentence: {samples['sentence'][i]}\n"
                user_mes = self.tokenizer(user_mes_text, add_special_tokens=False)
                final_user_emb = self.word_embedding(torch.tensor(user_mes.input_ids).to(self.model.device))

            elif train_label == 'amr_only':
                user_mes_text1 = f"Sentence AMR: "             
                
                user_mes1 = self.tokenizer(user_mes_text1, add_special_tokens=False)
                user_emb1 = self.word_embedding(torch.tensor(user_mes1.input_ids).to(self.model.device))
                
                user_mes = user_mes1.input_ids
                final_user_emb = torch.cat([user_emb1,start_amr_embeds,graph_feature_doc[0],end_amr_embeds], dim =0)      

        if dataset == 'wmt':
            if train_label =='amr_text':
                            
                user_mes_text1 = f"Sentence: {samples['sentence'][i]}\nSentence AMR: " 


                user_mes1 = self.tokenizer(user_mes_text1, add_special_tokens=False)
                user_emb1 = self.word_embedding(torch.tensor(user_mes1.input_ids).to(self.model.device))
                
                user_mes = user_mes1.input_ids 
                final_user_emb = torch.cat([user_emb1,start_amr_embeds,graph_feature_doc[0],end_amr_embeds], dim =0)
                
            elif train_label == 'text_only':
                user_mes_text = f"Sentence: {samples['sentence'][i]}\n"
                user_mes = self.tokenizer(user_mes_text, add_special_tokens=False)
                final_user_emb = self.word_embedding(torch.tensor(user_mes.input_ids).to(self.model.device))

            elif train_label == 'amr_only':
                user_mes_text1 = f"Sentence AMR: "             
                
                user_mes1 = self.tokenizer(user_mes_text1, add_special_tokens=False)
                user_emb1 = self.word_embedding(torch.tensor(user_mes1.input_ids).to(self.model.device))
                
                user_mes = user_mes1.input_ids
                final_user_emb = torch.cat([user_emb1,start_amr_embeds,graph_feature_doc[0],end_amr_embeds], dim =0)      


        return final_user_emb,user_mes

    def forward(self, samples):  

        prompt = self.tokenizer(samples["prompt"], add_special_tokens=False)
        labels = self.tokenizer(samples["assistant"], add_special_tokens=False)
        
        system = self.tokenizer("system", add_special_tokens=False)
        user = self.tokenizer("user", add_special_tokens=False)
        assistant = self.tokenizer("assistant", add_special_tokens=False)
        # pre_passage = self.tokenizer("\n-Passage:", add_special_tokens=False)
        # newline = self.tokenizer("\n", add_special_tokens=False)

        # get embeds for special tokens and "system"/"user"/"assistant" 
        pad_embeds = self.word_embedding(torch.tensor(self.tokenizer.pad_token_id).to(self.model.device)).unsqueeze(0) #<|finetune_right_pad_id|>: 128004
        bos_embeds = self.word_embedding(torch.tensor(self.tokenizer.bos_token_id).to(self.model.device)).unsqueeze(0) #<|begin_of_text|>: 128000

        eot_embeds = self.word_embedding(torch.tensor(128009).to(self.model.device)).unsqueeze(0) # <|eot_id|>: 128001
        sh_embeds = self.word_embedding(torch.tensor(128006).to(self.model.device)).unsqueeze(0) # <|start_header_id|>: 128006
        eh_embeds = self.word_embedding(torch.tensor(128007).to(self.model.device)).unsqueeze(0)  # <|end_header_id|>: 128007

        system_embeds = self.word_embedding(torch.tensor(system.input_ids).to(self.model.device))
        user_embeds = self.word_embedding(torch.tensor(user.input_ids).to(self.model.device))
        assistant_embeds = self.word_embedding(torch.tensor(assistant.input_ids).to(self.model.device))
        # pre_passage_embeds = self.word_embedding(torch.tensor(pre_passage.input_ids).to(self.model.device))
        # newline_embeds = self.word_embedding(torch.tensor(newline.input_ids).to(self.model.device))
        
        #add new amr start and end token: 
        start_amr = self.tokenizer("<amr>", add_special_tokens=False)
        end_amr = self.tokenizer("</amr>", add_special_tokens=False)

        #emb for amr token : 
        start_amr_embeds = self.word_embedding(torch.tensor(start_amr.input_ids).to(self.model.device))
        end_amr_embeds = self.word_embedding(torch.tensor(end_amr.input_ids).to(self.model.device))

        each_graph_feature_doc = self.encode_graphs(samples)        

        batch_size = len(samples['idx'])
        batch_inputs_embeds = []
        batch_attention_mask = []
        batch_label_input_ids = []
        for i in range(batch_size):
            
            
            ori_graph_feature_doc = each_graph_feature_doc[i]
            print(i,samples['dataset'][i])
            print(len(ori_graph_feature_doc))
            print(ori_graph_feature_doc)

            graph_feature_doc = []
            
            for graph in ori_graph_feature_doc:
                if self.args.amr_extract_method == "pooling":
                    graph_feature_doc.append(graph.mean(dim=0,keepdim=True))
                else:
                    graph_feature_doc.append(graph)
                

            if self.args.amr_arrange == 'mixed':

                final_user_emb,_ = self.generate_final_user_emb(samples['dataset'][i], samples['train_label'][i], samples,i,graph_feature_doc, start_amr_embeds, end_amr_embeds )
            
            else:
                final_user_emb,_ = self.generate_final_user_emb(samples['dataset'][i], 'amr_text', samples,i,graph_feature_doc, start_amr_embeds, end_amr_embeds )
            
            prompt_embeds = self.word_embedding(torch.tensor(prompt.input_ids[i]).to(self.model.device))
 
            label_embeds = self.word_embedding(torch.tensor(labels.input_ids[i]).to(self.model.device))

            
            inputs_embeds = torch.cat([bos_embeds, sh_embeds, system_embeds,eh_embeds, prompt_embeds,eot_embeds,
                                        sh_embeds, user_embeds,eh_embeds, final_user_emb, eot_embeds,
                                        sh_embeds, assistant_embeds,eh_embeds, label_embeds, eot_embeds ], dim=0)
            

            prefix_length = (bos_embeds.shape[0] + sh_embeds.shape[0] + system_embeds.shape[0] + eh_embeds.shape[0] + prompt_embeds.shape[0] + eot_embeds.shape[0] +
                            sh_embeds.shape[0] + user_embeds.shape[0] + eh_embeds.shape[0] + final_user_emb.shape[0] + eot_embeds.shape[0] 
                            + sh_embeds.shape[0] + assistant_embeds.shape[0] + eh_embeds.shape[0])

        
            # Create label_input_ids: ignore_index for prefix, actual labels for response
            label_input_ids = ([ignore_index] * prefix_length + 
                            labels.input_ids[i] + [128009])  # Add eot_id at the end

            batch_inputs_embeds.append(inputs_embeds)
            batch_attention_mask.append([1] * inputs_embeds.shape[0])
            batch_label_input_ids.append(label_input_ids)

        # pad inputs_embeds
        if self.args.max_txt_len:
            max_length = self.args.max_txt_len
        else: 
            max_length = max([x.shape[0] for x in batch_inputs_embeds])
        print(f"new batch, max len {max_length}")
        for i in range(batch_size):
            pad_length = max_length-batch_inputs_embeds[i].shape[0]
            batch_inputs_embeds[i] = torch.cat([pad_embeds.repeat(pad_length, 1), batch_inputs_embeds[i]])
            batch_attention_mask[i] = [0]*pad_length+batch_attention_mask[i]
            batch_label_input_ids[i] = [ignore_index] * pad_length+batch_label_input_ids[i]

        inputs_embeds = torch.stack(batch_inputs_embeds, dim=0).to(self.model.device)
        attention_mask = torch.tensor(batch_attention_mask).to(self.model.device)
        label_input_ids = torch.tensor(batch_label_input_ids).to(self.model.device)

        with self.maybe_autocast():
            outputs = self.model(
                inputs_embeds=inputs_embeds,
                attention_mask=attention_mask,
                return_dict=True,
                labels=label_input_ids,
            )

        return outputs.loss

    def inference(self, samples, disable_amr = False, save_amr=False):

        prompt = self.tokenizer(samples["prompt"], add_special_tokens=False)
        # labels = self.tokenizer(samples["assistant"], add_special_tokens=False)
        system = self.tokenizer("system", add_special_tokens=False)
        user = self.tokenizer("user", add_special_tokens=False)
        assistant = self.tokenizer("assistant", add_special_tokens=False)
        # pre_passage = self.tokenizer("\n-Passage:", add_special_tokens=False)
        # newline = self.tokenizer("\n", add_special_tokens=False)

        # get embeds for special tokens and "system"/"user"/"assistant" 
        pad_embeds = self.word_embedding(torch.tensor(self.tokenizer.pad_token_id).to(self.model.device)).unsqueeze(0) #<|finetune_right_pad_id|>: 128004
        bos_embeds = self.word_embedding(torch.tensor(self.tokenizer.bos_token_id).to(self.model.device)).unsqueeze(0) #<|begin_of_text|>: 128000

        eot_embeds = self.word_embedding(torch.tensor(128009).to(self.model.device)).unsqueeze(0) # <|eot_id|>: 128001
        sh_embeds = self.word_embedding(torch.tensor(128006).to(self.model.device)).unsqueeze(0) # <|start_header_id|>: 128006
        eh_embeds = self.word_embedding(torch.tensor(128007).to(self.model.device)).unsqueeze(0)  # <|end_header_id|>: 128007

        system_embeds = self.word_embedding(torch.tensor(system.input_ids).to(self.model.device))
        user_embeds = self.word_embedding(torch.tensor(user.input_ids).to(self.model.device))
        assistant_embeds = self.word_embedding(torch.tensor(assistant.input_ids).to(self.model.device))
        # pre_passage_embeds = self.word_embedding(torch.tensor(pre_passage.input_ids).to(self.model.device))
        # newline_embeds = self.word_embedding(torch.tensor(newline.input_ids).to(self.model.device))
        
        #add new amr start and end token: 
        start_amr = self.tokenizer("<amr>", add_special_tokens=False)
        end_amr = self.tokenizer("</amr>", add_special_tokens=False)

        #emb for amr token : 
        start_amr_embeds = self.word_embedding(torch.tensor(start_amr.input_ids).to(self.model.device))
        end_amr_embeds = self.word_embedding(torch.tensor(end_amr.input_ids).to(self.model.device))

        each_graph_feature_doc = self.encode_graphs(samples)  

        

        batch_size = len(samples['idx'])
        batch_inputs_embeds = []
        batch_attention_mask = []
        batch_label_input_ids = []
        test_input_model_list = []




        for i in range(batch_size):
            ori_graph_feature_doc = each_graph_feature_doc[i]
            graph_feature_doc = []
            
            for graph in ori_graph_feature_doc:
                if self.args.amr_extract_method == "pooling":
                    graph_feature_doc.append(graph.mean(dim=0,keepdim=True))
                else:
                    graph_feature_doc.append(graph)
                


            final_user_emb,user_mes = self.generate_final_user_emb(samples['dataset'][i], 'amr_text', samples,i,graph_feature_doc, start_amr_embeds, end_amr_embeds )

            
            prompt_embeds = self.word_embedding(torch.tensor(prompt.input_ids[i]).to(self.model.device))
 
            # label_embeds = self.word_embedding(torch.tensor(labels.input_ids[i]).to(self.model.device))
            
            input_ids = ([self.tokenizer.bos_token_id] + [128006] + system.input_ids + [128007] + prompt.input_ids[i] + [128009]
                +[128006] + user.input_ids + [128007] +  user_mes + [128009]
                + [128006] + assistant.input_ids + [128007])

            inputs_embeds = torch.cat([bos_embeds, sh_embeds, system_embeds,eh_embeds, prompt_embeds,eot_embeds,
                                        sh_embeds, user_embeds,eh_embeds, final_user_emb, eot_embeds,
                                        sh_embeds, assistant_embeds,eh_embeds], dim=0)

            test_input_model = self.tokenizer.batch_decode([input_ids], skip_special_tokens=False)
            test_input_model_list.append(test_input_model[0])

            batch_inputs_embeds.append(inputs_embeds)
            batch_attention_mask.append([1] * inputs_embeds.shape[0])

        # pad inputs_embeds
        max_length = max([x.shape[0] for x in batch_inputs_embeds])
        for i in range(batch_size):
            pad_length = max_length-batch_inputs_embeds[i].shape[0]
            batch_inputs_embeds[i] = torch.cat([pad_embeds.repeat(pad_length, 1), batch_inputs_embeds[i]])
            batch_attention_mask[i] = [0]*pad_length+batch_attention_mask[i]

        inputs_embeds = torch.stack(batch_inputs_embeds, dim=0).to(self.model.device)
        attention_mask = torch.tensor(batch_attention_mask).to(self.model.device)

        with self.maybe_autocast():
            outputs = self.model.generate(
                
                inputs_embeds=inputs_embeds,
                max_new_tokens=self.max_new_tokens,
                attention_mask=attention_mask,
                eos_token_id=128009,
                # return_dict_in_generate=True,
                do_sample=False,
                use_cache=True
            )
        # outputs = outputs.sequences

        #debug 
        # print("len of output", len(outputs))
        # print("Input attention mask shape:", attention_mask.shape)
        # print("Generated sequence length:", outputs.shape[1])
        # print("Input embedding length:", inputs_embeds.shape[1])
        pred = self.tokenizer.batch_decode(outputs, skip_special_tokens = True)

        #check prediction
        # print(pred[0])

        result = {'Idx': samples['idx'],
                'Input': test_input_model_list, 
                'Output': pred,
                'Gold': samples['assistant']}
        return result

    def print_trainable_params(self):
        trainable_params = 0
        all_param = 0

        for _, param in self.named_parameters():
            num_params = param.numel()

            all_param += num_params
            if param.requires_grad:
                trainable_params += num_params

        return trainable_params, all_param


    def forward_val(self, samples):  

        prompt = self.tokenizer(samples["prompt"], add_special_tokens=False)
        labels = self.tokenizer(samples["assistant"], add_special_tokens=False)
        
        system = self.tokenizer("system", add_special_tokens=False)
        user = self.tokenizer("user", add_special_tokens=False)
        assistant = self.tokenizer("assistant", add_special_tokens=False)
        # pre_passage = self.tokenizer("\n-Passage:", add_special_tokens=False)
        # newline = self.tokenizer("\n", add_special_tokens=False)

        # get embeds for special tokens and "system"/"user"/"assistant" 
        pad_embeds = self.word_embedding(torch.tensor(self.tokenizer.pad_token_id).to(self.model.device)).unsqueeze(0) #<|finetune_right_pad_id|>: 128004
        bos_embeds = self.word_embedding(torch.tensor(self.tokenizer.bos_token_id).to(self.model.device)).unsqueeze(0) #<|begin_of_text|>: 128000

        eot_embeds = self.word_embedding(torch.tensor(128009).to(self.model.device)).unsqueeze(0) # <|eot_id|>: 128001
        sh_embeds = self.word_embedding(torch.tensor(128006).to(self.model.device)).unsqueeze(0) # <|start_header_id|>: 128006
        eh_embeds = self.word_embedding(torch.tensor(128007).to(self.model.device)).unsqueeze(0)  # <|end_header_id|>: 128007

        system_embeds = self.word_embedding(torch.tensor(system.input_ids).to(self.model.device))
        user_embeds = self.word_embedding(torch.tensor(user.input_ids).to(self.model.device))
        assistant_embeds = self.word_embedding(torch.tensor(assistant.input_ids).to(self.model.device))
        # pre_passage_embeds = self.word_embedding(torch.tensor(pre_passage.input_ids).to(self.model.device))
        # newline_embeds = self.word_embedding(torch.tensor(newline.input_ids).to(self.model.device))
        
        #add new amr start and end token: 
        start_amr = self.tokenizer("<amr>", add_special_tokens=False)
        end_amr = self.tokenizer("</amr>", add_special_tokens=False)

        #emb for amr token : 
        start_amr_embeds = self.word_embedding(torch.tensor(start_amr.input_ids).to(self.model.device))
        end_amr_embeds = self.word_embedding(torch.tensor(end_amr.input_ids).to(self.model.device))

        each_graph_feature_doc = self.encode_graphs(samples)  

        

        batch_size = len(samples['idx'])
        batch_inputs_embeds = []
        batch_attention_mask = []
        batch_label_input_ids = []
        for i in range(batch_size):

            ori_graph_feature_doc = each_graph_feature_doc[i]
            graph_feature_doc = []
            
            for graph in ori_graph_feature_doc:
                if self.args.amr_extract_method == "pooling":
                    graph_feature_doc.append(graph.mean(dim=0,keepdim=True))
                else:
                    graph_feature_doc.append(graph)
                


            final_user_emb,user_mes = self.generate_final_user_emb(samples['dataset'][i], 'amr_text', samples,i,graph_feature_doc, start_amr_embeds, end_amr_embeds )
            
            prompt_embeds = self.word_embedding(torch.tensor(prompt.input_ids[i]).to(self.model.device))
 
            label_embeds = self.word_embedding(torch.tensor(labels.input_ids[i]).to(self.model.device))

            
            inputs_embeds = torch.cat([bos_embeds, sh_embeds, system_embeds,eh_embeds, prompt_embeds,eot_embeds,
                                        sh_embeds, user_embeds,eh_embeds, final_user_emb, eot_embeds,
                                        sh_embeds, assistant_embeds,eh_embeds, label_embeds, eot_embeds ], dim=0)
            

            prefix_length = (bos_embeds.shape[0] + sh_embeds.shape[0] + system_embeds.shape[0] + eh_embeds.shape[0] + prompt_embeds.shape[0] + eot_embeds.shape[0] +
                            sh_embeds.shape[0] + user_embeds.shape[0] + eh_embeds.shape[0] + final_user_emb.shape[0] + eot_embeds.shape[0] 
                            + sh_embeds.shape[0] + assistant_embeds.shape[0] + eh_embeds.shape[0])

        
            # Create label_input_ids: ignore_index for prefix, actual labels for response
            label_input_ids = ([ignore_index] * prefix_length + 
                            labels.input_ids[i] + [128009])  # Add eot_id at the end

            batch_inputs_embeds.append(inputs_embeds)
            batch_attention_mask.append([1] * inputs_embeds.shape[0])
            batch_label_input_ids.append(label_input_ids)

        # pad inputs_embeds
        
        max_length = max([x.shape[0] for x in batch_inputs_embeds])
        print(f"new batch, max len {max_length}")
        for i in range(batch_size):
            pad_length = max_length-batch_inputs_embeds[i].shape[0]
            batch_inputs_embeds[i] = torch.cat([pad_embeds.repeat(pad_length, 1), batch_inputs_embeds[i]])
            batch_attention_mask[i] = [0]*pad_length+batch_attention_mask[i]
            batch_label_input_ids[i] = [ignore_index] * pad_length+batch_label_input_ids[i]

        inputs_embeds = torch.stack(batch_inputs_embeds, dim=0).to(self.model.device)
        attention_mask = torch.tensor(batch_attention_mask).to(self.model.device)
        label_input_ids = torch.tensor(batch_label_input_ids).to(self.model.device)

        with self.maybe_autocast():
            outputs = self.model(
                inputs_embeds=inputs_embeds,
                attention_mask=attention_mask,
                return_dict=True,
                labels=label_input_ids,
            )

        return outputs.loss
    


    def get_perplexity(self, samples):  

        prompt = self.tokenizer("You will be given some sentences and their Abstract Meaning Representation, try to describe the semantic relationship between entities in those sentences.", add_special_tokens=False)
        labels = self.tokenizer(samples["nld1"], add_special_tokens=False)
        
        system = self.tokenizer("system", add_special_tokens=False)
        user = self.tokenizer("user", add_special_tokens=False)
        assistant = self.tokenizer("assistant", add_special_tokens=False)
        # pre_passage = self.tokenizer("\n-Passage:", add_special_tokens=False)
        # newline = self.tokenizer("\n", add_special_tokens=False)

        # get embeds for special tokens and "system"/"user"/"assistant" 
        pad_embeds = self.word_embedding(torch.tensor(self.tokenizer.pad_token_id).to(self.model.device)).unsqueeze(0) #<|finetune_right_pad_id|>: 128004
        bos_embeds = self.word_embedding(torch.tensor(self.tokenizer.bos_token_id).to(self.model.device)).unsqueeze(0) #<|begin_of_text|>: 128000

        eot_embeds = self.word_embedding(torch.tensor(128009).to(self.model.device)).unsqueeze(0) # <|eot_id|>: 128001
        sh_embeds = self.word_embedding(torch.tensor(128006).to(self.model.device)).unsqueeze(0) # <|start_header_id|>: 128006
        eh_embeds = self.word_embedding(torch.tensor(128007).to(self.model.device)).unsqueeze(0)  # <|end_header_id|>: 128007

        system_embeds = self.word_embedding(torch.tensor(system.input_ids).to(self.model.device))
        user_embeds = self.word_embedding(torch.tensor(user.input_ids).to(self.model.device))
        assistant_embeds = self.word_embedding(torch.tensor(assistant.input_ids).to(self.model.device))
        # pre_passage_embeds = self.word_embedding(torch.tensor(pre_passage.input_ids).to(self.model.device))
        # newline_embeds = self.word_embedding(torch.tensor(newline.input_ids).to(self.model.device))
        
        #add new amr start and end token: 
        start_amr = self.tokenizer("<amr>", add_special_tokens=False)
        end_amr = self.tokenizer("</amr>", add_special_tokens=False)

        #emb for amr token : 
        start_amr_embeds = self.word_embedding(torch.tensor(start_amr.input_ids).to(self.model.device))
        end_amr_embeds = self.word_embedding(torch.tensor(end_amr.input_ids).to(self.model.device))

        each_graph_feature_doc = self.encode_graphs(samples)        

        batch_size = len(samples['idx'])
        batch_inputs_embeds = []
        batch_attention_mask = []
        batch_label_input_ids = []
        for i in range(batch_size):
            
            
            ori_graph_feature_doc = each_graph_feature_doc[i]
            print(i,samples['dataset'][i])
            print(len(ori_graph_feature_doc))
            print(ori_graph_feature_doc)

            graph_feature_doc = []
            
            for graph in ori_graph_feature_doc:
                if self.args.amr_extract_method == "pooling":
                    graph_feature_doc.append(graph.mean(dim=0,keepdim=True))
                else:
                    graph_feature_doc.append(graph)
                

            if self.args.amr_arrange == 'mixed':

                final_user_emb,_ = self.generate_final_user_emb(samples['dataset'][i], samples['train_label'][i], samples,i,graph_feature_doc, start_amr_embeds, end_amr_embeds )
            
            else:
                final_user_emb,_ = self.generate_final_user_emb(samples['dataset'][i], 'amr_text', samples,i,graph_feature_doc, start_amr_embeds, end_amr_embeds )
            
            prompt_embeds = self.word_embedding(torch.tensor(prompt.input_ids).to(self.model.device))
 
            label_embeds = self.word_embedding(torch.tensor(labels.input_ids[i]).to(self.model.device))

            
            inputs_embeds = torch.cat([bos_embeds, sh_embeds, system_embeds,eh_embeds, prompt_embeds,eot_embeds,
                                        sh_embeds, user_embeds,eh_embeds, final_user_emb, eot_embeds,
                                        sh_embeds, assistant_embeds,eh_embeds, label_embeds, eot_embeds ], dim=0)
            

            prefix_length = (bos_embeds.shape[0] + sh_embeds.shape[0] + system_embeds.shape[0] + eh_embeds.shape[0] + prompt_embeds.shape[0] + eot_embeds.shape[0] +
                            sh_embeds.shape[0] + user_embeds.shape[0] + eh_embeds.shape[0] + final_user_emb.shape[0] + eot_embeds.shape[0] 
                            + sh_embeds.shape[0] + assistant_embeds.shape[0] + eh_embeds.shape[0])

        
            # Create label_input_ids: ignore_index for prefix, actual labels for response
            label_input_ids = ([ignore_index] * prefix_length + 
                            labels.input_ids[i] + [128009])  # Add eot_id at the end

            batch_inputs_embeds.append(inputs_embeds)
            batch_attention_mask.append([1] * inputs_embeds.shape[0])
            batch_label_input_ids.append(label_input_ids)

        # pad inputs_embeds
        if self.args.max_txt_len:
            max_length = self.args.max_txt_len
        else: 
            max_length = max([x.shape[0] for x in batch_inputs_embeds])
        print(f"new batch, max len {max_length}")
        for i in range(batch_size):
            pad_length = max_length-batch_inputs_embeds[i].shape[0]
            batch_inputs_embeds[i] = torch.cat([pad_embeds.repeat(pad_length, 1), batch_inputs_embeds[i]])
            batch_attention_mask[i] = [0]*pad_length+batch_attention_mask[i]
            batch_label_input_ids[i] = [ignore_index] * pad_length+batch_label_input_ids[i]

        inputs_embeds = torch.stack(batch_inputs_embeds, dim=0).to(self.model.device)
        attention_mask = torch.tensor(batch_attention_mask).to(self.model.device)
        label_input_ids = torch.tensor(batch_label_input_ids).to(self.model.device)

        with self.maybe_autocast():
            outputs = self.model(
                inputs_embeds=inputs_embeds,
                attention_mask=attention_mask,
                return_dict=True,
                labels=label_input_ids,
            )

        loss = outputs.loss
        perplexity = math.exp(loss.item())
        return perplexity