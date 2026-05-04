import contextlib
import torch
from torch.cuda.amp import autocast as autocast
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import (
    LoraConfig,
    get_peft_model,
    PeftModel,
    # get_peft_model_state_dict,
    # prepare_model_for_int8_training,
    # set_peft_model_state_dict,
)
import math


ignore_index = -100


class LLM_AMR_single(torch.nn.Module):

    def __init__(
        self,
        args,
    ):
        super().__init__()
        self.args = args
        # self.max_txt_len = args.max_txt_len
        self.max_new_tokens = args.max_new_tokens


        if args.lora == 7: 
            lora_r: int = 64
            lora_alpha: int=     128
            lora_dropout:float=   0.05
            lora_target_modules= [
                "q_proj","k_proj","v_proj","o_proj",
                "gate_proj","up_proj","down_proj", ]   
                # lora_target_modules = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
        else:
            lora_r: int = 8
            lora_alpha: int = 16
            lora_dropout: float = 0.05
            lora_target_modules = [
                "q_proj",
                "v_proj",
            ]

        print('Loading LLAMA')
        kwargs = {
            # "max_memory": {0: '20GiB'},
            # "device_map": "auto",
            "revision": "main",
        }
        self.tokenizer = AutoTokenizer.from_pretrained(args.llm_model_path, use_fast=False, revision=kwargs["revision"])
        self.tokenizer.pad_token_id = 0
        self.tokenizer.padding_side = 'left'

        model = AutoModelForCausalLM.from_pretrained(
            args.llm_model_path,
            torch_dtype=torch.bfloat16,
            low_cpu_mem_usage=True,
            attn_implementation="eager" if args.disable_flash_atten else "flash_attention_2",
            **kwargs
        )
        model.config.use_cache = False   # Disable during training
        if args.llm_frozen:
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
            if args.phase2:
                # 2. Attach the saved LoRA adapter on top
                model = PeftModel.from_pretrained(model, args.phase2_checkpoint)
                for name, param in model.named_parameters():
                    if "lora_" in name:
                        param.requires_grad = True
            else:
                model = get_peft_model(model, config)

        model.gradient_checkpointing_enable()
        model.enable_input_require_grads()
        self.model = model
        print('Finish loading LLAMA!')

        self.word_embedding = self.model.model.get_input_embeddings()

    @property
    def device(self):
        return list(self.parameters())[0].device

    def maybe_autocast(self, dtype=torch.bfloat16):
        # if on cpu, don't use autocast
        # if on gpu, use autocast with dtype if provided, otherwise use torch.float16
        enable_autocast = self.device != torch.device("cpu")

        if enable_autocast:
            return torch.cuda.amp.autocast(dtype=dtype)
        else:
            return contextlib.nullcontext()

    def generate_user_mes_text(self,dataset,train_label,samples,i):
        if dataset == 'paws':
            if train_label == 'amr_text':

                user_mes_text = f"Sentence 1: {samples['sentence1'][i]}\nSentence 1 AMR: {samples['sentence1_amr_scramble'][i]}\Sentence 2: {samples['sentence2'][i]}\nSentence 2 AMR: {samples['sentence2_amr_scramble'][i]}\n"
            elif train_label == 'text_only':
                user_mes_text = f"Sentence 1: {samples['sentence1'][i]}\nSentence 2: {samples['sentence2'][i]}\n"
            elif train_label == 'amr_only':
                user_mes_text = f"Sentence 1 AMR: {samples['sentence1_amr'][i]}\nSentence 2 AMR: {samples['sentence2_amr'][i]}\n"

        elif dataset == 'snli':
            if train_label == 'amr_text':

                user_mes_text = f"Premise: {samples['premise'][i]}\nPremise AMR: {samples['premise_amr'][i]}\nHypothesis: {samples['hypothesis'][i]}\nHypothesis AMR: {samples['hypothesis_amr'][i]}\n"
            elif train_label == 'text_only':
                user_mes_text = f"Premise: {samples['premise'][i]}\nHypothesis: {samples['hypothesis'][i]}\n"
            elif train_label == 'amr_only':
                user_mes_text = f"Premise AMR: {samples['premise_amr'][i]}\nHypothesis AMT: {samples['hypothesis_amr'][i]}\n"

        elif dataset == 'agnews':
            if train_label == 'amr_text':

                user_mes_text = f"Title: {samples['title'][i]}\nDescription: {samples['description'][i]}\nDescription AMR: {samples['description_amr'][i]}\n"
            elif train_label == 'text_only':
                user_mes_text = f"Title: {samples['title'][i]}\nDescription: {samples['description'][i]}\n"
            elif train_label == 'amr_only':
                user_mes_text = f"Title: {samples['title'][i]}\nDescription AMR: {samples['description_amr'][i]}\n"
        elif dataset == 'sst':
            if train_label == 'amr_text':

                user_mes_text = f"Sentence: {samples['sentence'][i]}\nSentence AMR: {samples['sentence_amr'][i]}\n"
            elif train_label == 'text_only':
                user_mes_text = f"Sentence: {samples['sentence'][i]}\n"

            elif train_label == 'amr_only':
                user_mes_text = f"Sentence AMR: {samples['sentence_amr'][i]}\n"
        elif dataset == 'pubmed':
            if train_label == 'amr_text':

                user_mes_text = f"Sentence: {samples['sentence'][i]}\nSentence AMR: {samples['sentence_amr'][i]}\nInteraction tuple : {samples['interaction_tuple'][i]}\n"
            elif train_label == 'text_only':
                user_mes_text = f"Sentence: {samples['sentence'][i]}\nInteraction tuple : {samples['interaction_tuple'][i]}\n"
            elif train_label == 'amr_only':
                user_mes_text = f"Sentence AMR: {samples['sentence_amr'][i]}\nInteraction tuple : {samples['interaction_tuple'][i]}\n"
        
        elif dataset == 'wic':
            if train_label == 'amr_text':

                user_mes_text = f"Target : {samples['target'][i]}\nSentence 1: {samples['sentence1'][i]}\nSentence 1 AMR: {samples['sentence1_amr'][i]}\Sentence 2: {samples['sentence2'][i]}\nSentence 2 AMR: {samples['sentence2_amr'][i]}\n"
            elif train_label == 'text_only':
                user_mes_text = f"Target : {samples['target'][i]}\nSentence 1: {samples['sentence1'][i]}\nSentence 2: {samples['sentence2'][i]}\n"
            elif train_label == 'amr_only':
                user_mes_text = f"Target : {samples['target'][i]}\nSentence 1 AMR: {samples['sentence1_amr'][i]}\nSentence 2 AMR: {samples['sentence2_amr'][i]}\n"

        elif dataset == 'wmt':
            if train_label == 'amr_text':

                user_mes_text = f"Sentence: {samples['sentence'][i]}\nSentence AMR: {samples['sentence_amr'][i]}\n"
            elif train_label == 'text_only':
                user_mes_text = f"Sentence: {samples['sentence'][i]}\n"
            elif train_label == 'amr_only':
                user_mes_text = f"Sentence AMR: {samples['sentence_amr'][i]}\n"
        elif dataset == 'conll':
            if train_label == 'amr_text':

                user_mes_text = f"Sentence: {samples['sentence'][i]}\nSentence AMR: {samples['sentence_amr'][i]}\nTokens: {samples['tokens'][i]}\n"
            elif train_label == 'text_only':
                user_mes_text = f"Sentence: {samples['sentence'][i]}\nTokens: {samples['tokens'][i]}\n"
            elif train_label == 'amr_only':
                user_mes_text = f"Sentence AMR: {samples['sentence_amr'][i]}\nTokens: {samples['tokens'][i]}\n"
        elif dataset == 'spider':
            if train_label == 'amr_text':

                user_mes_text = f"Database: {samples['db_id'][i]}\nSchema description: {samples['schema_description'][i]}\nQuestion: {samples['question'][i]}\nQuestion AMR: {samples['question_amr'][i]}\n"
            elif train_label == 'text_only':
                user_mes_text = f"Database: {samples['db_id'][i]}\nSchema description: {samples['schema_description'][i]}\nQuestion: {samples['question'][i]}\n"
            elif train_label == 'amr_only':
                user_mes_text = f"Database: {samples['db_id'][i]}\nSchema description: {samples['schema_description'][i]}\nQuestion AMR: {samples['question_amr'][i]}\n"
        else:
            raise ValueError(f"Unknown dataset: {dataset}")  # ← fail loudly on both ranks
        return user_mes_text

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
        


        

        batch_size = len(samples['idx'])
        batch_inputs_embeds = []
        batch_attention_mask = []
        batch_label_input_ids = []
        for i in range(batch_size):
            train_label = samples['train_label'][i]
            print(i)
            print(train_label)
            print(self.args.dataset)
            print('===')
            # if samples['train_label'][i] == 'amr_text':

            #     user_mes_text = f"Premise: {samples['premise'][i]}\nPremise AMR: {samples['pre_amr'][i]}\nHypothesis: {samples['hypothesis'][i]}\nHypothesis AMR: {samples['hyp_amr'][i]}\n"
            # elif samples['train_label'][i] == 'text_only':
            #     user_mes_text = f"Premise: {samples['premise'][i]}\nHypothesis: {samples['hypothesis'][i]}\n"
            user_mes_text = self.generate_user_mes_text(samples['dataset'][i],train_label,samples,i)
            user_mes = self.tokenizer(user_mes_text, add_special_tokens=False)
            user_emb = self.word_embedding(torch.tensor(user_mes.input_ids).to(self.model.device))
            
            prompt_embeds = self.word_embedding(torch.tensor(prompt.input_ids[i]).to(self.model.device))
 
            label_embeds = self.word_embedding(torch.tensor(labels.input_ids[i]).to(self.model.device))

            
            inputs_embeds = torch.cat([bos_embeds, sh_embeds, system_embeds,eh_embeds, prompt_embeds,eot_embeds,
                                        sh_embeds, user_embeds,eh_embeds, user_emb, eot_embeds,
                                        sh_embeds, assistant_embeds,eh_embeds, label_embeds, eot_embeds ], dim=0)
            

            prefix_length = (bos_embeds.shape[0] + sh_embeds.shape[0] + system_embeds.shape[0] + eh_embeds.shape[0] + prompt_embeds.shape[0] + eot_embeds.shape[0] +
                            sh_embeds.shape[0] + user_embeds.shape[0] + eh_embeds.shape[0] + user_emb.shape[0] + eot_embeds.shape[0] 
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
        # for i in range(batch_size):
        #     pad_length = max_length-batch_inputs_embeds[i].shape[0]
        #     batch_inputs_embeds[i] = torch.cat([pad_embeds.repeat(pad_length, 1), batch_inputs_embeds[i]])
        #     batch_attention_mask[i] = [0]*pad_length+batch_attention_mask[i]
        #     batch_label_input_ids[i] = [ignore_index] * pad_length+batch_label_input_ids[i]

        for i in range(batch_size):
            pad_length = max_length - batch_inputs_embeds[i].shape[0]
            if pad_length > 0:
                batch_inputs_embeds[i] = torch.cat([batch_inputs_embeds[i], pad_embeds.repeat(pad_length, 1)])
                batch_attention_mask[i] = batch_attention_mask[i] + [0] * pad_length
                batch_label_input_ids[i] = batch_label_input_ids[i] + [ignore_index] * pad_length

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
        


        

        batch_size = len(samples['idx'])
        batch_inputs_embeds = []
        batch_attention_mask = []
        batch_label_input_ids = []
        test_input_model_list = []




        for i in range(batch_size):
            # user_mes_text = f"Hypothesis: {samples['hypothesis'][i]}\nHypothesis AMR: {samples['hyp_amr'][i]}\nPremise: {samples['premise'][i]}\nPremise AMR: {samples['pre_amr'][i]}"

            user_mes_text = self.generate_user_mes_text(samples['dataset'][i],'amr_text',samples,i)
            user_mes = self.tokenizer(user_mes_text, add_special_tokens=False)
            user_emb = self.word_embedding(torch.tensor(user_mes.input_ids).to(self.model.device))

            
            prompt_embeds = self.word_embedding(torch.tensor(prompt.input_ids[i]).to(self.model.device))
 
            # label_embeds = self.word_embedding(torch.tensor(labels.input_ids[i]).to(self.model.device))
            
            input_ids = ([self.tokenizer.bos_token_id] + [128006] + system.input_ids + [128007] + prompt.input_ids[i] + [128009]
                +[128006] + user.input_ids + [128007] +  user_mes.input_ids + [128009]
                + [128006] + assistant.input_ids + [128007])

            inputs_embeds = torch.cat([bos_embeds, sh_embeds, system_embeds,eh_embeds, prompt_embeds,eot_embeds,
                                        sh_embeds, user_embeds,eh_embeds, user_emb, eot_embeds,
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
        


        

        batch_size = len(samples['idx'])
        batch_inputs_embeds = []
        batch_attention_mask = []
        batch_label_input_ids = []
        for i in range(batch_size):

            # user_mes_text = f"Hypothesis: {samples['hypothesis'][i]}\nHypothesis AMR: {samples['hyp_amr'][i]}\nPremise: {samples['premise'][i]}\nPremise AMR: {samples['pre_amr'][i]}"
            user_mes_text = self.generate_user_mes_text(samples['dataset'][i],'amr_text',samples,i)
            user_mes = self.tokenizer(user_mes_text, add_special_tokens=False)
            user_emb = self.word_embedding(torch.tensor(user_mes.input_ids).to(self.model.device))
            
            prompt_embeds = self.word_embedding(torch.tensor(prompt.input_ids[i]).to(self.model.device))
 
            label_embeds = self.word_embedding(torch.tensor(labels.input_ids[i]).to(self.model.device))

            
            inputs_embeds = torch.cat([bos_embeds, sh_embeds, system_embeds,eh_embeds, prompt_embeds,eot_embeds,
                                        sh_embeds, user_embeds,eh_embeds, user_emb, eot_embeds,
                                        sh_embeds, assistant_embeds,eh_embeds, label_embeds, eot_embeds ], dim=0)
            

            prefix_length = (bos_embeds.shape[0] + sh_embeds.shape[0] + system_embeds.shape[0] + eh_embeds.shape[0] + prompt_embeds.shape[0] + eot_embeds.shape[0] +
                            sh_embeds.shape[0] + user_embeds.shape[0] + eh_embeds.shape[0] + user_emb.shape[0] + eot_embeds.shape[0] 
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


        #need to edit
        labels = self.tokenizer(samples["nld1"], add_special_tokens=False)
        #need to edit
        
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
        


        

        batch_size = len(samples['idx'])
        batch_inputs_embeds = []
        batch_attention_mask = []
        batch_label_input_ids = []
        for i in range(batch_size):
            train_label = "amr_text"
            print(i)
            print(train_label)
            print(self.args.dataset)
            print('===')
            # if samples['train_label'][i] == 'amr_text':

            #     user_mes_text = f"Premise: {samples['premise'][i]}\nPremise AMR: {samples['pre_amr'][i]}\nHypothesis: {samples['hypothesis'][i]}\nHypothesis AMR: {samples['hyp_amr'][i]}\n"
            # elif samples['train_label'][i] == 'text_only':
            #     user_mes_text = f"Premise: {samples['premise'][i]}\nHypothesis: {samples['hypothesis'][i]}\n"

            
            user_mes_text = self.generate_user_mes_text(samples['dataset'][i],train_label,samples,i)
            user_mes = self.tokenizer(user_mes_text, add_special_tokens=False)
            user_emb = self.word_embedding(torch.tensor(user_mes.input_ids).to(self.model.device))
            
            prompt_embeds = self.word_embedding(torch.tensor(prompt.input_ids).to(self.model.device))
 
            label_embeds = self.word_embedding(torch.tensor(labels.input_ids[i]).to(self.model.device))

            
            inputs_embeds = torch.cat([bos_embeds, sh_embeds, system_embeds,eh_embeds, prompt_embeds,eot_embeds,
                                        sh_embeds, user_embeds,eh_embeds, user_emb, eot_embeds,
                                        sh_embeds, assistant_embeds,eh_embeds, label_embeds, eot_embeds ], dim=0)
            

            prefix_length = (bos_embeds.shape[0] + sh_embeds.shape[0] + system_embeds.shape[0] + eh_embeds.shape[0] + prompt_embeds.shape[0] + eot_embeds.shape[0] +
                            sh_embeds.shape[0] + user_embeds.shape[0] + eh_embeds.shape[0] + user_emb.shape[0] + eot_embeds.shape[0] 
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
        # for i in range(batch_size):
        #     pad_length = max_length-batch_inputs_embeds[i].shape[0]
        #     batch_inputs_embeds[i] = torch.cat([pad_embeds.repeat(pad_length, 1), batch_inputs_embeds[i]])
        #     batch_attention_mask[i] = [0]*pad_length+batch_attention_mask[i]
        #     batch_label_input_ids[i] = [ignore_index] * pad_length+batch_label_input_ids[i]

        for i in range(batch_size):
            pad_length = max_length - batch_inputs_embeds[i].shape[0]
            if pad_length > 0:
                batch_inputs_embeds[i] = torch.cat([batch_inputs_embeds[i], pad_embeds.repeat(pad_length, 1)])
                batch_attention_mask[i] = batch_attention_mask[i] + [0] * pad_length
                batch_label_input_ids[i] = batch_label_input_ids[i] + [ignore_index] * pad_length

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