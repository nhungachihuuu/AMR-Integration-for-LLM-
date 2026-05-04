import contextlib
import torch
from torch.cuda.amp import autocast as autocast
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import (
    LoraConfig,
    get_peft_model,
    # get_peft_model_state_dict,
    # prepare_model_for_int8_training,
    # prepare_model_for_kbit_training as prepare_model_for_int8_training,
    # set_peft_model_state_dict,
)
import math

ignore_index = -100


class LLM(torch.nn.Module):

    def __init__(
        self,
        args,
    ):
        super().__init__()
        self.args = args
        self.max_txt_len = args.max_txt_len
        self.max_new_tokens = args.max_new_tokens

        # lora_r: int = 8
        # lora_alpha: int = 16
        # lora_dropout: float = 0.05
        # if args.lora == 7: 
        #         lora_target_modules = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
        # elif args.llm_model_name == 'mixtral-8x7b':
        #         lora_target_modules = [
        #         "q_proj", "k_proj", "v_proj", "o_proj",  # Attention
        #         "gate",                                    # Router
        #         "w1", "w2", "w3"                          # Experts
        #     ]
        # else:
        #     lora_target_modules = [
        #         "q_proj",
        #         "v_proj",
        #     ]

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
            # "device_map": "cpu",
            "revision": "main",
        }
        self.tokenizer = AutoTokenizer.from_pretrained(args.llm_model_path, use_fast=False, revision=kwargs["revision"])
        self.tokenizer.pad_token_id = 0 #because im setting pad token to the left so there pad token = bos
        self.tokenizer.padding_side = 'left'

        model = AutoModelForCausalLM.from_pretrained(
            args.llm_model_path,
            torch_dtype=torch.bfloat16,
            low_cpu_mem_usage=True,
            attn_implementation="flash_attention_2",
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
            model = get_peft_model(model, config)

        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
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

    def forward(self, samples):

        # encode each segment 
        # task_infos = self.tokenizer(samples["task_infos"], add_special_tokens=False)
        # encode each segment
        # if self.args.dataset != ['cnn']:
        #     task_infos = self.tokenizer(samples["task_infos"], add_special_tokens=False)    

        prompt = self.tokenizer(samples["prompt"], add_special_tokens=False)
        labels = self.tokenizer(samples["assistant"], add_special_tokens=False)
        system = self.tokenizer("system", add_special_tokens=False)
        user = self.tokenizer("user", add_special_tokens=False)
        assistant = self.tokenizer("assistant", add_special_tokens=False)
        pre_passage = self.tokenizer("\n-Passage:", add_special_tokens=False)
        newline = self.tokenizer("\n", add_special_tokens=False)

        # get embeds for special tokens and "system"/"user"/"assistant" 
        pad_embeds = self.word_embedding(torch.tensor(self.tokenizer.pad_token_id).to(self.model.device)).unsqueeze(0) #<|finetune_right_pad_id|>: 128004
        bos_embeds = self.word_embedding(torch.tensor(self.tokenizer.bos_token_id).to(self.model.device)).unsqueeze(0) #<|begin_of_text|>: 128000

        eot_embeds = self.word_embedding(torch.tensor(128009).to(self.model.device)).unsqueeze(0) # <|eot_id|>: 128001
        sh_embeds = self.word_embedding(torch.tensor(128006).to(self.model.device)).unsqueeze(0) # <|start_header_id|>: 128006
        eh_embeds = self.word_embedding(torch.tensor(128007).to(self.model.device)).unsqueeze(0)  # <|end_header_id|>: 128007

        system_embeds = self.word_embedding(torch.tensor(system.input_ids).to(self.model.device))
        user_embeds = self.word_embedding(torch.tensor(user.input_ids).to(self.model.device))
        assistant_embeds = self.word_embedding(torch.tensor(assistant.input_ids).to(self.model.device))
        pre_passage_embeds = self.word_embedding(torch.tensor(pre_passage.input_ids).to(self.model.device))
        newline_embeds = self.word_embedding(torch.tensor(newline.input_ids).to(self.model.device))
        


        

        batch_size = len(samples['index'])
        batch_inputs_embeds = []
        batch_attention_mask = []
        batch_label_input_ids = []
        for i in range(batch_size):
            # Get sentences for this batch item
            sentences = samples['sentence'][i]  # This is a list of sentences
            
            # Tokennize each sentence and store a list "tokenized_sentences"
            sentence_vars = {}
            tokenized_sentences = []
            for j, sentence in enumerate(sentences):
                # Create variable names like sent1, sent2, etc.
                var_name = f"sent{j+1}"
                sent_tokens = self.tokenizer(sentence, add_special_tokens=False)
                sentence_vars[var_name] =  sent_tokens.input_ids
                tokenized_sentences.append(sentence_vars[var_name])
            emb_sentences = []
            for k in tokenized_sentences:

                emb_sentence = self.word_embedding(torch.tensor(k).to(self.model.device))
                emb_sentences.append(emb_sentence)



            #Get embedding for each text segment 
            # label_input_ids = labels.input_ids[i] + [self.tokenizer.eos_token_id]
            # input_ids = passages.input_ids[i][:self.max_txt_len] + task_infos.input_ids[i] + label_input_ids
            # rest_input_ids =  task_infos.input_ids[i] + label_input_ids
            prompt_embeds = self.word_embedding(torch.tensor(prompt.input_ids[i]).to(self.model.device))
            # if self.args.dataset != ['cnn']:
            #     task_infos_embeds = self.word_embedding(torch.tensor(task_infos.input_ids[i]).to(self.model.device))
            if samples['dataset'][i] != 'cnn': 
                task_infos = self.tokenizer(samples["task_infos"][i], add_special_tokens=False)
                task_infos_embeds = self.word_embedding(torch.tensor(task_infos.input_ids).to(self.model.device))
            # task_infos_embeds = self.word_embedding(torch.tensor(task_infos.input_ids[i]).to(self.model.device))
            label_embeds = self.word_embedding(torch.tensor(labels.input_ids[i]).to(self.model.device))
            # print(f"bos_embeds shape: {bos_embeds.shape}")
            # print(f"First sentence emb shape: {emb_sentences[0].shape}")
            # print(f"max length sentence emb shape: {max(emb_sentences, key=lambda x: x.shape[0]).shape}")
            # print(f"Min length sentence emb shape: {min(emb_sentences, key=lambda x: x.shape[0]).shape}")
            # print(f"n sent : {len(emb_sentences)}")
            # print(f"label_embeds shape: {label_embeds.shape}")
            # print(f"task_infos_embeds shape: {task_infos_embeds.shape}")
            # print(f"system_embeds shape: {system_embeds.shape}")
            # print(f"prompt_embeds shape: {prompt_embeds.shape}")

            #assemble sentence list and amr list 
            sent_amr_emb_list = []
            for idx in range(len(emb_sentences)):
                sent_amr_emb_list.append(emb_sentences[idx])

            sent_amr_embeds = torch.cat(sent_amr_emb_list, dim = 0)
            #Test input to the model
            # Flatten tokenized_sentences 
            flat_tokenized_sentences = []
            for sentence_tokens in tokenized_sentences:
                flat_tokenized_sentences.extend(sentence_tokens)
            # input_ids = ([self.tokenizer.bos_token_id] + [128006] + system.input_ids + [128007] + prompt.input_ids[i] + [128009]
            # +[128006] + user.input_ids + [128007] + pre_passage.input_ids + flat_tokenized_sentences + newline.input_ids +task_infos.input_ids[i] + [128009]
            # + [128006] + assistant.input_ids + [128007] + labels.input_ids[i] + [128009])

            # test_input_model = self.tokenizer.batch_decode([input_ids], skip_special_tokens=False)
            # with open('test_input.txt', 'a') as f:
            #     f.write(test_input_model[0] + "\n" + "-"*50 + "\n")
            # print(test_input_model)
            if samples['dataset'][i] != 'cnn': 
                inputs_embeds = torch.cat([bos_embeds, sh_embeds, system_embeds,eh_embeds, prompt_embeds,eot_embeds,
                                       sh_embeds, user_embeds,eh_embeds, pre_passage_embeds, sent_amr_embeds, newline_embeds, task_infos_embeds, eot_embeds,
                                       sh_embeds, assistant_embeds,eh_embeds, label_embeds, eot_embeds ], dim=0)
            else: 
                inputs_embeds = torch.cat([bos_embeds, sh_embeds, system_embeds,eh_embeds, prompt_embeds,eot_embeds,
                                        sh_embeds, user_embeds,eh_embeds, sent_amr_embeds, eot_embeds,
                                        sh_embeds, assistant_embeds,eh_embeds, label_embeds, eot_embeds ], dim=0)
            
            if samples['dataset'][i] != 'cnn': 
                prefix_length = (bos_embeds.shape[0] + sh_embeds.shape[0] + system_embeds.shape[0] + 
                            eh_embeds.shape[0] + prompt_embeds.shape[0] + eot_embeds.shape[0] +
                            sh_embeds.shape[0] + user_embeds.shape[0] + eh_embeds.shape[0] + 
                            sent_amr_embeds.shape[0] + task_infos_embeds.shape[0] + eot_embeds.shape[0] + pre_passage_embeds.shape[0] + newline_embeds.shape[0]+
                            sh_embeds.shape[0] + assistant_embeds.shape[0] + eh_embeds.shape[0])
            else:
                prefix_length = (bos_embeds.shape[0] + sh_embeds.shape[0] + system_embeds.shape[0] + 
                            eh_embeds.shape[0] + prompt_embeds.shape[0] + eot_embeds.shape[0] +
                            sh_embeds.shape[0] + user_embeds.shape[0] + eh_embeds.shape[0] + 
                            sent_amr_embeds.shape[0] + eot_embeds.shape[0] 
                            + sh_embeds.shape[0] + assistant_embeds.shape[0] + eh_embeds.shape[0])

        
            # Create label_input_ids: ignore_index for prefix, actual labels for response
            label_input_ids = ([ignore_index] * prefix_length + 
                            labels.input_ids[i] + [128009])  # Add eot_id at the end
            # After creating label_input_ids, add these debug prints:
            # print(f"Sample {i}:")
            # print(f"Total sequence length: {len(label_input_ids)}")
            # print(f"Number of ignored tokens: {label_input_ids.count(ignore_index)}")
            # print(f"Number of loss-contributing tokens: {len([x for x in label_input_ids if x != ignore_index])}")
            # print(f"Label preview: {label_input_ids[:50]}...")  # First 50 tokens
            # print(f"Label end: {label_input_ids[-20:]}")  # Last 20 tokens

            # Visualize which parts are masked
            # mask_visualization = ['X' if x == ignore_index else 'O' for x in label_input_ids]
            # print(f"Mask pattern (X=ignored, O=loss): {''.join(mask_visualization[:100])}")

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

        # encode each segment (exclude label)
        # task_infos = self.tokenizer(samples["task_infos"], add_special_tokens=False)
        # if self.args.dataset != ['cnn']:
        #     task_infos = self.tokenizer(samples["task_infos"], add_special_tokens=False)    

        prompt = self.tokenizer(samples["prompt"], add_special_tokens=False)
        labels = self.tokenizer(samples["assistant"], add_special_tokens=False)
        system = self.tokenizer("system", add_special_tokens=False)
        user = self.tokenizer("user", add_special_tokens=False)
        assistant = self.tokenizer("assistant", add_special_tokens=False)
        pre_passage = self.tokenizer("\n-Passage:", add_special_tokens=False)
        newline = self.tokenizer("\n", add_special_tokens=False)

        # get embeds for special tokens and "system"/"user"/"assistant" 
        pad_embeds = self.word_embedding(torch.tensor(self.tokenizer.pad_token_id).to(self.model.device)).unsqueeze(0) #<|finetune_right_pad_id|>: 128004
        bos_embeds = self.word_embedding(torch.tensor(self.tokenizer.bos_token_id).to(self.model.device)).unsqueeze(0) #<|begin_of_text|>: 128000

        eot_embeds = self.word_embedding(torch.tensor(128009).to(self.model.device)).unsqueeze(0) # <|eot_id|>: 128001
        sh_embeds = self.word_embedding(torch.tensor(128006).to(self.model.device)).unsqueeze(0) # <|start_header_id|>: 128006
        eh_embeds = self.word_embedding(torch.tensor(128007).to(self.model.device)).unsqueeze(0)  # <|end_header_id|>: 128007

        system_embeds = self.word_embedding(torch.tensor(system.input_ids).to(self.model.device))
        user_embeds = self.word_embedding(torch.tensor(user.input_ids).to(self.model.device))
        assistant_embeds = self.word_embedding(torch.tensor(assistant.input_ids).to(self.model.device))
        pre_passage_embeds = self.word_embedding(torch.tensor(pre_passage.input_ids).to(self.model.device))
        newline_embeds = self.word_embedding(torch.tensor(newline.input_ids).to(self.model.device))

        batch_size = len(samples['index'])
        test_input_model_list = []
        batch_inputs_embeds = []
        batch_attention_mask = []
        for i in range(batch_size):
            # Get sentences for this batch item
            sentences = samples['sentence'][i]  # This is a list of sentences
            # Tokennize each sentence and store a list "tokenized_sentences"
            sentence_vars = {}
            tokenized_sentences = []
            for j, sentence in enumerate(sentences):
                # Create variable names like sent1, sent2, etc.
                var_name = f"sent{j+1}"
                sent_tokens = self.tokenizer(sentence, add_special_tokens=False)
                sentence_vars[var_name] =  sent_tokens.input_ids
                tokenized_sentences.append(sentence_vars[var_name])
            emb_sentences = []
            for k in tokenized_sentences:

                emb_sentence = self.word_embedding(torch.tensor(k).to(self.model.device))
                emb_sentences.append(emb_sentence)
            
            # encode graphs
            # graph_embeds = self.encode_graphs(samples['amr_linearized'][i])

            #Get embedding for each text segment (exclude label)

            prompt_embeds = self.word_embedding(torch.tensor(prompt.input_ids[i]).to(self.model.device))
            # task_infos_embeds = self.word_embedding(torch.tensor(task_infos.input_ids[i]).to(self.model.device))
            # if self.args.dataset != ['cnn']:
            #     task_infos_embeds = self.word_embedding(torch.tensor(task_infos.input_ids[i]).to(self.model.device))
            if samples['dataset'][i] != 'cnn': 
                task_infos = self.tokenizer(samples["task_infos"][i], add_special_tokens=False)
                task_infos_embeds = self.word_embedding(torch.tensor(task_infos.input_ids).to(self.model.device))

            #check shape
            # print(f"bos_embeds shape: {bos_embeds.shape}")
            # print(f"First sentence emb shape: {emb_sentences[0].shape}")
            # print(f"max length sentence emb shape: {max(emb_sentences, key=lambda x: x.shape[0]).shape}")
            # print(f"Min length sentence emb shape: {min(emb_sentences, key=lambda x: x.shape[0]).shape}")
            # print(f"n sent : {len(emb_sentences)}")
            # print(f"graph_embeds shape: {graph_embeds.shape}")
            # print(f"task_infos_embeds shape: {task_infos_embeds.shape}")
            # print(f"system_embeds shape: {system_embeds.shape}")
            # print(f"prompt_embeds shape: {prompt_embeds.shape}")

            #assemble sentence list and amr list 
            sent_amr_emb_list = []
            for idx in range(len(emb_sentences)):
                sent_amr_emb_list.append(emb_sentences[idx])
                # sent_amr_emb_list.append(graph_embeds[idx].unsqueeze(0))

            sent_amr_embeds = torch.cat(sent_amr_emb_list, dim = 0)
            if samples['dataset'][i] != 'cnn': 
                inputs_embeds = torch.cat([bos_embeds, sh_embeds, system_embeds,eh_embeds, prompt_embeds,eot_embeds,
                                       sh_embeds, user_embeds,eh_embeds, pre_passage_embeds, sent_amr_embeds, newline_embeds, task_infos_embeds, eot_embeds,
                                       sh_embeds, assistant_embeds,eh_embeds ], dim=0)
            else:
                inputs_embeds = torch.cat([bos_embeds, sh_embeds, system_embeds,eh_embeds, prompt_embeds,eot_embeds,
                                       sh_embeds, user_embeds,eh_embeds, sent_amr_embeds, eot_embeds,
                                       sh_embeds, assistant_embeds,eh_embeds ], dim=0)
            
            #Test input to the model
            # Flatten tokenized_sentences 
            flat_tokenized_sentences = []
            for sentence_tokens in tokenized_sentences:
                flat_tokenized_sentences.extend(sentence_tokens)
            if samples['dataset'][i] != 'cnn': 
                input_ids = ([self.tokenizer.bos_token_id] + [128006] + system.input_ids + [128007] + prompt.input_ids[i] + [128009]
                +[128006] + user.input_ids + [128007] + pre_passage.input_ids + flat_tokenized_sentences + newline.input_ids +task_infos.input_ids + [128009]
                + [128006] + assistant.input_ids + [128007])
            else:
                input_ids = ([self.tokenizer.bos_token_id] + [128006] + system.input_ids + [128007] + prompt.input_ids[i] + [128009]
                +[128006] + user.input_ids + [128007] + flat_tokenized_sentences + [128009]
                + [128006] + assistant.input_ids + [128007])

            test_input_model = self.tokenizer.batch_decode([input_ids], skip_special_tokens=False)
            test_input_model_list.append(test_input_model[0])

            # with open('test_input_for_inference.txt', 'a') as f:
            #     f.write(test_input_model[0] + "\n" + "-"*50 + "\n")
            # print(f"Final inputs_embeds shape: {inputs_embeds.shape}")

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

        result = {'Index': samples['index'],
                'Doc_keys': samples['doc_keys'],
                'Input': test_input_model_list, 
                'Output': pred,
                'Gold': samples['assistant']}
        if 'event_id' in samples:  
            result['Event_id'] = samples['event_id']
        if 'chunk_id' in samples:
                result['Chunk_id'] = samples['chunk_id']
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


    def perplexity(self, samples, disable_amr = False, save_amr=False):

        # encode each segment (exclude label)
        # task_infos = self.tokenizer(samples["task_infos"], add_special_tokens=False)
        if self.args.dataset != ['cnn']:
            task_infos = self.tokenizer(samples["task_infos"], add_special_tokens=False)    

        prompt = self.tokenizer(samples["prompt"], add_special_tokens=False)
        labels = self.tokenizer(samples["assistant"], add_special_tokens=False)
        system = self.tokenizer("system", add_special_tokens=False)
        user = self.tokenizer("user", add_special_tokens=False)
        assistant = self.tokenizer("assistant", add_special_tokens=False)
        pre_passage = self.tokenizer("\n-Passage:", add_special_tokens=False)
        newline = self.tokenizer("\n", add_special_tokens=False)

        # get embeds for special tokens and "system"/"user"/"assistant" 
        pad_embeds = self.word_embedding(torch.tensor(self.tokenizer.pad_token_id).to(self.model.device)).unsqueeze(0) #<|finetune_right_pad_id|>: 128004
        bos_embeds = self.word_embedding(torch.tensor(self.tokenizer.bos_token_id).to(self.model.device)).unsqueeze(0) #<|begin_of_text|>: 128000

        eot_embeds = self.word_embedding(torch.tensor(128009).to(self.model.device)).unsqueeze(0) # <|eot_id|>: 128001
        sh_embeds = self.word_embedding(torch.tensor(128006).to(self.model.device)).unsqueeze(0) # <|start_header_id|>: 128006
        eh_embeds = self.word_embedding(torch.tensor(128007).to(self.model.device)).unsqueeze(0)  # <|end_header_id|>: 128007

        system_embeds = self.word_embedding(torch.tensor(system.input_ids).to(self.model.device))
        user_embeds = self.word_embedding(torch.tensor(user.input_ids).to(self.model.device))
        assistant_embeds = self.word_embedding(torch.tensor(assistant.input_ids).to(self.model.device))
        pre_passage_embeds = self.word_embedding(torch.tensor(pre_passage.input_ids).to(self.model.device))
        newline_embeds = self.word_embedding(torch.tensor(newline.input_ids).to(self.model.device))

        batch_size = len(samples['index'])
        test_input_model_list = []
        batch_inputs_embeds = []
        batch_attention_mask = []
        for i in range(batch_size):
            # Get sentences for this batch item
            sentences = samples['sentence'][i]  # This is a list of sentences
            # Tokennize each sentence and store a list "tokenized_sentences"
            sentence_vars = {}
            tokenized_sentences = []
            for j, sentence in enumerate(sentences):
                # Create variable names like sent1, sent2, etc.
                var_name = f"sent{j+1}"
                sent_tokens = self.tokenizer(sentence, add_special_tokens=False)
                sentence_vars[var_name] =  sent_tokens.input_ids
                tokenized_sentences.append(sentence_vars[var_name])
            emb_sentences = []
            for k in tokenized_sentences:

                emb_sentence = self.word_embedding(torch.tensor(k).to(self.model.device))
                emb_sentences.append(emb_sentence)
            
            # encode graphs
            # graph_embeds = self.encode_graphs(samples['amr_linearized'][i])

            #Get embedding for each text segment (exclude label)

            prompt_embeds = self.word_embedding(torch.tensor(prompt.input_ids[i]).to(self.model.device))
            # task_infos_embeds = self.word_embedding(torch.tensor(task_infos.input_ids[i]).to(self.model.device))
            if self.args.dataset != ['cnn']:
                task_infos_embeds = self.word_embedding(torch.tensor(task_infos.input_ids[i]).to(self.model.device))

            #check shape
            # print(f"bos_embeds shape: {bos_embeds.shape}")
            # print(f"First sentence emb shape: {emb_sentences[0].shape}")
            # print(f"max length sentence emb shape: {max(emb_sentences, key=lambda x: x.shape[0]).shape}")
            # print(f"Min length sentence emb shape: {min(emb_sentences, key=lambda x: x.shape[0]).shape}")
            # print(f"n sent : {len(emb_sentences)}")
            # print(f"graph_embeds shape: {graph_embeds.shape}")
            # print(f"task_infos_embeds shape: {task_infos_embeds.shape}")
            # print(f"system_embeds shape: {system_embeds.shape}")
            # print(f"prompt_embeds shape: {prompt_embeds.shape}")

            #assemble sentence list and amr list 
            sent_amr_emb_list = []
            for idx in range(len(emb_sentences)):
                sent_amr_emb_list.append(emb_sentences[idx])
                # sent_amr_emb_list.append(graph_embeds[idx].unsqueeze(0))

            sent_amr_embeds = torch.cat(sent_amr_emb_list, dim = 0)
            if self.args.dataset != ['cnn']:
                inputs_embeds = torch.cat([bos_embeds, sh_embeds, system_embeds,eh_embeds, prompt_embeds,eot_embeds,
                                       sh_embeds, user_embeds,eh_embeds, pre_passage_embeds, sent_amr_embeds, newline_embeds, task_infos_embeds, eot_embeds,
                                       sh_embeds, assistant_embeds,eh_embeds ], dim=0)
            if self.args.dataset == ['cnn']:
                inputs_embeds = torch.cat([bos_embeds, sh_embeds, system_embeds,eh_embeds, prompt_embeds,eot_embeds,
                                       sh_embeds, user_embeds,eh_embeds, sent_amr_embeds, eot_embeds,
                                       sh_embeds, assistant_embeds,eh_embeds ], dim=0)
            
            #Test input to the model
            # Flatten tokenized_sentences 
            flat_tokenized_sentences = []
            for sentence_tokens in tokenized_sentences:
                flat_tokenized_sentences.extend(sentence_tokens)
            if self.args.dataset != ['cnn']:
                input_ids = ([self.tokenizer.bos_token_id] + [128006] + system.input_ids + [128007] + prompt.input_ids[i] + [128009]
                +[128006] + user.input_ids + [128007] + pre_passage.input_ids + flat_tokenized_sentences + newline.input_ids +task_infos.input_ids[i] + [128009]
                + [128006] + assistant.input_ids + [128007])
            if self.args.dataset == ['cnn']:
                input_ids = ([self.tokenizer.bos_token_id] + [128006] + system.input_ids + [128007] + prompt.input_ids[i] + [128009]
                +[128006] + user.input_ids + [128007] + flat_tokenized_sentences + [128009]
                + [128006] + assistant.input_ids + [128007])

            test_input_model = self.tokenizer.batch_decode([input_ids], skip_special_tokens=False)
            test_input_model_list.append(test_input_model[0])

            # with open('test_input_for_inference.txt', 'a') as f:
            #     f.write(test_input_model[0] + "\n" + "-"*50 + "\n")
            # print(f"Final inputs_embeds shape: {inputs_embeds.shape}")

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

        result = {'Index': samples['index'],
                'Doc_keys': samples['doc_keys'],
                'Input': test_input_model_list, 
                'Output': pred,
                'Gold': samples['assistant']}
        if 'event_id' in samples:  
            result['Event_id'] = samples['event_id']
        if 'chunk_id' in samples:
                result['Chunk_id'] = samples['chunk_id']
        return result


    def get_perplexity(self, samples):

        # encode each segment 
        # task_infos = self.tokenizer(samples["task_infos"], add_special_tokens=False)
        # encode each segment
        if self.args.dataset != ['cnn']:
            task_infos = self.tokenizer(samples["task_infos"], add_special_tokens=False)    

        prompt = self.tokenizer(samples["prompt"], add_special_tokens=False)
        labels = self.tokenizer(samples["assistant"], add_special_tokens=False)
        system = self.tokenizer("system", add_special_tokens=False)
        user = self.tokenizer("user", add_special_tokens=False)
        assistant = self.tokenizer("assistant", add_special_tokens=False)
        pre_passage = self.tokenizer("\n-Passage:", add_special_tokens=False)
        newline = self.tokenizer("\n", add_special_tokens=False)

        # get embeds for special tokens and "system"/"user"/"assistant" 
        pad_embeds = self.word_embedding(torch.tensor(self.tokenizer.pad_token_id).to(self.model.device)).unsqueeze(0) #<|finetune_right_pad_id|>: 128004
        bos_embeds = self.word_embedding(torch.tensor(self.tokenizer.bos_token_id).to(self.model.device)).unsqueeze(0) #<|begin_of_text|>: 128000

        eot_embeds = self.word_embedding(torch.tensor(128009).to(self.model.device)).unsqueeze(0) # <|eot_id|>: 128001
        sh_embeds = self.word_embedding(torch.tensor(128006).to(self.model.device)).unsqueeze(0) # <|start_header_id|>: 128006
        eh_embeds = self.word_embedding(torch.tensor(128007).to(self.model.device)).unsqueeze(0)  # <|end_header_id|>: 128007

        system_embeds = self.word_embedding(torch.tensor(system.input_ids).to(self.model.device))
        user_embeds = self.word_embedding(torch.tensor(user.input_ids).to(self.model.device))
        assistant_embeds = self.word_embedding(torch.tensor(assistant.input_ids).to(self.model.device))
        pre_passage_embeds = self.word_embedding(torch.tensor(pre_passage.input_ids).to(self.model.device))
        newline_embeds = self.word_embedding(torch.tensor(newline.input_ids).to(self.model.device))
        


        

        batch_size = len(samples['index'])
        batch_inputs_embeds = []
        batch_attention_mask = []
        batch_label_input_ids = []
        for i in range(batch_size):
            # Get sentences for this batch item
            sentences = samples['sentence'][i]  # This is a list of sentences
            
            # Tokennize each sentence and store a list "tokenized_sentences"
            sentence_vars = {}
            tokenized_sentences = []
            for j, sentence in enumerate(sentences):
                # Create variable names like sent1, sent2, etc.
                var_name = f"sent{j+1}"
                sent_tokens = self.tokenizer(sentence, add_special_tokens=False)
                sentence_vars[var_name] =  sent_tokens.input_ids
                tokenized_sentences.append(sentence_vars[var_name])
            emb_sentences = []
            for k in tokenized_sentences:

                emb_sentence = self.word_embedding(torch.tensor(k).to(self.model.device))
                emb_sentences.append(emb_sentence)



            #Get embedding for each text segment 
            # label_input_ids = labels.input_ids[i] + [self.tokenizer.eos_token_id]
            # input_ids = passages.input_ids[i][:self.max_txt_len] + task_infos.input_ids[i] + label_input_ids
            # rest_input_ids =  task_infos.input_ids[i] + label_input_ids
            prompt_embeds = self.word_embedding(torch.tensor(prompt.input_ids[i]).to(self.model.device))
            if self.args.dataset != ['cnn']:
                task_infos_embeds = self.word_embedding(torch.tensor(task_infos.input_ids[i]).to(self.model.device))

            # task_infos_embeds = self.word_embedding(torch.tensor(task_infos.input_ids[i]).to(self.model.device))
            label_embeds = self.word_embedding(torch.tensor(labels.input_ids[i]).to(self.model.device))
            # print(f"bos_embeds shape: {bos_embeds.shape}")
            # print(f"First sentence emb shape: {emb_sentences[0].shape}")
            # print(f"max length sentence emb shape: {max(emb_sentences, key=lambda x: x.shape[0]).shape}")
            # print(f"Min length sentence emb shape: {min(emb_sentences, key=lambda x: x.shape[0]).shape}")
            # print(f"n sent : {len(emb_sentences)}")
            # print(f"label_embeds shape: {label_embeds.shape}")
            # print(f"task_infos_embeds shape: {task_infos_embeds.shape}")
            # print(f"system_embeds shape: {system_embeds.shape}")
            # print(f"prompt_embeds shape: {prompt_embeds.shape}")

            #assemble sentence list and amr list 
            sent_amr_emb_list = []
            for idx in range(len(emb_sentences)):
                sent_amr_emb_list.append(emb_sentences[idx])

            sent_amr_embeds = torch.cat(sent_amr_emb_list, dim = 0)
            #Test input to the model
            # Flatten tokenized_sentences 
            flat_tokenized_sentences = []
            for sentence_tokens in tokenized_sentences:
                flat_tokenized_sentences.extend(sentence_tokens)
            # input_ids = ([self.tokenizer.bos_token_id] + [128006] + system.input_ids + [128007] + prompt.input_ids[i] + [128009]
            # +[128006] + user.input_ids + [128007] + pre_passage.input_ids + flat_tokenized_sentences + newline.input_ids +task_infos.input_ids[i] + [128009]
            # + [128006] + assistant.input_ids + [128007] + labels.input_ids[i] + [128009])

            # test_input_model = self.tokenizer.batch_decode([input_ids], skip_special_tokens=False)
            # with open('test_input.txt', 'a') as f:
            #     f.write(test_input_model[0] + "\n" + "-"*50 + "\n")
            # print(test_input_model)
            if self.args.dataset != ['cnn']:
                inputs_embeds = torch.cat([bos_embeds, sh_embeds, system_embeds,eh_embeds, prompt_embeds,eot_embeds,
                                       sh_embeds, user_embeds,eh_embeds, pre_passage_embeds, sent_amr_embeds, newline_embeds, task_infos_embeds, eot_embeds,
                                       sh_embeds, assistant_embeds,eh_embeds, label_embeds, eot_embeds ], dim=0)
            else: 
                inputs_embeds = torch.cat([bos_embeds, sh_embeds, system_embeds,eh_embeds, prompt_embeds,eot_embeds,
                                        sh_embeds, user_embeds,eh_embeds, sent_amr_embeds, eot_embeds,
                                        sh_embeds, assistant_embeds,eh_embeds, label_embeds, eot_embeds ], dim=0)
            
            if self.args.dataset != ['cnn']:
                prefix_length = (bos_embeds.shape[0] + sh_embeds.shape[0] + system_embeds.shape[0] + 
                            eh_embeds.shape[0] + prompt_embeds.shape[0] + eot_embeds.shape[0] +
                            sh_embeds.shape[0] + user_embeds.shape[0] + eh_embeds.shape[0] + 
                            sent_amr_embeds.shape[0] + task_infos_embeds.shape[0] + eot_embeds.shape[0] + pre_passage_embeds.shape[0] + newline_embeds.shape[0]+
                            sh_embeds.shape[0] + assistant_embeds.shape[0] + eh_embeds.shape[0])
            else:
                prefix_length = (bos_embeds.shape[0] + sh_embeds.shape[0] + system_embeds.shape[0] + 
                            eh_embeds.shape[0] + prompt_embeds.shape[0] + eot_embeds.shape[0] +
                            sh_embeds.shape[0] + user_embeds.shape[0] + eh_embeds.shape[0] + 
                            sent_amr_embeds.shape[0] + eot_embeds.shape[0] 
                            + sh_embeds.shape[0] + assistant_embeds.shape[0] + eh_embeds.shape[0])

        
            # Create label_input_ids: ignore_index for prefix, actual labels for response
            label_input_ids = ([ignore_index] * prefix_length + 
                            labels.input_ids[i] + [128009])  # Add eot_id at the end
            # After creating label_input_ids, add these debug prints:
            # print(f"Sample {i}:")
            # print(f"Total sequence length: {len(label_input_ids)}")
            # print(f"Number of ignored tokens: {label_input_ids.count(ignore_index)}")
            # print(f"Number of loss-contributing tokens: {len([x for x in label_input_ids if x != ignore_index])}")
            # print(f"Label preview: {label_input_ids[:50]}...")  # First 50 tokens
            # print(f"Label end: {label_input_ids[-20:]}")  # Last 20 tokens

            # Visualize which parts are masked
            # mask_visualization = ['X' if x == ignore_index else 'O' for x in label_input_ids]
            # print(f"Mask pattern (X=ignored, O=loss): {''.join(mask_visualization[:100])}")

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
        loss = outputs.loss
        perplexity = math.exp(loss.item())
        return perplexity