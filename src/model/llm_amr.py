import contextlib
import torch
import torch.nn as nn
from torch.cuda.amp import autocast as autocast
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import (
    LoraConfig,
    get_peft_model,
    PeftModel
    # get_peft_model_state_dict,
    # prepare_model_for_int8_training,
    # set_peft_model_state_dict,
)
from src.model.amr_encoder import AMR_encoder


# from src.model.gnn import load_gnn_model

def print_snapshot():
    torch.cuda.synchronize()
    print(f"alloc={torch.cuda.memory_allocated()/1e9:.2f}GB "
          f"reserved={torch.cuda.memory_reserved()/1e9:.2f}GB  "
          f"peak={torch.cuda.max_memory_allocated()/1e9:.2f}GB")

ignore_index = -100


class LLM_amr(torch.nn.Module):

    def __init__(
        self,
        args,
    ):
        super().__init__()
        # self.max_txt_len = args.max_txt_len
        self.max_new_tokens = args.max_new_tokens
        self.args = args

        print('Loading LLAMA')
        kwargs = {
            "revision": "main",
        }

        self.tokenizer = AutoTokenizer.from_pretrained(args.llm_model_path, use_fast=False, revision=kwargs["revision"])
        self.tokenizer.pad_token_id = 0
        self.tokenizer.padding_side = 'left'

        model = AutoModelForCausalLM.from_pretrained(
            args.llm_model_path,
            torch_dtype=torch.bfloat16,
            low_cpu_mem_usage=True,
            attn_implementation="flash_attention_2",
            **kwargs
        )
        model.config.use_cache = False   # Disable during training
        print('Right after creating model:')
        print_snapshot()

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


        if args.llm_frozen:
            print("Freezing LLAMA!")
            for name, param in model.named_parameters():
                param.requires_grad = False
        else:
            print("Training LLAMA with LORA!")
            # lora_r: int = 8
            # lora_alpha: int = 16
            # lora_dropout: float = 0.05
            # lora_target_modules = [
            #     "q_proj",
            #     "v_proj",
            # ]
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

        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.enable_input_require_grads()
        self.model = model
        print('Finish loading LLAMA!')

        self.word_embedding = self.model.model.get_input_embeddings()

        with torch.no_grad():
            # Always build IDs as LONG on CPU first
            pad_id = torch.tensor(self.tokenizer.pad_token_id, dtype=torch.long)
            bos_id = torch.tensor(self.tokenizer.bos_token_id, dtype=torch.long)

            # Your hard-coded special ids
            eot_id = torch.tensor(128009, dtype=torch.long)
            sh_id  = torch.tensor(128006, dtype=torch.long)
            eh_id  = torch.tensor(128007, dtype=torch.long)

            # Small text tags (token id sequences)
            system_ids     = torch.tensor(self.tokenizer("system",     add_special_tokens=False).input_ids, dtype=torch.long)
            user_ids       = torch.tensor(self.tokenizer("user",       add_special_tokens=False).input_ids, dtype=torch.long)
            assistant_ids  = torch.tensor(self.tokenizer("assistant",  add_special_tokens=False).input_ids, dtype=torch.long)
            pre_passage_ids= torch.tensor(self.tokenizer("\n-Passage:", add_special_tokens=False).input_ids, dtype=torch.long)
            newline_ids    = torch.tensor(self.tokenizer("\n",         add_special_tokens=False).input_ids, dtype=torch.long)

            # Embed on the embedding weight device (important)
            emb_device = self.word_embedding.weight.device

            # ---- scalar tokens -> (1, hidden) ----
            pad_embeds = self.word_embedding(pad_id.to(emb_device)).unsqueeze(0)  # (1, hidden)
            bos_embeds = self.word_embedding(bos_id.to(emb_device)).unsqueeze(0)
            eot_embeds = self.word_embedding(eot_id.to(emb_device)).unsqueeze(0)
            sh_embeds  = self.word_embedding(sh_id.to(emb_device)).unsqueeze(0)
            eh_embeds  = self.word_embedding(eh_id.to(emb_device)).unsqueeze(0)

            # ---- text tags -> (seq_len, hidden) ----
            system_embeds      = self.word_embedding(system_ids.to(emb_device))
            user_embeds        = self.word_embedding(user_ids.to(emb_device))
            assistant_embeds   = self.word_embedding(assistant_ids.to(emb_device))
            pre_passage_embeds = self.word_embedding(pre_passage_ids.to(emb_device))
            newline_embeds     = self.word_embedding(newline_ids.to(emb_device))

        # Register as buffers so they move with DDP/FSDP/module.to(device)
        # persistent=False is optional; set to True (or just omit) if you want them saved in checkpoints.
        self.register_buffer("pad_embeds", pad_embeds, persistent=False)
        self.register_buffer("bos_embeds", bos_embeds, persistent=False)
        self.register_buffer("eot_embeds", eot_embeds, persistent=False)
        self.register_buffer("sh_embeds", sh_embeds, persistent=False)
        self.register_buffer("eh_embeds", eh_embeds, persistent=False)

        self.register_buffer("system_embeds", system_embeds, persistent=False)
        self.register_buffer("user_embeds", user_embeds, persistent=False)
        self.register_buffer("assistant_embeds", assistant_embeds, persistent=False)
        self.register_buffer("pre_passage_embeds", pre_passage_embeds, persistent=False)
        self.register_buffer("newline_embeds", newline_embeds, persistent=False)
        # # Cache special token embeddings to avoid repeated computation
        # with torch.no_grad():
        #     self.pad_embeds = self.word_embedding(torch.tensor(self.tokenizer.pad_token_id, device=self.model.device)).unsqueeze(0)
        #     self.bos_embeds = self.word_embedding(torch.tensor(self.tokenizer.bos_token_id, device=self.model.device)).unsqueeze(0)
        #     self.eot_embeds = self.word_embedding(torch.tensor(128009, device=self.model.device)).unsqueeze(0)
        #     self.sh_embeds = self.word_embedding(torch.tensor(128006, device=self.model.device)).unsqueeze(0)
        #     self.eh_embeds = self.word_embedding(torch.tensor(128007, device=self.model.device)).unsqueeze(0)
            
        #     # Cache text embeddings
        #     system = self.tokenizer("system", add_special_tokens=False)
        #     user = self.tokenizer("user", add_special_tokens=False)
        #     assistant = self.tokenizer("assistant", add_special_tokens=False)
        #     pre_passage = self.tokenizer("\n-Passage:", add_special_tokens=False)
        #     newline = self.tokenizer("\n", add_special_tokens=False)
            
        #     self.system_embeds = self.word_embedding(torch.tensor(system.input_ids, device=self.model.device))
        #     self.user_embeds = self.word_embedding(torch.tensor(user.input_ids, device=self.model.device))
        #     self.assistant_embeds = self.word_embedding(torch.tensor(assistant.input_ids, device=self.model.device))
        #     self.pre_passage_embeds = self.word_embedding(torch.tensor(pre_passage.input_ids, device=self.model.device))
        #     self.newline_embeds = self.word_embedding(torch.tensor(newline.input_ids, device=self.model.device))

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
        # print(f"At the beginning of forward - memory_allocated: {torch.cuda.memory_allocated()/1e9:.2f}GB")
        # print(f"At the beginning of forward - memory_reserved: {torch.cuda.memory_reserved()/1e9:.2f}GB")
        # print(f"At the beginning of forward - max_memory_allocated: {torch.cuda.max_memory_allocated()/1e9:.2f}GB")

        # encode each segment

        prompt = self.tokenizer(samples["prompt"], add_special_tokens=False)
        labels = self.tokenizer(samples["assistant"], add_special_tokens=False)
        #add new amr start and end token: 
        start_amr = self.tokenizer("<amr>", add_special_tokens=False)
        end_amr = self.tokenizer("</amr>", add_special_tokens=False)
        # system = self.tokenizer("system", add_special_tokens=False)
        # user = self.tokenizer("user", add_special_tokens=False)
        # assistant = self.tokenizer("assistant", add_special_tokens=False)
        # pre_passage = self.tokenizer("\n-Passage:", add_special_tokens=False)
        # newline = self.tokenizer("\n", add_special_tokens=False)

        # # get embeds for special tokens and "system"/"user"/"assistant" 
        # pad_embeds = self.word_embedding(torch.tensor(self.tokenizer.pad_token_id).to(self.model.device)).unsqueeze(0) #<|finetune_right_pad_id|>: 128004
        # bos_embeds = self.word_embedding(torch.tensor(self.tokenizer.bos_token_id).to(self.model.device)).unsqueeze(0) #<|begin_of_text|>: 128000

        # eot_embeds = self.word_embedding(torch.tensor(128009).to(self.model.device)).unsqueeze(0) # <|eot_id|>: 128009
        # sh_embeds = self.word_embedding(torch.tensor(128006).to(self.model.device)).unsqueeze(0) # <|start_header_id|>: 128006
        # eh_embeds = self.word_embedding(torch.tensor(128007).to(self.model.device)).unsqueeze(0)  # <|end_header_id|>: 128007

        # system_embeds = self.word_embedding(torch.tensor(system.input_ids).to(self.model.device))
        # user_embeds = self.word_embedding(torch.tensor(user.input_ids).to(self.model.device))
        # assistant_embeds = self.word_embedding(torch.tensor(assistant.input_ids).to(self.model.device))
        # pre_passage_embeds = self.word_embedding(torch.tensor(pre_passage.input_ids).to(self.model.device))
        # newline_embeds = self.word_embedding(torch.tensor(newline.input_ids).to(self.model.device))
        #emb for amr token : 
        start_amr_embeds = self.word_embedding(torch.tensor(start_amr.input_ids).to(self.model.device))
        end_amr_embeds = self.word_embedding(torch.tensor(end_amr.input_ids).to(self.model.device))

        
        batch_size = len(samples['index'])
        batch_inputs_embeds = []
        batch_attention_mask = []
        batch_label_input_ids = []
        

        for i in range(batch_size):
            # Get sentences for this batch item
            sentences = samples['sentence'][i]  # This is a list of sentences
            # print(f"len of sentences : {len(sentences)}")
            # print(sentences)
            linearized_amrs =  samples['amr'][i] # This is a list of amrs
            # print(f"len of sentences : {len(linearized_amrs)}")
            # print("linearized_amrs \n")
            # print(linearized_amrs)
            # --- DEBUG: verify sentence/AMR alignment ---
            n_sent = len(sentences) if sentences is not None else -1
            n_amr  = len(linearized_amrs) if linearized_amrs is not None else -1

            if n_sent != n_amr:
                print(
                    "\n[LLM_amr] Sentence/AMR count mismatch!",
                    f"\n  dataset       = {samples.get('dataset', ['?'])[i]}",
                    f"\n  index         = {samples.get('index', ['?'])[i]}",
                    f"\n  doc_keys      = {samples.get('doc_keys', ['?'])[i] if 'doc_keys' in samples else 'N/A'}",
                    f"\n  len(sentences)= {n_sent}",
                    f"\n  len(amrs)     = {n_amr}",
                    flush=True
                )

                # Print a small preview to avoid huge logs
                for k, s in enumerate(sentences[:min(3, n_sent)]):
                    print(f"  sentence[{k}] = {repr(s)[:200]}", flush=True)
                for k, a in enumerate(linearized_amrs[:min(3, n_amr)]):
                    print(f"  amr[{k}]      = {repr(a)[:200]}", flush=True)

                # Hard fail so you can find/fix the bad sample upstream
                raise AssertionError("Mismatch between number of sentences and AMRs in this sample")
            # --- END DEBUG ---



            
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
                
            # Tokennize each amr and store a list "tokenized_amr_linearized"
            amr_vars = {}
            tokenized_amr_linearized = []
            for j, amr in enumerate(linearized_amrs):
                # print(amr)
                # Create variable names like sent1, sent2, etc.
                var_name = f"amr{j+1}"
                amr_tokens = self.tokenizer(amr, add_special_tokens=False)
                # print(amr_tokens)
                
                amr_vars[var_name] =  amr_tokens.input_ids
                print(f"len of amr_tokens {len(amr_tokens.input_ids)}")
                tokenized_amr_linearized.append(amr_vars[var_name])
            emb_amrs = []
            for k in tokenized_amr_linearized:

                emb_amr = self.word_embedding(torch.tensor(k).to(self.model.device))
                emb_amrs.append(emb_amr)


            #Get embedding for each text segment 
            # label_input_ids = labels.input_ids[i] + [self.tokenizer.eos_token_id]
            # input_ids = passages.input_ids[i][:self.max_txt_len] + task_infos.input_ids[i] + label_input_ids
            # rest_input_ids =  task_infos.input_ids[i] + label_input_ids
            prompt_embeds = self.word_embedding(torch.tensor(prompt.input_ids[i]).to(self.model.device))

            if samples['dataset'][i] != 'cnn': 
                task_infos = self.tokenizer(samples["task_infos"][i], add_special_tokens=False)
                task_infos_embeds = self.word_embedding(torch.tensor(task_infos.input_ids).to(self.model.device))
            label_embeds = self.word_embedding(torch.tensor(labels.input_ids[i]).to(self.model.device))
            # print(f"bos_embeds shape: {bos_embeds.shape}")
            # print(f"First sentence emb shape: {emb_sentences[0].shape}")
            # print(f"max length sentence emb shape: {max(emb_sentences, key=lambda x: x.shape[0]).shape}")
            # print(f"Min length sentence emb shape: {min(emb_sentences, key=lambda x: x.shape[0]).shape}")
            # print(f"n sent : {len(emb_sentences)}")
            # print(f"graph_embeds shape: {graph_embeds.shape}")
            # print(f"label_embeds shape: {label_embeds.shape}")
            # print(f"task_infos_embeds shape: {task_infos_embeds.shape}")
            # print(f"system_embeds shape: {system_embeds.shape}")
            # print(f"prompt_embeds shape: {prompt_embeds.shape}")

            #assemble sentence list and amr list 
            sent_amr_emb_list = []
            for idx in range(len(emb_sentences)):
                sent_amr_emb_list.append(emb_sentences[idx])
                sent_amr_emb_list.append(start_amr_embeds)
                sent_amr_emb_list.append(emb_amrs[idx])
                sent_amr_emb_list.append(end_amr_embeds)

            sent_amr_embeds = torch.cat(sent_amr_emb_list, dim = 0)
            #Test input to the model
            # Flatten tokenized_sentences
            # flat_tokenized_sentences = []
            # for sentence_tokens in tokenized_sentences:
            #     flat_tokenized_sentences.extend(sentence_tokens)
            # input_ids = ([self.tokenizer.bos_token_id] + [128006] + system.input_ids + [128007] + prompt.input_ids[i] + [128009]
            # +[128006] + user.input_ids + [128007] + pre_passage.input_ids + flat_tokenized_sentences + newline.input_ids +task_infos.input_ids[i] + [128009]
            # + [128006] + assistant.input_ids + [128007] + labels.input_ids[i] + [128009])

            # test_input_model = self.tokenizer.batch_decode([input_ids], skip_special_tokens=False)
            # with open('train_input.txt', 'w') as f:
            #     f.write(test_input_model[0] + "\n" + "-"*50 + "\n")
            if samples['dataset'][i] != 'cnn': 
                inputs_embeds = torch.cat([self.bos_embeds, self.sh_embeds, self.system_embeds,self.eh_embeds, prompt_embeds,self.eot_embeds,
                                        self.sh_embeds, self.user_embeds,self.eh_embeds, self.pre_passage_embeds, sent_amr_embeds, self.newline_embeds, task_infos_embeds, self.eot_embeds,
                                        self.sh_embeds, self.assistant_embeds,self.eh_embeds, label_embeds, self.eot_embeds ], dim=0)
                
                prefix_length = (self.bos_embeds.shape[0] + self.sh_embeds.shape[0] + self.system_embeds.shape[0] + 
                                self.eh_embeds.shape[0] + prompt_embeds.shape[0] + self.eot_embeds.shape[0] +
                                self.sh_embeds.shape[0] + self.user_embeds.shape[0] + self.eh_embeds.shape[0] + 
                                sent_amr_embeds.shape[0] + task_infos_embeds.shape[0] + self.eot_embeds.shape[0] + self.pre_passage_embeds.shape[0] + self.newline_embeds.shape[0]+
                                self.sh_embeds.shape[0] + self.assistant_embeds.shape[0] + self.eh_embeds.shape[0])
            else:
                inputs_embeds = torch.cat([self.bos_embeds, self.sh_embeds, self.system_embeds,self.eh_embeds, prompt_embeds,self.eot_embeds,
                                        self.sh_embeds, self.user_embeds,self.eh_embeds, self.pre_passage_embeds, sent_amr_embeds, self.eot_embeds,
                                        self.sh_embeds, self.assistant_embeds,self.eh_embeds, label_embeds, self.eot_embeds ], dim=0) 

                prefix_length = (self.bos_embeds.shape[0] + self.sh_embeds.shape[0] + self.system_embeds.shape[0] + 
                                self.eh_embeds.shape[0] + prompt_embeds.shape[0] + self.eot_embeds.shape[0] +
                                self.sh_embeds.shape[0] + self.user_embeds.shape[0] + self.eh_embeds.shape[0] + 
                                sent_amr_embeds.shape[0] + self.eot_embeds.shape[0] + self.pre_passage_embeds.shape[0] +
                                self.sh_embeds.shape[0] + self.assistant_embeds.shape[0] + self.eh_embeds.shape[0])           

        
            # Create label_input_ids: ignore_index for prefix, actual labels for response
            label_input_ids = ([ignore_index] * prefix_length + 
                            labels.input_ids[i] + [128009])  # Add eot_id at the end

            batch_inputs_embeds.append(inputs_embeds)
            batch_attention_mask.append([1] * inputs_embeds.shape[0])
            batch_label_input_ids.append(label_input_ids)
        # print('Processed loop')

        # pad inputs_embeds
        max_length = max([x.shape[0] for x in batch_inputs_embeds])
        print(f"max seq length: {max_length}")
        # for i in range(batch_size):
        #     pad_length = max_length-batch_inputs_embeds[i].shape[0]
        #     batch_inputs_embeds[i] = torch.cat([self.pad_embeds.repeat(pad_length, 1), batch_inputs_embeds[i]])
        #     batch_attention_mask[i] = [0]*pad_length+batch_attention_mask[i]
        #     batch_label_input_ids[i] = [ignore_index] * pad_length+batch_label_input_ids[i]

        for i in range(batch_size):
            pad_length = max_length - batch_inputs_embeds[i].shape[0]
            if pad_length > 0:
                batch_inputs_embeds[i] = torch.cat([batch_inputs_embeds[i], self.pad_embeds.repeat(pad_length, 1)])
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

    def inference(self, samples, disable_amr = False, save_amr = False):

        # encode each segment (exclude label)
        # task_infos = self.tokenizer(samples["task_infos"], add_special_tokens=False)
        prompt = self.tokenizer(samples["prompt"], add_special_tokens=False)
        labels = self.tokenizer(samples["assistant"], add_special_tokens=False)
        system = self.tokenizer("system", add_special_tokens=False)
        user = self.tokenizer("user", add_special_tokens=False)
        assistant = self.tokenizer("assistant", add_special_tokens=False)
        pre_passage = self.tokenizer("\n-Passage:", add_special_tokens=False)
        newline = self.tokenizer("\n", add_special_tokens=False)
        #add new amr start and end token: 
        start_amr = self.tokenizer("<amr>", add_special_tokens=False)
        end_amr = self.tokenizer("</amr>", add_special_tokens=False)

        # get embeds for special tokens and "system"/"user"/"assistant" 
        pad_embeds = self.word_embedding(torch.tensor(self.tokenizer.pad_token_id).to(self.model.device)).unsqueeze(0) #<|finetune_right_pad_id|>: 128004
        bos_embeds = self.word_embedding(torch.tensor(self.tokenizer.bos_token_id).to(self.model.device)).unsqueeze(0) #<|begin_of_text|>: 128000

        eot_embeds = self.word_embedding(torch.tensor(128009).to(self.model.device)).unsqueeze(0) # <|eot_id|>: 128009
        sh_embeds = self.word_embedding(torch.tensor(128006).to(self.model.device)).unsqueeze(0) # <|start_header_id|>: 128006
        eh_embeds = self.word_embedding(torch.tensor(128007).to(self.model.device)).unsqueeze(0)  # <|end_header_id|>: 128007

        system_embeds = self.word_embedding(torch.tensor(system.input_ids).to(self.model.device))
        user_embeds = self.word_embedding(torch.tensor(user.input_ids).to(self.model.device))
        assistant_embeds = self.word_embedding(torch.tensor(assistant.input_ids).to(self.model.device))
        pre_passage_embeds = self.word_embedding(torch.tensor(pre_passage.input_ids).to(self.model.device))
        newline_embeds = self.word_embedding(torch.tensor(newline.input_ids).to(self.model.device))
        #emb for amr token : 
        start_amr_embeds = self.word_embedding(torch.tensor(start_amr.input_ids).to(self.model.device))
        end_amr_embeds = self.word_embedding(torch.tensor(end_amr.input_ids).to(self.model.device))

        batch_size = len(samples['index'])
        test_input_model_list = []
        batch_inputs_embeds = []
        batch_attention_mask = []
        for i in range(batch_size):
            # Get sentences for this batch item
            sentences = samples['sentence'][i]  # This is a list of sentences
            linearized_amrs =  samples['amr'][i]

            # --- DEBUG: verify sentence/AMR alignment ---
            n_sent = len(sentences) if sentences is not None else -1
            n_amr  = len(linearized_amrs) if linearized_amrs is not None else -1

            if n_sent != n_amr:
                print(
                    "\n[LLM_amr] Sentence/AMR count mismatch!",
                    f"\n  dataset       = {samples.get('dataset', ['?'])[i]}",
                    f"\n  index         = {samples.get('index', ['?'])[i]}",
                    f"\n  doc_keys      = {samples.get('doc_keys', ['?'])[i] if 'doc_keys' in samples else 'N/A'}",
                    f"\n  len(sentences)= {n_sent}",
                    f"\n  len(amrs)     = {n_amr}",
                    flush=True
                )

                # Print a small preview to avoid huge logs
                for k, s in enumerate(sentences[:min(3, n_sent)]):
                    print(f"  sentence[{k}] = {repr(s)[:200]}", flush=True)
                for k, a in enumerate(linearized_amrs[:min(3, n_amr)]):
                    print(f"  amr[{k}]      = {repr(a)[:200]}", flush=True)

                # Hard fail so you can find/fix the bad sample upstream
                raise AssertionError("Mismatch between number of sentences and AMRs in this sample")
            # --- END DEBUG ---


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
            
            # Tokennize each amr and store a list "tokenized_amr_linearized"
            amr_vars = {}
            tokenized_amr_linearized = []
            for j, amr in enumerate(linearized_amrs):
                print(amr)
                # Create variable names like sent1, sent2, etc.
                var_name = f"amr{j+1}"
                amr_tokens = self.tokenizer(amr, add_special_tokens=False)
                print(amr_tokens)
                
                amr_vars[var_name] =  amr_tokens.input_ids
                print(f"len of amr_tokens {len(amr_tokens.input_ids)}")
                tokenized_amr_linearized.append(amr_vars[var_name])
            emb_amrs = []
            for k in tokenized_amr_linearized:

                emb_amr = self.word_embedding(torch.tensor(k).to(self.model.device))
                emb_amrs.append(emb_amr)

            #Get embedding for each text segment (exclude label)

            prompt_embeds = self.word_embedding(torch.tensor(prompt.input_ids[i]).to(self.model.device))
            # if self.args.dataset != ['cnn']:
            #     task_infos_embeds = self.word_embedding(torch.tensor(task_infos.input_ids[i]).to(self.model.device))
            if samples['dataset'][i] != 'cnn': 
                task_infos = self.tokenizer(samples["task_infos"][i], add_special_tokens=False)
                task_infos_embeds = self.word_embedding(torch.tensor(task_infos.input_ids).to(self.model.device))


            #Create sentence-amr pair
            sent_amr_emb_list = []
            for idx in range(len(emb_sentences)):
                sent_amr_emb_list.append(emb_sentences[idx])
                if not disable_amr:
                    sent_amr_emb_list.append(start_amr_embeds)
                    sent_amr_emb_list.append(emb_amrs[idx])
                    sent_amr_emb_list.append(end_amr_embeds)

            sent_amr_embeds = torch.cat(sent_amr_emb_list, dim = 0)
            if samples['dataset'][i] != 'cnn': 
                inputs_embeds = torch.cat([bos_embeds, sh_embeds, system_embeds,eh_embeds, prompt_embeds,eot_embeds,
                                       sh_embeds, user_embeds,eh_embeds, pre_passage_embeds, sent_amr_embeds, newline_embeds, task_infos_embeds, eot_embeds,
                                       sh_embeds, assistant_embeds,eh_embeds ], dim=0)
            else:
                inputs_embeds = torch.cat([bos_embeds, sh_embeds, system_embeds,eh_embeds, prompt_embeds,eot_embeds,
                                       sh_embeds, user_embeds,eh_embeds, pre_passage_embeds, sent_amr_embeds, eot_embeds,
                                       sh_embeds, assistant_embeds,eh_embeds ], dim=0)
            #Test input to the model
            # Flatten tokenized_sentences 
            flat_tokenized_sentences_and_amr = []
            for m in range(len(tokenized_sentences)):
                flat_tokenized_sentences_and_amr.extend(tokenized_sentences[m])
                flat_tokenized_sentences_and_amr.extend(tokenized_amr_linearized[m])
            if samples['dataset'][i] != 'cnn':    
                input_ids = ([self.tokenizer.bos_token_id] + [128006] + system.input_ids + [128007] + prompt.input_ids[i] + [128009]
            +[128006] + user.input_ids + [128007] + pre_passage.input_ids + flat_tokenized_sentences_and_amr + newline.input_ids +task_infos.input_ids + [128009]
            + [128006] + assistant.input_ids + [128007])
            else:
                input_ids = ([self.tokenizer.bos_token_id] + [128006] + system.input_ids + [128007] + prompt.input_ids[i] + [128009]
            +[128006] + user.input_ids + [128007] + pre_passage.input_ids + flat_tokenized_sentences_and_amr + [128009]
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
                # return_dict_in_generate=True,
                eos_token_id=128009,
                do_sample=False,
                use_cache=True,
            )
        

        #debug 
        # print("len of output", len(outputs))
        # print("Input attention mask shape:", attention_mask.shape)
        # print("Generated sequence length:", outputs.shape[1])
        # print("Input embedding length:", inputs_embeds.shape[1])
        pred = self.tokenizer.batch_decode(outputs, skip_special_tokens = True)

        #check prediction
        # print(pred[0])
        
        if save_amr:
            
            result = {'Index': samples['index'],
                'Doc_keys': samples['doc_keys'],
                'Input': test_input_model_list, 
                'AMR' : ['\n'.join(i) for i in samples['amr_linearized']], 
                'Output': pred,
                'Gold': samples['assistant']}
                        # Add dataset-specific fields if available
            if 'event_id' in samples:  
                result['Event_id'] = samples['event_id']
            return result
        else:
            result= {'Index': samples['index'],
                    'Doc_keys': samples['doc_keys'] ,
                    'Input': test_input_model_list, 
                    'Output': pred,
                     'Gold': samples['assistant']}
            if 'event_id' in samples:  
                result['Event_id'] = samples['event_id']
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