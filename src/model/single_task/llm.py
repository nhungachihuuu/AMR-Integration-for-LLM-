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
import math


ignore_index = -100


class LLM_single(torch.nn.Module):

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

        model.gradient_checkpointing_enable()
        model.enable_input_require_grads()
        self.model = model
        print('Finish loading LLAMA!')

        self.word_embedding = self.model.model.get_input_embeddings()

        self.args = args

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

        prompt = self.tokenizer(samples["prompt"], add_special_tokens=False)
        labels = self.tokenizer(samples["assistant"], add_special_tokens=False)
        user_mes = self.tokenizer(samples["user"], add_special_tokens=False)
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
            user_emb = self.word_embedding(torch.tensor(user_mes.input_ids[i]).to(self.model.device))
            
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
        user_mes = self.tokenizer(samples["user"], add_special_tokens=False)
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
            user_emb = self.word_embedding(torch.tensor(user_mes.input_ids[i]).to(self.model.device))
            
            prompt_embeds = self.word_embedding(torch.tensor(prompt.input_ids[i]).to(self.model.device))
 
            # label_embeds = self.word_embedding(torch.tensor(labels.input_ids[i]).to(self.model.device))
            
            input_ids = ([self.tokenizer.bos_token_id] + [128006] + system.input_ids + [128007] + prompt.input_ids[i] + [128009]
                +[128006] + user.input_ids + [128007] +  user_mes.input_ids[i] + [128009]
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


    def get_perplexity(self, samples,prompt_type_ppl):  
        # amr_prompt = "You will be given a sentence and its Abstract Meaning Representation (AMR). The AMR captures the semantic structure of the sentence, including entities, events, and their relationships. Describe, in plain English, all semantic relationships between entities in the sentence."
        amr_prompt = """Task: Deconstruct the following sentence into its underlying logical structure. Describe the meaning by identifying core events, the entities involved, and how they relate to one another. You may use the provided AMR (Abstract Meaning Representation) as a supplement to guide you through generation.
Example Transformation:

    Input Sentence: "The NBA season of 1975 -- 76 was the 30th season of the National Basketball Association ." 
    
    Input AMR: "(s / season~2\n    :ord (o / ordinal-entity~10\n        :value 30~9)\n    :poss (l / league~13\n        :name (n / name~13\n            :op1 \"National\"~13\n            :op2 \"Basketball\"~14\n            :op3 \"Association\"~15))\n    :time (d3 / date-interval~4\n        :op1 (d / date-entity~4\n            :year 1975~4)\n        :op2 (d2 / date-entity~6\n            :year 76~6)))"

    Output: This refers to a season of the National Basketball Association. It was the 30th season of the league. The season took place during the 1975-76 time period."""

        # amr_prompt = """Task: Describe the underlying semantic relationships of the given sentence by identifying core events, the entities involved, and how they relate to one another. You may use the provided AMR (Abstract Meaning Representation) as a supplement to guide you through generation.

        #   **Important** : Be generative — break the meaning down into several short, simple sentences, each expressing a main relationship in the given sentence. A good output says more than the original sentence, not less. Avoid paraphrasing the sentence as a whole.
        
        # Example Transformation:

        #     Input Sentence: "The NBA season of 1975 -- 76 was the 30th season of the National Basketball Association ." 
            
        #     Input AMR: "(s / season~2\n    :ord (o / ordinal-entity~10\n        :value 30~9)\n    :poss (l / league~13\n        :name (n / name~13\n            :op1 \"National\"~13\n            :op2 \"Basketball\"~14\n            :op3 \"Association\"~15))\n    :time (d3 / date-interval~4\n        :op1 (d / date-entity~4\n            :year 1975~4)\n        :op2 (d2 / date-entity~6\n            :year 76~6)))"

        #     Output: This refers to a season of the National Basketball Association. It was the 30th season of the league. The season took place during the 1975-76 time period."""


        amr_only_prompt = """Task: Given the Abstract Meaning Representation (AMR), describe its meaning by identifying core events, the entities involved, and how they relate to one another.
Example Transformation:
    
    Input AMR: "(s / season~2\n    :ord (o / ordinal-entity~10\n        :value 30~9)\n    :poss (l / league~13\n        :name (n / name~13\n            :op1 \"National\"~13\n            :op2 \"Basketball\"~14\n            :op3 \"Association\"~15))\n    :time (d3 / date-interval~4\n        :op1 (d / date-entity~4\n            :year 1975~4)\n        :op2 (d2 / date-entity~6\n            :year 76~6)))"

    Output: This refers to a season of the National Basketball Association. It was the 30th season of the league. The season took place during the 1975-76 time period."""


        text_prompt = """Task: Deconstruct the following sentence into its underlying logical structure. Describe the meaning by identifying core events, the entities involved, and how they relate to one another.
Example Transformation:

    Input Sentence: "The NBA season of 1975 -- 76 was the 30th season of the National Basketball Association ." 

    Output: This refers to a season of the National Basketball Association. It was the 30th season of the league. The season took place during the 1975-76 time period."""
        

        amr_node_prompt = """Task: Deconstruct the following sentence into its underlying logical structure. Describe the meaning by identifying core events, the entities involved, and how they relate to one another. You may use the supplement provided if you find it helpful.
Example Transformation:

    Input Sentence: "The NBA season of 1975 -- 76 was the 30th season of the National Basketball Association ." 

    Supplement: season, ordinal-entity, 30, league, name, "National", "Basketball", "Association", date-interval, date-entity, 1975, date-entity, 76

    Output: This refers to a season of the National Basketball Association. It was the 30th season of the league. The season took place during the 1975-76 time period."""
        if prompt_type_ppl=="text":
            prompt_text = text_prompt
            prompt = self.tokenizer(prompt_text, add_special_tokens=False)
            user_mes_text = [f"Sentence: {x}" for x in samples["sentence1"]]
            user_mes = self.tokenizer(user_mes_text, add_special_tokens=False)
        elif prompt_type_ppl=="amr":
            prompt_text = amr_prompt
            prompt = self.tokenizer(prompt_text, add_special_tokens=False)
            user_mes_text = [f"Sentence: {x}\nAMR: {y}" for x,y in zip(samples["sentence1"],samples['sentence1_amr'])]
            user_mes = self.tokenizer(user_mes_text, add_special_tokens=False)

        elif prompt_type_ppl=="amr_only":
            prompt_text = amr_only_prompt
            prompt = self.tokenizer(prompt_text, add_special_tokens=False)
            user_mes_text = [f"AMR: {y}" for x,y in zip(samples["sentence1"],samples['sentence1_amr'])]
            user_mes = self.tokenizer(user_mes_text, add_special_tokens=False)
        elif prompt_type_ppl=="amr_scramble":
            prompt_text = amr_prompt
            prompt = self.tokenizer(prompt_text, add_special_tokens=False)
            user_mes_text = [f"Sentence: {x}\nAMR: {y}" for x,y in zip(samples["sentence1"],samples['sentence1_amr_scramble'])]
            user_mes = self.tokenizer(user_mes_text, add_special_tokens=False)

        elif prompt_type_ppl=="amr_only_scramble":
            prompt_text = amr_only_prompt
            prompt = self.tokenizer(prompt_text, add_special_tokens=False)
            user_mes_text = [f"AMR: {y}" for x,y in zip(samples["sentence1"],samples['sentence1_amr_scramble'])]
            user_mes = self.tokenizer(user_mes_text, add_special_tokens=False)


        elif prompt_type_ppl=="amr_scramble_edge":
            prompt_text = amr_prompt
            prompt = self.tokenizer(prompt_text, add_special_tokens=False)
            user_mes_text = [f"Sentence: {x}\nAMR: {y}" for x,y in zip(samples["sentence1"],samples['sentence1_amr_scramble_edge'])]
            user_mes = self.tokenizer(user_mes_text, add_special_tokens=False)

        elif prompt_type_ppl=="amr_node_list":
            prompt_text = amr_node_prompt
            prompt = self.tokenizer(prompt_text, add_special_tokens=False)
            user_mes_text = [f"Sentence: {x}\nAMR: {y}" for x,y in zip(samples["sentence1"],samples['sentence1_amr_node_list'])]
            user_mes = self.tokenizer(user_mes_text, add_special_tokens=False)
        elif prompt_type_ppl=="amr_random":
            prompt_text = amr_prompt
            prompt = self.tokenizer(prompt_text, add_special_tokens=False)
            user_mes_text = [f"Sentence: {x}\nAMR: {y}" for x,y in zip(samples["sentence1"],samples['pseudo_amr'])]
            user_mes = self.tokenizer(user_mes_text, add_special_tokens=False)


        #need to fix this 
        labels = self.tokenizer(samples["nld"], add_special_tokens=False)
        #need to fix this 


        
        system = self.tokenizer("system", add_special_tokens=False)
        user = self.tokenizer("user", add_special_tokens=False)
        assistant = self.tokenizer("assistant", add_special_tokens=False)
        # pre_passage = self.tokenizer("\n-Passage:", add_special_tokens=False)
        newline = self.tokenizer("\n\n", add_special_tokens=False)

        # get embeds for special tokens and "system"/"user"/"assistant" 
        pad_embeds = self.word_embedding(torch.tensor(self.tokenizer.pad_token_id).to(self.model.device)).unsqueeze(0) #<|finetune_right_pad_id|>: 128004
        bos_embeds = self.word_embedding(torch.tensor(self.tokenizer.bos_token_id).to(self.model.device)).unsqueeze(0) #<|begin_of_text|>: 128000

        eot_embeds = self.word_embedding(torch.tensor(128009).to(self.model.device)).unsqueeze(0) 
        sh_embeds = self.word_embedding(torch.tensor(128006).to(self.model.device)).unsqueeze(0) # <|start_header_id|>: 128006
        eh_embeds = self.word_embedding(torch.tensor(128007).to(self.model.device)).unsqueeze(0)  # <|end_header_id|>: 128007

        system_embeds = self.word_embedding(torch.tensor(system.input_ids).to(self.model.device))
        user_embeds = self.word_embedding(torch.tensor(user.input_ids).to(self.model.device))
        assistant_embeds = self.word_embedding(torch.tensor(assistant.input_ids).to(self.model.device))
        # pre_passage_embeds = self.word_embedding(torch.tensor(pre_passage.input_ids).to(self.model.device))
        newline_embeds = self.word_embedding(torch.tensor(newline.input_ids).to(self.model.device))
        


        

        batch_size = len(samples['idx'])
        batch_inputs_embeds = []
        batch_attention_mask = []
        batch_label_input_ids = []
        for i in range(batch_size):
            user_emb = self.word_embedding(torch.tensor(user_mes.input_ids[i]).to(self.model.device))
            
            prompt_embeds = self.word_embedding(torch.tensor(prompt.input_ids).to(self.model.device))
 
            label_embeds = self.word_embedding(torch.tensor(labels.input_ids[i]).to(self.model.device))

            
            inputs_embeds = torch.cat([bos_embeds, 
            sh_embeds, system_embeds,eh_embeds, 
            newline_embeds, 
            prompt_embeds,eot_embeds,
                                        sh_embeds, user_embeds,eh_embeds,
                                        newline_embeds, 
                                        user_emb, eot_embeds,
                                        sh_embeds, assistant_embeds,eh_embeds, 
                                        newline_embeds,
                                        label_embeds, 
                                        # eot_embeds,
                                        ], dim=0)
            

            prefix_length = (bos_embeds.shape[0] + 0
            + sh_embeds.shape[0] + system_embeds.shape[0] + eh_embeds.shape[0] 
            +newline_embeds.shape[0] 
            + prompt_embeds.shape[0] + eot_embeds.shape[0] +
                            sh_embeds.shape[0] + user_embeds.shape[0] + eh_embeds.shape[0] 
                            +newline_embeds.shape[0]  
                            + user_emb.shape[0] + eot_embeds.shape[0] 
                            + sh_embeds.shape[0] + assistant_embeds.shape[0] + eh_embeds.shape[0] 
                            +newline_embeds.shape[0]
                            )

        
            # Create label_input_ids: ignore_index for prefix, actual labels for response
            label_input_ids = ([ignore_index] * prefix_length + 
                            labels.input_ids[i] 
                            # + [128009]
                            )  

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
        return perplexity, prompt_text, user_mes_text[0], samples["nld"][0]