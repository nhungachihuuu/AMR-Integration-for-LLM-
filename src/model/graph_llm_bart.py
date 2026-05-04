import contextlib
import torch
import torch.nn as nn
from torch.cuda.amp import autocast as autocast
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import (
    LoraConfig,
    get_peft_model,
    # get_peft_model_state_dict,
    # prepare_model_for_int8_training,
    # set_peft_model_state_dict,
)
# from src.model.amr_encoder import AMR_encoder

from transformers import BartModel, BartTokenizer


# from src.model.gnn import load_gnn_model





ignore_index = -100


class GraphLLM_BART(torch.nn.Module):

    def __init__(
        self,
        args,
    ):
        super().__init__()
        self.max_txt_len = args.max_txt_len
        self.max_new_tokens = args.max_new_tokens
        self.args = args

        print('Loading LLAMA')
        kwargs = {
            "max_memory": {0: '20GiB'},
            "device_map": "auto",
            "revision": "main",
        }

        self.tokenizer = AutoTokenizer.from_pretrained(args.llm_model_path, use_fast=False, revision=kwargs["revision"])
        self.tokenizer.pad_token_id = 0
        self.tokenizer.padding_side = 'left'



        model = AutoModelForCausalLM.from_pretrained(
            args.llm_model_path,
            torch_dtype=torch.float16,
            low_cpu_mem_usage=True,
            attn_implementation="flash_attention_2",
            **kwargs
        )
        model.config.use_cache = False   # Disable during training
        print('Right after creating model:')

        if args.llm_frozen == 'True':
            print("Freezing LLAMA!")
            for name, param in model.named_parameters():
                param.requires_grad = False
        else:
            print("Training LLAMA with LORA!")
            lora_r: int = 8
            lora_alpha: int = 16
            lora_dropout: float = 0.05
            lora_target_modules = [
                "q_proj",
                "v_proj",
            ]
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

        # Load BART model and tokenizer
        self.bart_model = BartModel.from_pretrained('facebook/bart-large').to(self.model.device)
        self.bart_tokenizer = BartTokenizer.from_pretrained('facebook/bart-large')
        # Option to freeze encoder parameters
        if args.frozen:
            for param in self.bart_model.encoder.parameters():
                param.requires_grad = False       


        # self.graph_encoder = AMR_encoder(args.AMR_model_path, args.frozen).to(self.model.device)



        self.projector = nn.Sequential(

            nn.Linear(args.gnn_out_dim, args.projector_hid_dim),
            nn.LayerNorm(args.projector_hid_dim),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(args.projector_hid_dim, args.model_emb_dim)).to(self.model.device)

        # Compression component
        self.compression_queries = nn.Parameter(torch.randn(args.commpressed_tokens, args.gnn_out_dim)).to(self.model.device)
        self.compression_attention = nn.MultiheadAttention(
            embed_dim=args.gnn_out_dim,
            num_heads=8,
            dropout=0.1,
            batch_first=True
        ).to(self.model.device)

        self.compression_norm = nn.LayerNorm(args.gnn_out_dim).to("cuda:0")
        

        self.word_embedding = self.model.model.get_input_embeddings()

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

    # def encode_graphs(self, samples):
    #     x = samples['x'].to(self.model.device)
    #     edge_index = samples['edge_index'].to(self.model.device)
    #     mapping = samples['mapping'].to(self.model.device)

    #     n_embeds, _ = self.graph_encoder(x, edge_index)
    #     inputs_embeds = self.projector(n_embeds[mapping])
    #     return inputs_embeds

    def bart_encoder(self, sentences):
        """
        Encode sentences using BART encoder
        
        Args:
            sentences (list or str): Input sentence(s) to encode
        Returns:
            torch.Tensor: Encoded sentence representations
            dict : Additional outputs including attention mask
        """
        print(f"sentences : {sentences}")
        # Tokenize input sentences
        encoded = self.bart_tokenizer(
            sentences,
            padding=True,
            truncation=True,
            max_length=512,
            return_tensors="pt"
        )
        # Move to same device as model
        input_ids = encoded['input_ids'].to(self.model.device)
        attention_mask = encoded['attention_mask'].to(self.model.device)
        print(f"input_ids : {input_ids}")
        print(f"attention_mask : {attention_mask}")
        # Get encoder outputs
        encoder_outputs = self.bart_model.encoder(
            input_ids=input_ids,
            attention_mask=attention_mask
        )
        
        # Extract last hidden states
        last_hidden_states = encoder_outputs.last_hidden_state  # [batch_size, seq_len, hidden_size]

        
        print(f"last_hidden_states : {last_hidden_states}")
    
        return last_hidden_states, attention_mask, input_ids
    
    def project_detach_and_unpad_encoder_outputs(self, last_hidden_states, attention_mask, input_ids, sentence_counts=None):
        """
        Detach encoder outputs and convert to nested lists, removing padding tokens.
        
        Args:
            last_hidden_states (torch.Tensor): Encoder outputs [batch_size, seq_len, hidden_size]
            attention_mask (torch.Tensor): Attention mask [batch_size, seq_len]
            input_ids (torch.Tensor): Input token ids [batch_size, seq_len]
        
        Returns:
            list: Nested list structure [batch_size][valid_seq_len][hidden_size]
                where padding tokens are removed for each sentence
        """

        print(f"last_hidden_states {last_hidden_states}")
        batch_size, seq_len, hidden_size = last_hidden_states.shape
        
        # Reshape to 2D for projector: [batch_size * seq_len, hidden_size]
        hidden_states_2d = last_hidden_states.view(-1, hidden_size)
        
        # Project to new space
        projected_2d = self.projector(hidden_states_2d)  # [batch_size * seq_len, projected_dim]
        
        # Reshape back to 3D: [batch_size, seq_len, projected_dim]
        projected_hidden_states = projected_2d.view(batch_size, seq_len, -1)
        print(f"projected_hidden_states {projected_hidden_states}")
        projected_hidden_states = projected_hidden_states.to(torch.float16)  
        # Process each sentence and remove padding
        flat_list = []
        for batch_idx in range(projected_hidden_states.shape[0]):
            # Get mask for current sentence (1 = real token, 0 = padding)
            print(f"batch idx {batch_idx}")
            mask = attention_mask[batch_idx]
            print(mask)
            
            # Find valid (non-padding) token positions
            valid_positions = mask == 1
            print(valid_positions)
            
            # Extract only non-padding token representations
            valid_hidden_states = projected_hidden_states[batch_idx][valid_positions]

            print(valid_hidden_states)
            
            flat_list.append(valid_hidden_states)
        
        # If sentence_counts provided, restructure into nested list
        if sentence_counts is not None:
            nested_list = []
            start_idx = 0
            for count in sentence_counts:
                doc_sentences = flat_list[start_idx:start_idx + count]
                nested_list.append(doc_sentences)
                start_idx += count
            print(nested_list)
            return nested_list
        else:
            return flat_list
        

    def compress_amr_attention(self, amr_output, attention_mask):
        """
        Compress AMR encoder output from (batch_size, seq_len, hidden_dim) 
        to (batch_size, 5, hidden_dim) using cross-attention.
        
        Args:
            amr_output: (batch_size, seq_len, hidden_dim) - AMR encoder output
            attention_mask: (batch_size, seq_len) - 1 for valid tokens, 0 for padding
            
        Returns:
            compressed: (batch_size, 5, hidden_dim) - Compressed representation
            attention_weights: (batch_size, 5, seq_len) - Attention weights for interpretability
        """
        batch_size = amr_output.size(0)
        
        # Expand learnable queries for the batch
        # (5, hidden_dim) -> (batch_size, 5, hidden_dim)
        queries = self.compression_queries.unsqueeze(0).expand(batch_size, -1, -1)
        
        # Create attention mask for MultiheadAttention
        # MultiheadAttention expects True for positions to mask out
        key_padding_mask = (attention_mask == 0)  # True for padding positions
        
        # Apply cross-attention: queries attend to AMR encoder outputs
        compressed,_ = self.compression_attention(
            query=queries.to("cuda:0"),           # (batch_size, n compressed tokens, hidden_dim)
            key=amr_output.to("cuda:0"),         # (batch_size, seq_len, hidden_dim)  
            value=amr_output.to("cuda:0"),       # (batch_size, seq_len, hidden_dim)
            key_padding_mask=key_padding_mask.to("cuda:0"),  # (batch_size, seq_len)
            need_weights=False
        )
        
        # Optional: Apply layer norm
        compressed = self.compression_norm(compressed)
        
        return compressed, _

    def encode_sent_bart(self,sentences, sentence_counts):

        try: 
            sent_emb,attention_mask, sent_input_ids = self.bart_encoder(sentences)
        except Exception as e:
            print(f"cant encode graph due to {e}")
            raise
            
        nested_list = self.project_detach_and_unpad_encoder_outputs(sent_emb,attention_mask, sent_input_ids,sentence_counts=sentence_counts)
            
        return nested_list        

    def forward(self, samples):
        print(f"Beginning of model forward - Memory: {torch.cuda.memory_allocated()/1e9:.2f}GB")

        # encode each segment 
        task_infos = self.tokenizer(samples["task_infos"], add_special_tokens=False)
        prompt = self.tokenizer(samples["prompt"], add_special_tokens=False)
        labels = self.tokenizer(samples["assistant"], add_special_tokens=False)
        system = self.tokenizer("system", add_special_tokens=False)
        user = self.tokenizer("user", add_special_tokens=False)
        assistant = self.tokenizer("assistant", add_special_tokens=False)
        pre_passage = self.tokenizer("\n-Passage:", add_special_tokens=False)
        newline = self.tokenizer("\n", add_special_tokens=False)

        #add new amr start and end token: 
        start_amr = self.tokenizer("<text>", add_special_tokens=False)
        end_amr = self.tokenizer("</text>", add_special_tokens=False)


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



        # Flatten sentences and track structure
        flat_sentences = []
        sentence_counts = []
        for batch_sentences in samples['sentence']:
            flat_sentences.extend(batch_sentences)
            sentence_counts.append(len(batch_sentences))

        
        graph_embeds = self.encode_sent_bart(flat_sentences, sentence_counts=sentence_counts)

        

        batch_size = len(samples['index'])
        batch_inputs_embeds = []
        batch_attention_mask = []
        batch_label_input_ids = []
        for i in range(batch_size):
            # Get sentences for this batch item
            sentences = samples['sentence'][i]  # This is a list of sentences
            this_graph_embeds = graph_embeds[i]
            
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

        
            prompt_embeds = self.word_embedding(torch.tensor(prompt.input_ids[i]).to(self.model.device))
            task_infos_embeds = self.word_embedding(torch.tensor(task_infos.input_ids[i]).to(self.model.device))
            label_embeds = self.word_embedding(torch.tensor(labels.input_ids[i]).to(self.model.device))


            #assemble sentence list and amr list 
            sent_amr_emb_list = []
            for idx in range(len(emb_sentences)):
                sent_amr_emb_list.append(emb_sentences[idx])
                sent_amr_emb_list.append(start_amr_embeds)

                sent_amr_emb_list.append(this_graph_embeds[idx])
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
            
            inputs_embeds = torch.cat([bos_embeds, sh_embeds, system_embeds,eh_embeds, prompt_embeds,eot_embeds,
                                       sh_embeds, user_embeds,eh_embeds, pre_passage_embeds, sent_amr_embeds, newline_embeds, task_infos_embeds, eot_embeds,
                                       sh_embeds, assistant_embeds,eh_embeds, label_embeds, eot_embeds ], dim=0)
            
            # print(f"Final inputs_embeds shape: {inputs_embeds.shape}")
            # Calculate labels for loss computation
            # Everything before the assistant response should be ignored
            prefix_length = (bos_embeds.shape[0] + sh_embeds.shape[0] + system_embeds.shape[0] + 
                            eh_embeds.shape[0] + prompt_embeds.shape[0] + eot_embeds.shape[0] +
                            sh_embeds.shape[0] + user_embeds.shape[0] + eh_embeds.shape[0] + 
                            sent_amr_embeds.shape[0] + task_infos_embeds.shape[0] + eot_embeds.shape[0] + pre_passage_embeds.shape[0] + newline_embeds.shape[0]+
                            sh_embeds.shape[0] + assistant_embeds.shape[0] + eh_embeds.shape[0])
        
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
        # print('Processed loop')

        # pad inputs_embeds
        max_length = max([x.shape[0] for x in batch_inputs_embeds])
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
        print(f"After model forward - Memory: {torch.cuda.memory_allocated()/1e9:.2f}GB")

        return outputs.loss

    def inference(self, samples, disable_amr = False, save_amr = False):

        # encode each segment (exclude label)
        task_infos = self.tokenizer(samples["task_infos"], add_special_tokens=False)
        prompt = self.tokenizer(samples["prompt"], add_special_tokens=False)
        labels = self.tokenizer(samples["assistant"], add_special_tokens=False)
        system = self.tokenizer("system", add_special_tokens=False)
        user = self.tokenizer("user", add_special_tokens=False)
        assistant = self.tokenizer("assistant", add_special_tokens=False)
        pre_passage = self.tokenizer("\n-Passage:", add_special_tokens=False)
        newline = self.tokenizer("\n", add_special_tokens=False)
        #add new amr start and end token: 
        start_amr = self.tokenizer("<text>", add_special_tokens=False)
        end_amr = self.tokenizer("</text>", add_special_tokens=False)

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

        # Flatten sentences and track structure
        flat_sentences = []
        sentence_counts = []
        for batch_sentences in samples['sentence']:
            flat_sentences.extend(batch_sentences)
            sentence_counts.append(len(batch_sentences))

        
        graph_embeds = self.encode_sent_bart(flat_sentences, sentence_counts=sentence_counts)

        for i in range(batch_size):
            # Get sentences for this batch item
            sentences = samples['sentence'][i]  # This is a list of sentences
            this_graph_embeds = graph_embeds[i]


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
            


            #Get embedding for each text segment (exclude label)

            prompt_embeds = self.word_embedding(torch.tensor(prompt.input_ids[i]).to(self.model.device))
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
                if not disable_amr:
                    sent_amr_emb_list.append(start_amr_embeds)
                    sent_amr_emb_list.append(this_graph_embeds[idx])
                    sent_amr_emb_list.append(end_amr_embeds)

            sent_amr_embeds = torch.cat(sent_amr_emb_list, dim = 0)
            
            inputs_embeds = torch.cat([bos_embeds, sh_embeds, system_embeds,eh_embeds, prompt_embeds,eot_embeds,
                                       sh_embeds, user_embeds,eh_embeds, pre_passage_embeds, sent_amr_embeds, newline_embeds, task_infos_embeds, eot_embeds,
                                       sh_embeds, assistant_embeds,eh_embeds ], dim=0)
            #Test input to the model
            # Flatten tokenized_sentences 
            flat_tokenized_sentences = []
            for sentence_tokens in tokenized_sentences:
                flat_tokenized_sentences.extend(sentence_tokens)
            input_ids = ([self.tokenizer.bos_token_id] + [128006] + system.input_ids + [128007] + prompt.input_ids[i] + [128009]
            +[128006] + user.input_ids + [128007] + pre_passage.input_ids + flat_tokenized_sentences + newline.input_ids +task_infos.input_ids[i] + [128009]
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