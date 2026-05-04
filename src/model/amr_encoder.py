import logging, os
import numpy as np
import torch
import torch.nn as nn
from src.AMRBART.AMRBartTokenizer import AMRBartTokenizer, AMRRobertaTokenizer
from transformers import BartForConditionalGeneration, AutoConfig, AutoModel


class AMR_encoder(nn.Module):
    def __init__(self, AMR_model_path, frozen):
        super().__init__()
        self.AMR_model_path = AMR_model_path
        self.AMR_model = AMRBart(self.AMR_model_path)
        if frozen:        
            """Freeze all parameters in the AMR model"""
            for param in self.AMR_model.parameters():
                param.requires_grad = False

    def get_AMR_embedding(self, AMR_string, return_tokenizer):
        return self.AMR_model.get_encoder_output(AMR_string, return_tokenizer)

    def forward(self, batch, return_tokenizer=False):
        if return_tokenizer:
            AMR_embedding, attention_mask, input_ids, tokenizer = self.get_AMR_embedding(batch, return_tokenizer)
            return AMR_embedding, attention_mask, input_ids, tokenizer
        else:
            AMR_embedding, attention_mask = self.get_AMR_embedding(batch, return_tokenizer)
            return AMR_embedding, attention_mask



class AMRBart(nn.Module):
    def __init__(self, AMR_model_path):
        super().__init__()
        self.AMR_model_path = AMR_model_path
        self.model_config = AutoConfig.from_pretrained(self.AMR_model_path)
        self.tokenizer = AMRBartTokenizer.from_pretrained(self.AMR_model_path)
        # self.model = BartForConditionalGeneration.from_pretrained(self.AMR_model_path).cuda()
        self.model = BartForConditionalGeneration.from_pretrained(self.AMR_model_path)
        self.max_graph_len = 512
        self.model.resize_token_embeddings(len(self.tokenizer))
        self.model = self.model.model.encoder

    def get_encoder_output(self, stripped_graphs, return_tokenizer):
        input_text = ['%s' % graph for graph in stripped_graphs]

        input_encodings = [
            [self.tokenizer.bos_token_id, self.tokenizer.mask_token_id, self.tokenizer.eos_token_id] + 
            [self.tokenizer.amr_bos_token_id] + self.tokenizer.tokenize_amr(itm.split())[:self.max_graph_len -5] + 
            [self.tokenizer.amr_eos_token_id] for itm in input_text]
        
        # padding
        max_batch_length = max(len(x) for x in input_encodings)
        attention_mask = [[1]*len(x) + [0]*(max_batch_length - len(x)) for x in input_encodings]
        input_ids = [x + [self.tokenizer.pad_token_id]*(max_batch_length - len(x)) for x in input_encodings]
        
        # truncation
        if max_batch_length > self.max_graph_len:
            input_ids = [x[:self.max_graph_len] for x in input_ids]
            attention_mask = [x[:self.max_graph_len] for x in attention_mask]
            print("overlength")

        # Convert to tensors
        input_ids = torch.LongTensor(input_ids).cuda()
        attention_mask = torch.LongTensor(attention_mask).cuda()
        # Get encoder outputs [batch_size, max_graph_length, 1024]
        
        
        encoder_output = self.model(input_ids=input_ids, attention_mask=attention_mask)

        if return_tokenizer:
            return encoder_output['last_hidden_state'], attention_mask, input_ids, self.tokenizer

        else:
            return encoder_output['last_hidden_state'], attention_mask




