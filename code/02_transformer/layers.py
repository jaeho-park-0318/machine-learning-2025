import torch
import torch.nn as nn
from torch.nn import functional as F
import math

class PositionalEncoding(nn.Module):
    """
    시퀀스 내 토큰들의 position 정보를 인코딩합니다. 이 레이어는 단순히 sine과 cosine 함수로 정의되므로
    학습 가능한 파라미터를 가지지 않습니다.
    """
    def __init__(self, embed_dim, dropout=0.1, max_len=5000):
        """
        PositionalEncoding 레이어를 초기화합니다.

        Inputs:
         - embed_dim: the size of the embed dimension
         - dropout: the dropout value
         - max_len: the maximum possible length of the incoming sequence
        """
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)
        assert embed_dim % 2 == 0
        # batch dimension(차원)이 1인 배열을 생성합니다
        # (이 값은 batch의 모든 example sample에 대해 broadcast 됩니다).
        # across all examples in the batch).
        pe = torch.zeros(1, max_len, embed_dim)

        ############################################################################
        # TODO: Transformer.ipynb에서 설명한 방식대로 positional encoding 배열을 구성합니다.  
        # 이 함수의 목표는 `pe`의 각 행(row)이 sine과 cosine이 번갈아 나타나도록 하고,  
        # 지수부(exponent)의 index (i, j)가 0, 0, 2, 2, 4, 4, … 이런 식으로 embed_dim까지 증가하도록 만드는 것입니다.
        # (ipynb 노트북에서 제시된 공식을 참고하세요).
        # 참고로 정답 구현은 5줄 이내로 끝낼 수 있습니다.
        ############################################################################
        position = torch.arange(0, max_len).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, embed_dim, 2) * (-math.log(10000.0) / embed_dim)
        )
        pe[0, :, 0::2] = torch.sin(position * div_term)
        pe[0, :, 1::2] = torch.cos(position * div_term)
        ############################################################################
        #                             END OF YOUR CODE                             #
        ############################################################################

        # Make sure the positional encodings will be saved with the model
        # parameters (mostly for completeness).
        self.register_buffer('pe', pe)

    def forward(self, x):
        """
        입력 시퀀스에 대해 elemnt-wise로 positional embeddings를 더합니다.

        Inputs:
         - x: the sequence fed to the positional encoder model, of shape
              (N, S, D), where N is the batch size, S is the sequence length and
              D is embed dim
        Returns:
         - output: the input sequence + positional encodings, of shape (N, S, D)
        """
        N, S, D = x.shape
        output = torch.empty((N, S, D))

        ############################################################################
        # TODO: positional encoding 배열에서 적절한 위치를 인덱싱하여 입력 시퀀스에 해당 positional encoding을 더합니다.  
        # 그 후 dropout을 적용합니다.
        ############################################################################
        output = x + self.pe[:, :S, :]
        output = self.dropout(output)        
        ############################################################################
        #                             END OF YOUR CODE                             #
        ############################################################################
        return output


class MultiHeadAttention(nn.Module):
    """
    시퀀스에 대한 masked attention의 단순화된 버전을 구현하는 모델 레이어입니다.

    Usage:
      attn = MultiHeadAttention(embed_dim, num_heads=2)

      # self-attention
      data = torch.randn(batch_size, sequence_length, embed_dim)
      self_attn_output = attn(query=data, key=data, value=data)

      # cross-attention
      other_data = torch.randn(batch_size, sequence_length, embed_dim)
      attn_output = attn(query=data, key=other_data, value=other_data)
    """

    def __init__(self, embed_dim, num_heads, dropout=0.1):
        """
        MultiHeadAttention 레이어를 초기화합니다.

        Inputs:
         - embed_dim: Dimension of the token embedding
         - num_heads: Number of attention heads
         - dropout: Dropout probability
        """
        super().__init__()
        assert embed_dim % num_heads == 0

        self.key = nn.Linear(embed_dim, embed_dim)
        self.query = nn.Linear(embed_dim, embed_dim)
        self.value = nn.Linear(embed_dim, embed_dim)
        self.proj = nn.Linear(embed_dim, embed_dim)
        
        self.attn_drop = nn.Dropout(dropout)

        self.n_head = num_heads
        self.emd_dim = embed_dim
        self.head_dim = self.emd_dim // self.n_head

    def forward(self, query, key, value, attn_mask=None):
        """
        주어진 데이터에 대해 masked attention 출력을 계산하며,
        모든 attention head를 병렬로 계산합니다 (for loop로 구현하는게 아닙니다).

        아래의 shape에서 N은 batch size, S는 입력 시퀀스 길이,
        T는 타겟 시퀀스 길이, E는 임베딩 차원을 의미합니다.

        Inputs:
        - query: Input data to be used as the query, of shape (N, S, E)
        - key: Input data to be used as the key, of shape (N, T, E)
        - value: Input data to be used as the value, of shape (N, T, E)
        - attn_mask: Array of shape (S, T) where mask[i,j] == 0 indicates token
          i in the source should not influence token j in the target.

        Returns:
        - output: Tensor of shape (N, S, E) giving the weighted combination of
          data in value according to the attention weights calculated using key
          and query.
        """
        N, S, E = query.shape
        N, T, E = value.shape
   
#        output = torch.empty((N, S, E))

        ############################################################################
        # TODO: Transformer.ipynb에 제시된 식을 사용하여 multi-headed attention을 구현하세요.                                                                      
        # 힌트:
        #  1) (N, T, E) 형태의 텐서를 (N, T, H, E/H) 형태로 나누어야 합니다. (self.head_dim이 E/H와 동일합니다.)
        #     여기서 H는 head의 개수입니다.                                         
        #  2) torch.matmul 함수는 batched matrix multiply를 수행할 수 있습니다.      
        #     예를 들어, (N, H, T, E/H)와 (N, H, E/H, T)를 곱하면                   
        #     (N, H, T, T) 형태의 텐서를 얻을 수 있습니다.                                
        #  3) attn_mask를 적용할 때는, 어떤 score 값을 어떻게 수정해야              
        #     특정 value가 output에 영향을 주지 못하도록 할지 생각해 보세요.       
        #     특히 PyTorch의 masked_fill 함수가 유용할 수 있습니다.                  
        ############################################################################
        # 1) Linear projections
        Q = self.query(query)
        K = self.key(key)
        V = self.value(value)

        H = self.n_head
        d = self.head_dim

        # 2) Split to heads
        Q = Q.view(N, S, H, d).transpose(1, 2)
        K = K.view(N, T, H, d).transpose(1, 2)
        V = V.view(N, T, H, d).transpose(1, 2)

        # 3) Scaled dot-product scores
        scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(d)

        # 4) Apply mask
        if attn_mask is not None:
            # attn_mask: (S, T) where 0인 곳이 "막아야 할 위치"
            # scores: (N, H, S, T)
            # -> mask == 0 인 곳을 -inf로 채운다
            mask = (attn_mask == 0).unsqueeze(0).unsqueeze(0)  # (1,1,S,T)
            scores = scores.masked_fill(mask, float('-inf'))

        # 5) Softmax → dropout
        attn = F.softmax(scores, dim=-1)
        attn = self.attn_drop(attn)

        # 6) Weighted sum
        output = torch.matmul(attn, V)

        # 7) Reconstruct heads
        output = output.transpose(1, 2).contiguous().view(N, S, E)
        output = self.proj(output)
        
        ############################################################################
        #                             END OF YOUR CODE                             #
        ############################################################################
        return output


class FeedForwardNetwork(nn.Module):
    def __init__(self, embed_dim, ffn_dim, dropout=0.1):
        """
        Dropout과 GELU 활성화 함수를 포함한 2-레이어 피드포워드 네트워크.

        Inputs:
         - embed_dim: Dimension of input and output embeddings
         - ffn_dim: Hidden dimension in the feedforward network
         - dropout: Dropout probability
        """
        super().__init__()
        self.fc1 = nn.Linear(embed_dim, ffn_dim)
        self.gelu = nn.GELU()
        self.dropout = nn.Dropout(dropout)
        self.fc2 = nn.Linear(ffn_dim, embed_dim)

    def forward(self, x):
        """
        레이어 forward 패스.

        Inputs:
        - x: Input tensor of shape (N, T, D)

        Returns:
        - out: Output tensor of the same shape as input
        """
        out = torch.empty_like(x)

        out = self.fc1(x)
        out = self.gelu(out)
        out = self.dropout(out)
        out = self.fc2(out)

        return out


class TransformerDecoderLayer(nn.Module):
    """
    Transformer 디코더의 단일 레이어로, TransformerDecoder와 함께 사용됩니다.
    """
    def __init__(self, input_dim, num_heads, dim_feedforward=2048, dropout=0.1):
        """
        TransformerDecoderLayer 인스턴스를 생성합니다.
        Inputs:
         - input_dim: Number of expected features in the input.
         - num_heads: Number of attention heads
         - dim_feedforward: Dimension of the feedforward network model.
         - dropout: The dropout value.
        """
        super().__init__()
        self.self_attn = MultiHeadAttention(input_dim, num_heads, dropout)
        self.cross_attn = MultiHeadAttention(input_dim, num_heads, dropout)
        self.ffn = FeedForwardNetwork(input_dim, dim_feedforward, dropout)

        self.norm_self = nn.LayerNorm(input_dim)
        self.norm_cross = nn.LayerNorm(input_dim)
        self.norm_ffn = nn.LayerNorm(input_dim)

        self.dropout_self = nn.Dropout(dropout)
        self.dropout_cross = nn.Dropout(dropout)
        self.dropout_ffn = nn.Dropout(dropout)


    def forward(self, tgt, memory, tgt_mask=None):
        """
        Transformer 디코더 레이어를 통해 입력(및 마스크)을 전달합니다.

        Inputs:
        - tgt: the sequence to the decoder layer, of shape (N, T, D)
        - memory: the sequence from the last layer of the encoder, of shape (N, S, D)
        - tgt_mask: the parts of the target sequence to mask, of shape (T, T)

        Returns:
        - out: the Transformer features, of shape (N, T, W)
        """
        shortcut = tgt
        tgt = self.self_attn(query=tgt, key=tgt, value=tgt, attn_mask=tgt_mask)
        tgt = self.dropout_self(tgt)
        tgt = tgt + shortcut
        tgt = self.norm_self(tgt)

        ############################################################################
        # TODO: 남은 두 모듈을 구현하여 "디코더" Transformer 레이어를 완성합니다.
        # (인코더 레이어가 아닌 디코더 레이어를 구현하는 것이니 주의하세요)
        # 구현할 모듈:
        # (1) encoder output을 memory로 사용하는 cross-attention 모듈(블록)
        # (2) feedforward 모듈.
        # 각 블록은 바로 위에서 구현한 self-attention과 동일한 구조를 따라야 합니다.
        ############################################################################
        # (1) Cross-attention: query=tgt, key=memory, value=memory
        shortcut = tgt
        tgt2 = self.cross_attn(query=tgt, key=memory, value=memory)
        tgt2 = self.dropout_cross(tgt2)
        tgt = tgt + tgt2
        tgt = self.norm_cross(tgt)
        # (2) Feed-forward network
        shortcut = tgt
        tgt2 = self.ffn(tgt)
        tgt2 = self.dropout_ffn(tgt2)
        tgt = tgt + tgt2
        tgt = self.norm_ffn(tgt)
        ############################################################################
        #                             END OF YOUR CODE                             #
        ############################################################################

        return tgt


class TransformerEncoderLayer(nn.Module):
    """
    A single layer of a Transformer encoder, to be used with TransformerEncoder.
    """
    def __init__(self, input_dim, num_heads, dim_feedforward=2048, dropout=0.1):
        """
        Construct a TransformerEncoderLayer instance.

        Inputs:
         - input_dim: Number of expected features in the input.
         - num_heads: Number of attention heads.
         - dim_feedforward: Dimension of the feedforward network model.
         - dropout: The dropout value.
        """
        super().__init__()
        self.self_attn = MultiHeadAttention(input_dim, num_heads, dropout)
        self.ffn = FeedForwardNetwork(input_dim, dim_feedforward, dropout)

        self.norm_self = nn.LayerNorm(input_dim)
        self.norm_ffn = nn.LayerNorm(input_dim)

        self.dropout_self = nn.Dropout(dropout)
        self.dropout_ffn = nn.Dropout(dropout)

    def forward(self, src, src_mask=None):
        """
        Pass the inputs (and mask) through the encoder layer.

        Inputs:
        - src: the sequence to the encoder layer, of shape (N, S, D)
        - src_mask: the parts of the source sequence to mask, of shape (S, S)

        Returns:
        - out: the Transformer features, of shape (N, S, D)
        """
        ############################################################################
        # TODO: "인코더" Transformer 레이어를 완성합니다.
        # (디코더 레이어가 아닌 인코더 레이어를 구현하는 것이니 주의하세요)
        # 구현할 모듈:
        # (1) self-attention 모듈(블록)
        # (2) feedforward 모듈.
        # 디코더 레이어에서 구현한 것과 매우 유사하게 구현할 수 있습니다.
        ############################################################################
        # (1) Self-attention
        shortcut = src
        src2 = self.self_attn(query=src, key=src, value=src, attn_mask=src_mask)
        src2 = self.dropout_self(src2)
        src = src + src2
        src = self.norm_self(src)
        # (2) Feed-forward
        shortcut = src
        src2 = self.ffn(src)
        src2 = self.dropout_ffn(src2)
        src = src + src2
        src = self.norm_ffn(src)
        ############################################################################
        #                             END OF YOUR CODE                             #
        ############################################################################
        return src
