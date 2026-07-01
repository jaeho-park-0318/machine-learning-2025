import copy
import numpy as np
import torch
import torch.nn as nn
import layers


class TransformerModel(nn.Module):
    """
    Transformer 디코더를 사용하여 image feature로부터 caption을 생성합니다.

    이 Transformer는 크기가 D인 입력 벡터를 받으며, vocab size는 V이고,
    길이가 T인 시퀀스를 처리하고, 차원이 W인 word vector를 사용하며,
    크기가 N인 minibatch 단위로 동작합니다.
    """
    def __init__(self, word_to_idx, input_dim, wordvec_dim, num_heads=4,
                 num_layers=2, max_length=50):
        """
        TransformerModel 인스턴스 생성.

        Inputs:
        - word_to_idx: A dictionary giving the vocabulary. It contains V entries.
          and maps each string to a unique integer in the range [0, V).
        - input_dim: Dimension D of input image feature vectors.
        - wordvec_dim: Dimension W of word vectors.
        - num_heads: Number of attention heads.
        - num_layers: Number of transformer layers.
        - max_length: Max possible sequence length.
        """
        super().__init__()

        vocab_size = len(word_to_idx)
        self.vocab_size = vocab_size
        self._null = word_to_idx["<NULL>"]
        self._start = word_to_idx.get("<START>", None)
        self._end = word_to_idx.get("<END>", None)

        self.visual_projection = nn.Linear(input_dim, wordvec_dim)
        self.embedding = nn.Embedding(vocab_size, wordvec_dim, padding_idx=self._null)
        self.positional_encoding = layers.PositionalEncoding(wordvec_dim, max_len=max_length)

        decoder_layer = layers.TransformerDecoderLayer(input_dim=wordvec_dim, num_heads=num_heads)
        self.transformer = TransformerDecoder(decoder_layer, num_layers=num_layers)
        self.apply(self._init_weights)

        self.output = nn.Linear(wordvec_dim, vocab_size)

    def _init_weights(self, module):
        """
        Initialize the weights of the network.
        """
        if isinstance(module, (nn.Linear, nn.Embedding)):
            module.weight.data.normal_(mean=0.0, std=0.02)
            if isinstance(module, nn.Linear) and module.bias is not None:
                module.bias.data.zero_()
        elif isinstance(module, nn.LayerNorm):
            module.bias.data.zero_()
            module.weight.data.fill_(1.0)

    def forward(self, features, captions):
        """
        주어진 image feature와 caption 토큰을 바탕으로 각 timestep마다 가능한 토큰들에 대한 분포를 반환합니다.
        전체 caption 시퀀스를 한 번에 입력으로 제공하므로 미래 timestep에 해당하는 정보는 mask로 가려줍니다.

        Inputs:
         - features: image features, of shape (N, D)
         - captions: ground truth captions, of shape (N, T)

        Returns:
         - scores: score for each token at each timestep, of shape (N, T, V)
        """
        N, T = captions.shape
        scores = torch.empty((N, T, self.vocab_size))

        ############################################################################
        # TODO: TransformerModel의 forward 함수를 구현하세요.
        # 힌트:
        #  1) 먼저 caption을 임베딩하고 positional encoding을 수행해서 위치 정보를 더해줍니다.
        #     그다음 image feature를 동일한 차원으로 projection 해야 합니다.
        #  2) caption에서 미래 timestep을 mask하기 위한 mask(tgt_mask)를 준비해야 합니다.
        #     이 mask를 만들 때 torch.tril() 함수를 사용할 수 있습니다.
        #  3) text 및 image embedding과 tgt_mask를 함께 decoder에 입력으로 넣어 decoder feature를 구한 뒤,
        #     그 출력을 토큰별 score로 projection 해야 합니다.
        # 참고1: projection은 선형 레이어를 통과시킨다는 의미입니다.
        # 참고2: __init__에서 정의한 레이어들을 사용하세요.
        ############################################################################
        # ---- 1. Caption embedding + positional encoding ----
        # captions_emb: (N, T, W)
        captions_emb = self.embedding(captions)
        captions_emb = self.positional_encoding(captions_emb)

        # ---- 2. Image feature projection ----
        # memory: (N, 1, W)
        memory = self.visual_projection(features)         # (N, W)
        memory = memory.unsqueeze(1)                      # (N, 1, W)

        # ---- 3. Create causal target mask (T, T) ----
        # lower triangular matrix -> True for allowed positions
        # attn_mask expects bool "keep" mask, but MHA uses (mask == 0 → -inf)
        tgt_mask = torch.tril(torch.ones(T, T, dtype=torch.bool))

        # ---- 4. Run through transformer decoder ----
        # decoder_out: (N, T, W)
        decoder_out = self.transformer(captions_emb, memory, tgt_mask=tgt_mask)

        # ---- 5. Project decoder output to vocabulary ----
        # scores: (N, T, V)
        scores = self.output(decoder_out)
        ############################################################################
        #                             END OF YOUR CODE                             #
        ############################################################################

        return scores

    def sample(self, features, max_length=30):
        """
        Given image features, use greedy decoding to predict the image caption.

        Inputs:
         - features: image features, of shape (N, D)
         - max_length: maximum possible caption length

        Returns:
         - captions: captions for each example, of shape (N, max_length)
        """
        with torch.no_grad():
            features = torch.Tensor(features)
            N = features.shape[0]

            # Create an empty captions tensor (where all tokens are NULL).
            captions = self._null * np.ones((N, max_length), dtype=np.int32)

            # Create a partial caption, with only the start token.
            partial_caption = self._start * np.ones(N, dtype=np.int32)
            partial_caption = torch.LongTensor(partial_caption)
            # [N] -> [N, 1]
            partial_caption = partial_caption.unsqueeze(1)

            for t in range(max_length):

                # Predict the next token (ignoring all other time steps).
                output_logits = self.forward(features, partial_caption)
                output_logits = output_logits[:, -1, :]

                # Choose the most likely word ID from the vocabulary.
                # [N, V] -> [N]
                word = torch.argmax(output_logits, axis=1)

                # Update our overall caption and our current partial caption.
                captions[:, t] = word.numpy()
                word = word.unsqueeze(1)
                partial_caption = torch.cat([partial_caption, word], dim=1)

            return captions


def clones(module, N):
    "Produce N identical layers."
    return nn.ModuleList([copy.deepcopy(module) for _ in range(N)])


class TransformerDecoder(nn.Module):
    def __init__(self, decoder_layer, num_layers):
        super().__init__()
        self.layers = clones(decoder_layer, num_layers)
        self.num_layers = num_layers

    def forward(self, tgt, memory, tgt_mask=None):
        output = tgt

        for mod in self.layers:
            output = mod(output, memory, tgt_mask=tgt_mask)

        return output


class TransformerEncoder(nn.Module):
    def __init__(self, encoder_layer, num_layers):
        super().__init__()
        self.layers = clones(encoder_layer, num_layers)
        self.num_layers = num_layers

    def forward(self, src, src_mask=None):
        output = src

        for mod in self.layers:
            output = mod(output, src_mask=src_mask)

        return output
