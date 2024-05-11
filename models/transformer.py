import torch as torch
import math

SRC_VOCAB_SIZE = 0 # TODO
TGT_VOCAB_SIZE = 0 # TODO


class PositionalEncoding(torch.nn.Module):
  def __init__(self, d_model, max_len=5000):
    super(PositionalEncoding, self).__init__()
    self.dropout = torch.nn.Dropout(p=0.1)

    pe = torch.zeros(max_len, d_model)
    position = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(1)
    div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
    pe[:, 0::2] = torch.sin(position * div_term)
    pe[:, 1::2] = torch.cos(position * div_term)
    pe = pe.unsqueeze(0).transpose(0, 1)
    self.register_buffer('pe', pe)

  def forward(self, x):
    x = x + self.pe[:x.size(0), :]
    return self.dropout(x)
    

class ScaledDotProductAttention(torch.nn.Module):
  def __init__(self):
    super(ScaledDotProductAttention, self).__init__()

  def forward(self, query, key, value, mask=None):
    d_k = query.size(-1)
    scores = torch.matmul(query, key.transpose(-2, -1)) / torch.sqrt(torch.tensor(d_k, dtype=torch.float32))

    if mask is not None:
      scores = scores.masked_fill(mask == 0, float('-inf'))

    attention = torch.nn.functional.softmax(scores, dim=-1)
    output = torch.matmul(attention, value)
    return output, attention


class MultiHeadAttention(torch.nn.Module):
  def __init__(self, d_model, num_heads):
    super(MultiHeadAttention, self).__init__()
    self.num_heads = num_heads
    self.d_model = d_model

    self.query_linear = torch.nn.Linear(d_model, d_model)
    self.key_linear = torch.nn.Linear(d_model, d_model)
    self.value_linear = torch.nn.Linear(d_model, d_model)
    self.concat_linear = torch.nn.Linear(d_model, d_model)

    self.attention = ScaledDotProductAttention()

  def forward(self, query, key, value, mask=None):
    batch_size = query.size(0)

    query = self.query_linear(query)
    key = self.key_linear(key)
    value = self.value_linear(value)

    query = query.view(batch_size, -1, self.num_heads, self.d_model // self.num_heads).transpose(1, 2)
    key = key.view(batch_size, -1, self.num_heads, self.d_model // self.num_heads).transpose(1, 2)
    value = value.view(batch_size, -1, self.num_heads, self.d_model // self.num_heads).transpose(1, 2)

    if mask is not None:
      mask = mask.unsqueeze(1)

    output, attention = self.attention(query, key, value, mask=mask)

    output = output.transpose(1, 2).contiguous().view(batch_size, -1, self.d_model)
    output = self.concat_linear(output)
    return output, attention


class EncoderLayer(torch.nn.Module):
  def __init__(self, d_model, num_heads):
    super(EncoderLayer, self).__init__()
    self.multi_head_attention = MultiHeadAttention(d_model, num_heads)
    self.feed_forward = torch.nn.Sequential(
      torch.nn.Linear(d_model, 2048),
      torch.nn.ReLU(),
      torch.nn.Linear(2048, d_model)
    )
    self.layer_norm1 = torch.nn.LayerNorm(d_model)
    self.layer_norm2 = torch.nn.LayerNorm(d_model)

  def forward(self, x, mask=None):
    attention_output, _ = self.multi_head_attention(x, x, x, mask=mask)
    attention_output = self.layer_norm1(x + attention_output)

    feed_forward_output = self.feed_forward(attention_output)
    output = self.layer_norm2(attention_output + feed_forward_output)
    return output


class DecoderLayer(torch.nn.Module):
  def __init__(self, d_model, num_heads):
    super(DecoderLayer, self).__init__()
    self.masked_multi_head_attention = MultiHeadAttention(d_model, num_heads)
    self.multi_head_attention = MultiHeadAttention(d_model, num_heads)
    self.feed_forward = torch.nn.Sequential(
      torch.nn.Linear(d_model, 2048),
      torch.nn.ReLU(),
      torch.nn.Linear(2048, d_model)
    )
    self.layer_norm1 = torch.nn.LayerNorm(d_model)
    self.layer_norm2 = torch.nn.LayerNorm(d_model)
    self.layer_norm3 = torch.nn.LayerNorm(d_model)

  def forward(self, x, encoder_output, src_mask=None, tgt_mask=None):
    masked_attention_output, _ = self.masked_multi_head_attention(x, x, x, mask=tgt_mask)
    masked_attention_output = self.layer_norm1(x + masked_attention_output)

    attention_output, _ = self.multi_head_attention(masked_attention_output, encoder_output, encoder_output, mask=src_mask)
    attention_output = self.layer_norm2(masked_attention_output + attention_output)

    feed_forward_output = self.feed_forward(attention_output)
    output = self.layer_norm3(attention_output + feed_forward_output)
    return output


class Transformer(torch.nn.Module):
  def __init__(self, src_vocab_size, tgt_vocab_size, d_model=512, num_heads=8, num_layers=6):
    super(Transformer, self).__init__()
    self.embedding_src = torch.nn.Embedding(src_vocab_size, d_model)
    self.embedding_tgt = torch.nn.Embedding(tgt_vocab_size, d_model)

    self.pos_encoder = PositionalEncoding(d_model)

    self.encoder_layers = torch.nn.ModuleList([EncoderLayer(d_model, num_heads) for _ in range(num_layers)])
    self.decoder_layers = torch.nn.ModuleList([DecoderLayer(d_model, num_heads) for _ in range(num_layers)])

    self.fc = torch.nn.Linear(d_model, tgt_vocab_size)

  def forward(self, src, tgt, src_mask=None, tgt_mask=None):
    src_embedded = self.embedding_src(src)
    tgt_embedded = self.embedding_tgt(tgt)

    src_embedded = self.pos_encoder(src_embedded)
    tgt_embedded = self.pos_encoder(tgt_embedded)

    encoder_output = src_embedded
    for layer in self.encoder_layers:
      encoder_output = layer(encoder_output, src_mask)

    decoder_output = tgt_embedded
    for layer in self.decoder_layers:
      decoder_output = layer(decoder_output, encoder_output, src_mask, tgt_mask)

    output = self.fc(decoder_output)
    return output


# Define Transformer model
transformer_model = Transformer(SRC_VOCAB_SIZE, TGT_VOCAB_SIZE, d_model=512, num_heads=8, num_layers=6)


# Define loss function and optimizer
criterion = torch.nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(transformer_model.parameters(), lr=0.0001)


# Define mask generation function
def generate_masks(src, target):
  pass
  # TODO


# Training loop
def train_model(model, optimizer, criterion, num_epochs, train_loader):
  model.train()
  for epoch in range(num_epochs):
    total_loss = 0
    for src, tgt in train_loader:
      optimizer.zero_grad()
      src_mask, tgt_mask = generate_masks(src, tgt)  
      output = model(src, tgt, src_mask, tgt_mask)
      output = output.view(-1, output.shape[-1])
      tgt = tgt.view(-1)
      loss = criterion(output, tgt)
      loss.backward()
      optimizer.step()
      total_loss += loss.item()
    print(f"Epoch [{epoch+1}/{num_epochs}], Loss: {total_loss / len(train_loader):.4f}")


# load the training data
def train_loader():
  pass
  # TODO
  

# Replace train_loader with your own DataLoader for training data
train_model(transformer_model, optimizer, criterion, num_epochs=10, train_loader=train_loader)
