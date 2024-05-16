import torch
from torch import *
from torch import nn as nn
from transformers import BertTokenizerFast, TextDataset
from torch.utils.data import DataLoader, TensorDataset
from data_preprocessing.preprocess import generate_training_seq


NUM_CLASSES = 31
TRAIN_DATA = []
VAL_DATA = []

train_data = TRAIN_DATA
val_data = VAL_DATA

class LSTM(nn.Module):
    def __init__(self, num_layers, input_size, hidden_size, seq_length, num_classes=NUM_CLASSES):
        super(LSTM, self).__init__()
        self.num_classes = num_classes
        self.num_layers = num_layers
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.seq_length = seq_length
        print(num_classes)
        self.lstm = nn.LSTM( input_size=input_size, hidden_size=hidden_size, num_layers=num_layers, batch_first=True)
        self.dense_layer = nn.Sequential(
            nn.ReLU(),
            nn.Linear(hidden_size, 128),
            nn.ReLU(),
            nn.Linear(128, num_classes)
        )
        print(num_classes)


    def forward(self, x):
        x = x.float()
        # print(x.shape)
        if x.dim() == 2:
          x = x.unsqueeze(-1).expand(-1, -1, self.input_size)
        h0 = torch.zeros(self.num_layers, x.size(0), self.hidden_size).to(x.device)
        c0 = torch.zeros(self.num_layers, x.size(0), self.hidden_size).to(x.device)

        out, (hn, cn) = self.lstm(x, (h0, c0))
        hn = hn[-1]

        x = self.dense_layer(hn)
        return x
    
# num_layers = 20
# input_size = 64
# hidden_size = 64
# seq_length = 40
# batch_size = 8
# NUM_EPOCHS = 10
# criterion = nn.CrossEntropyLoss()
# device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
# tokenizer = BertTokenizerFast.from_pretrained('bert-base-uncased')
# model = LSTM(num_layers, input_size, hidden_size, seq_length, NUM_CLASSES)
# model.to(device)

# # model.to(device)
# train_dataset = TextDataset(train_data, tokenizer, 64)
# val_dataset = TextDataset(val_data, tokenizer, 64)
# train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
# val_loader = DataLoader(val_dataset, batch_size=batch_size)
# optimizer = optim.AdamW(model.parameters(), lr=5e-5)
# import torch

# def train(model, train_loader, val_loader, criterion, epochs, optimizer, num_classes, device):
#     print("Training starts...")

#     for epoch in range(epochs):
#         print(f"Epoch {epoch+1} starts...")

#         model.train()
#         total_train_loss = 0
#         total_val_loss = 0
#         total_correct = 0
#         total_samples = 0

#         for batch_idx, data in enumerate(train_loader):
#             ids = data['input_ids'].to(device, dtype=torch.long)
#             labels = data['labels'].to(device, dtype=torch.long)

#             assert labels.max() < num_classes, f"Label {labels.max()} out of bounds"
#             assert labels.min() >= 0, f"Label {labels.min()} below 0"

#             ids = ids.float()
#             optimizer.zero_grad()
#             outputs = model(ids)

#             loss = criterion(outputs, labels)
#             loss.backward()
#             optimizer.step()

#             total_train_loss += loss.item()

#         model.eval()
#         with torch.no_grad():
#             for batch_idx, data in enumerate(val_loader):
#                 ids = data['input_ids'].to(device, dtype=torch.long)
#                 labels = data['labels'].to(device, dtype=torch.long)
#                 ids = ids.float()

#                 outputs = model(ids)
#                 loss = criterion(outputs, labels)
#                 total_val_loss += loss.item()

#                 preds = torch.argmax(outputs, dim=1)
#                 total_correct += (preds == labels).sum().item()
#                 total_samples += labels.size(0)

#         train_loss = total_train_loss / len(train_loader)
#         val_loss = total_val_loss / len(val_loader)
#         val_accuracy = total_correct / total_samples

#         print(f"Epoch {epoch+1}, Train Loss: {train_loss:.4f}, Validation Loss: {val_loss:.4f}, Validation Accuracy: {val_accuracy:.2f}")

#     return total_train_loss, total_val_loss, val_accuracy

# def main():
#   train(model, train_loader, val_loader, criterion, 10, optimizer, 31, device)



# if __name__ == "__main__":
#   main()
  
