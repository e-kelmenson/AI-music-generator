from torch import nn as nn
from torch import optim as optim
import torch
from torch.utils.data import DataLoader, TensorDataset

from models.lstm import LSTM
from data_preprocessing.preprocess import SEQ_LEN, generate_training_seq

BATCH_SIZE = 25346
INPUT_SIZE = 31
BLOCK_SIZE = 64
NUM_EPOCHS = 10

inputs, targets = generate_training_seq(SEQ_LEN)
# print(inputs.shape)

# Convert inputs and targets into PyTorch tensors
inputs_tensor = torch.tensor(inputs, dtype=torch.float32)
targets_tensor = torch.tensor(targets, dtype=torch.long)

# Create a TensorDataset from inputs and targets
train_dataset = TensorDataset(inputs_tensor, targets_tensor)

batch_size = 8
train_loader = DataLoader(train_dataset, BATCH_SIZE, shuffle=True)


model = LSTM(num_layers=1, input_size=31, hidden_size=32, seq_length=SEQ_LEN, num_classes=31)
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model.to(device)

def train_model(model, train_loader, criterion, optimizer, device, num_epochs=10, save_path="lstm_model.pth"):
    model.train()
    for epoch in range(num_epochs):
        total_loss = 0.0
        for inputs, targets in train_loader:
            inputs, targets = inputs.to(device), targets.to(device)

            optimizer.zero_grad()
            outputs = model(inputs)

            loss = criterion(outputs, targets)
            loss.backward()
            optimizer.step()

            total_loss += loss.item()

        print(f"Epoch [{epoch + 1}/{num_epochs}], Loss: {total_loss / len(train_loader):.4f}")

    torch.save(model.state_dict(), save_path)
    print(f"Model saved to '{save_path}'")

save_path = "lstm_model.pth"
train_model(model, train_loader, criterion, optimizer, device, NUM_EPOCHS, save_path)
