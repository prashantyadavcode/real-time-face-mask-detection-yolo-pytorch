import torch
import torch.nn as nn
import torchvision.transforms as transforms
from torchvision.datasets import ImageFolder
from torch.utils.data import DataLoader

from model import get_model
from utils import train_one_epoch, evaluate

# Transforms
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.RandomHorizontalFlip(),
    transforms.ToTensor(),
    transforms.Normalize([0.5]*3, [0.5]*3)
])

# Dataset
train_dataset = ImageFolder('data/train', transform = transform)
val_dataset = ImageFolder('data/val', transform = transform)

train_loader = DataLoader(train_dataset, batch_size = 32, shuffle = True)
val_loader = DataLoader(val_dataset, batch_size=32)

print('Classes: ', train_dataset.classes)

# Device
device = 'cuda' if torch.cuda.is_available() else 'cpu'
print('Using device: ', device)

# Model
model = get_model(len(train_dataset.classes)).to(device)

# Loss + Optimizer
loss_fn = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.fc.parameters(), lr = 0.001)

# Training Loop
epochs = 10

for epoch in range(epochs):
    loss = train_one_epoch(model, train_loader, loss_fn, optimizer, device)
    acc = evaluate(model, val_loader, device)

    print(f'Epoch {epoch + 1}, Loss: {loss:.4f}, Val Acc: {acc:.2f}%')

# Save Model
torch.save(model.state_dict(), 'model.pth')
print('Model saved as model.pth')