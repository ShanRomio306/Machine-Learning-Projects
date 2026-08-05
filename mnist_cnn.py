import torch
import torch.nn as nn
from torchvision import datasets, transforms
from torch.utils.data import DataLoader



# --------------------------
# Load Dataset
# --------------------------
train_dataset = datasets.MNIST(
    root="./data",
    train=True,
    download=True,
    transform=transforms.ToTensor()
)

test_dataset = datasets.MNIST(
    root="./data",
    train = False,
    transform = transforms.ToTensor()
)

train_loader = DataLoader(
    train_dataset,
    batch_size=64,
    shuffle=True
)

test_loader = DataLoader(
    test_dataset,
    batch_size=64,
    shuffle=False
)

# --------------------------
# Model
# --------------------------
model = nn.Sequential(

    nn.Conv2d(1,32,3),

    nn.ReLU(),

    nn.MaxPool2d(2),

    nn.Flatten(),

    nn.Linear(5408,10)

)

# --------------------------
# Loss & Optimizer
# --------------------------
loss_fn = nn.CrossEntropyLoss()

optimizer = torch.optim.SGD(
    model.parameters(),
    lr=0.01
)

# --------------------------
# Training
# --------------------------
epochs = 5
correct = 0
total = 0

for epoch in range(epochs):

    for images, labels in train_loader:

        images = images.view(images.size(0),-1)

        outputs = model(images)

        loss = loss_fn(outputs,labels)

        predicted = torch.argmax(outputs, dim=1)

        correct += (predicted == labels).sum().item()

        total += labels.size(0)

        optimizer.zero_grad()

        loss.backward()

        optimizer.step()

    print(f"Epoch {epoch+1} Loss:{loss.item():.4f}")

accuracy = 100 * correct / total

print(f"Accuracy: {accuracy:.2f}%")



correct = 0
total = 0
with torch.no_grad():

  for images,labels in test_loader:

    images = images.view(images.size(0),-1)

    outputs = model(images)

    loss = loss_fn(outputs,labels)

    predicted = torch.argmax(outputs, dim=1)

    correct += (predicted == labels).sum().item()

    total += labels.size(0)

  accuracy = 100 * correct / total

  print(f"Test Accuracy: {accuracy:.2f}%")
