import torch
import torch.nn as nn
import torch.optim as optim


def train_model(train_loader, test_loader, num_epochs=10):
    model = imageCNN(num_classes=10)  # Example number of classes
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    counter = 0
    for epoch in range(num_epochs):
        model.train()
        for img, label in train_loader:
            optimizer.zero_grad()
            outputs = model(img)
            loss = criterion(outputs, label)
            loss.backward()
            optimizer.step()
            counter += 1
            if counter % 50 == 0:
                print(f'Epoch [{epoch+1}/{num_epochs}], Data [{counter}], Loss: {loss.item():.4f}')

        model.eval()
        val_loss, correct, total = 0, 0, 0
        with torch.no_grad():
            for img, label in test_loader:
                outputs = model(img)
                loss = criterion(outputs, label)
                val_loss += loss.item()
                _, predicted = torch.max(outputs.data, 1)
                total += label.size(0)
                correct += (predicted == label).sum().item()

        val_accuracy = correct / total
        print(f'Validation Loss: {val_loss/len(test_loader):.4f}, Accuracy: {val_accuracy:.4f}')
    eval_accuracy = evaluate_model(model, test_loader)
    print(f'Final Evaluation Accuracy: {eval_accuracy:.4f}')


def evaluate_model(model, test_loader):
    model.eval()
    correct, total = 0, 0
    with torch.no_grad():
        for img, labels in test_loader:
            out = model(img)
            _, predicted = torch.max(out, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
    return correct / total

class imageCNN(nn.Module):
    def __init__(self, num_classes):
        super(imageCNN, self).__init__()
        self.conv1 = nn.Conv2d(3, 64, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(64)
        self.relu = nn.ReLU()
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.fc1 = nn.Linear(64 * 16 * 16, num_classes)  # Adjust based on image size
    def forward(self, x):
        x = self.pool(self.relu(self.bn1(self.conv1(x))))
        x = torch.flatten(x, start_dim=1)
        x = self.fc1(x)
        return x
    
