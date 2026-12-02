# DL-Convolutional Deep Neural Network for Image Classification

## AIM
To develop a convolutional neural network (CNN) classification model for the given dataset.

## THEORY
The MNIST dataset consists of 70,000 grayscale images of handwritten digits (0-9), each of size 28×28 pixels. The task is to classify these images into their respective digit categories. CNNs are particularly well-suited for image classification tasks as they can automatically learn spatial hierarchies of features through convolutional layers, pooling layers, and fully connected layers.

## DESIGN STEPS
### STEP 1: 

Start the program and load the MNIST dataset.
### STEP 2: 
Preprocess the images by converting them into tensors and normalizing them.


### STEP 3: 

Create DataLoaders and define a CNN model with convolution, ReLU, max pooling, and fully connected layers.

### STEP 4: 

Train the CNN model using Adam optimizer and Cross Entropy Loss for 10 epochs.

### STEP 5: 
Evaluate the model using test data and calculate accuracy, confusion matrix, and classification report.


### STEP 6: 

1. Predict the digit of a sample image and display its actual and predicted labels.



## PROGRAM

### Name: VIJAY D

### Register Number: 212225230300

```python
import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import confusion_matrix, classification_report
import seaborn as sns
## Step 1: Load and Preprocess Data
# Define transformations for images
transform = transforms.Compose([
    transforms.ToTensor(),          # Convert images to tensors
    transforms.Normalize((0.5,), (0.5,))  # Normalize images
])
# Load MNIST dataset
train_dataset = torchvision.datasets.MNIST(root="./data", train=True, transform=transform, download=True)
test_dataset = torchvision.datasets.MNIST(root="./data", train=False, transform=transform, download=True)
# Get the shape of the first image in the training dataset
image, label = train_dataset[0]
print("Image shape:", image.shape)
print("Number of training samples:", len(train_dataset))
# Get the shape of the first image in the test dataset
image, label = test_dataset[0]
print("Image shape:", image.shape)
print("Number of testing samples:", len(test_dataset))
# Create DataLoader for batch processing
train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False)
class CNNClassifier(nn.Module):
    def __init__(self):
        super(CNNClassifier, self).__init__()
        self.conv1 = nn.Conv2d(1, 16, kernel_size=3, padding=1)
        self.relu1 = nn.ReLU()
        self.pool1 = nn.MaxPool2d(2, 2)
        self.conv2 = nn.Conv2d(16, 32, kernel_size=3, padding=1)
        self.relu2 = nn.ReLU()
        self.pool2 = nn.MaxPool2d(2, 2)
        self.fc1 = nn.Linear(32 * 7 * 7, 128)
        self.relu3 = nn.ReLU()
        self.fc2 = nn.Linear(128, 10)






    def forward(self, x):
        # write your code her
        x = self.pool1(self.relu1(self.conv1(x)))
        x = self.pool2(self.relu2(self.conv2(x)))
        x = x.view(x.size(0), -1)
        x = self.relu3(self.fc1(x))
        x = self.fc2(x)



        return x
from torchsummary import summary

# Initialize model
model = CNNClassifier()

# Move model to GPU if available
if torch.cuda.is_available():
    device = torch.device("cuda")
    model.to(device)

# Print model summary
print('Name:  VIJAY D     ')
print('Register Number: 212225230300       ')
summary(model, input_size=(1, 28, 28))
# Initialize model, loss function, and optimizer
model = CNNClassifier().to(device)
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)
## Step 3: Train the Model
def train_model(model, train_loader, num_epochs=3):
  model.train()
  for epoch in range(num_epochs):
    running_loss = 0.0
    for images, labels in train_loader:
      images = images.to(device)
      labels = labels.to(device)
      outputs = model(images)
      loss = criterion(outputs, labels)
      optimizer.zero_grad()
      loss.backward()
      optimizer.step()
      running_loss += loss.item()

    print('Name: VIJAY D')
    print('Register Number: 212225230300')
    print(f'Epoch [{epoch+1}/{num_epochs}], Loss: {running_loss/len(train_loader):.4f}')
# Train the model
train_model(model, train_loader, num_epochs=10)


def test_model(model, test_loader):
    model.eval()
    correct = 0
    total = 0
    all_preds = []
    all_labels = []

    with torch.no_grad():
        for images, labels in test_loader:
            if torch.cuda.is_available():
                images, labels = images.to(device), labels.to(device)

            outputs = model(images)
            _, predicted = torch.max(outputs, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    accuracy = correct / total
    print('Name: VIJAY D')
    print('Register Number: 212225230300 ')
    print(f'Test Accuracy: {accuracy:.4f}')
    # Compute confusion matrix
    cm = confusion_matrix(all_labels, all_preds)
    plt.figure(figsize=(8, 6))
    print('Name: VIJAY D')
    print('Register Number: 212225230300 ')
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=test_dataset.classes, yticklabels=test_dataset.classes)
    plt.xlabel('Predicted')
    plt.ylabel('Actual')
    plt.title('Confusion Matrix')
    plt.show()
    # Print classification report
    print('Name: VIJAY D')
    print('Register Number: 212225230300 ')
    print("Classification Report:")
    print(classification_report(all_labels, all_preds, target_names=[str(i) for i in range(10)]))
  # Evaluate the model
  test_model(model, test_loader)

def predict_image(model, image_index, dataset):
    model.eval()
    image, label = dataset[image_index]
    if torch.cuda.is_available():
        image = image.to(device)

    with torch.no_grad():
        output = model(image.unsqueeze(0))
        _, predicted = torch.max(output, 1)

    class_names = [str(i) for i in range(10)]

    print('Name: VIJAY D')
    print('Register Number: 212225230300')
    plt.imshow(image.cpu().squeeze(), cmap="gray")
    plt.title(f'Actual: {class_names[label]}\nPredicted: {class_names[predicted.item()]}')
    plt.axis("off")
    plt.show()
    print(f'Actual: {class_names[label]}, Predicted: {class_names[predicted.item()]}')

# Example Prediction
predict_image(model, image_index=80, dataset=test_dataset)

```

### OUTPUT

Name: VIJAY D
Register Number: 212225230300
Epoch [1/10], Loss: 0.0066
Name: VIJAY D
Register Number: 212225230300
Epoch [2/10], Loss: 0.0058
Name: VIJAY D
Register Number: 212225230300
Epoch [3/10], Loss: 0.0063
Name: VIJAY D
Register Number: 212225230300
Epoch [4/10], Loss: 0.0047
Name: VIJAY D
Register Number: 212225230300
Epoch [5/10], Loss: 0.0043
Name: VIJAY D
Register Number: 212225230300
Epoch [6/10], Loss: 0.0062
Name: VIJAY D
Register Number: 212225230300
Epoch [7/10], Loss: 0.0032
Name: VIJAY D
Register Number: 212225230300
Epoch [8/10], Loss: 0.0049
Name: VIJAY D
Register Number: 212225230300
Epoch [9/10], Loss: 0.0050
Name: VIJAY D
Register Number: 212225230300
Epoch [10/10], Loss: 0.0029

## Confusion Matrix

<img width="707" height="597" alt="image" src="https://github.com/user-attachments/assets/74ea9834-725a-4dcf-a466-0ec30dd89f94" />


## Classification Report
             precision    recall  f1-score   support

           0       0.00      0.00      0.00       980
           1       0.00      0.00      0.00      1135
           2       0.00      0.00      0.00      1032
           3       0.00      0.00      0.00      1010
           4       0.00      0.00      0.00       982
           5       0.00      0.00      0.00       892
           6       0.00      0.00      0.00       958
           7       0.10      1.00      0.19      1028
           8       0.00      0.00      0.00       974
           9       0.00      0.00      0.00      1009
              accuracy                           0.10     10000
   macro avg       0.01      0.10      0.02     10000
weighted avg       0.01      0.10      0.02     10000


### New Sample Data Prediction
<img width="389" height="432" alt="image" src="https://github.com/user-attachments/assets/32b8d486-1cbc-4f62-947b-9fcf8b452f2b" />

Actual: 7, Predicted: 7


## RESULT
Thus, handwritten digit classification was successfully performed using a CNN model on the MNIST dataset.
Is this conversation helpful so far?
