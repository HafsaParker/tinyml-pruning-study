import copy
import random
import os
import numpy as np
import torch
import torch.nn as nn
import torch.nn.utils.prune as prune
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader

import config


#_____MODELS_________
class TinyNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 8, 3, padding=1)
        self.conv2 = nn.Conv2d(8, 16, 3, padding=1)
        self.fc1 = nn.Linear(16 * 7 * 7, 64)
        self.fc2 = nn.Linear(64, 10)
        self.pool = nn.MaxPool2d(2)
        self.relu = nn.ReLU()

    def forward(self, x):
        x = self.pool(self.relu(self.conv1(x)))
        x = self.pool(self.relu(self.conv2(x)))
        x = x.view(x.size(0), -1)
        x = self.relu(self.fc1(x))
        return self.fc2(x)
#____SEEDS______
def set_seed(seed):
    torch.manual_seed(seed)
    random.seed(seed)
    np.random.seed(seed)
#____DATA______________
def get_datasets(name):
    stats = config.DATASETS[name]
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((stats["mean"],), (stats["std"],)),
    ])
    dataset_class = getattr(torchvision.datasets, name)
    train_set = dataset_class(config.DATA_DIR, train=True, download=True, transform=transform)
    test_set = dataset_class(config.DATA_DIR, train=False, download=True, transform=transform)
    return train_set, test_set


def get_test_loader(test_set):
    return DataLoader(test_set, batch_size=config.TEST_BATCH_SIZE, shuffle=False)

#___TRAINING AND EVALUATION___________
def train_model(train_set, seed, verbose=True):
   
    set_seed(seed)
    loader = DataLoader(train_set, batch_size=config.BATCH_SIZE, shuffle=True)
    model = TinyNet()
    optimizer = torch.optim.Adam(model.parameters(), lr=config.LEARNING_RATE)
    criterion = nn.CrossEntropyLoss()

    for epoch in range(config.EPOCHS):
        model.train()
        total_loss = 0.0
        for images, labels in loader:
            optimizer.zero_grad()
            loss = criterion(model(images), labels)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        if verbose:
            print(f"    epoch {epoch + 1} | loss {total_loss / len(loader):.4f}")
    model.eval()
    return model
def evaluate(model, loader):
    
    model.eval()
    correct, total = 0, 0
    with torch.no_grad():
        for images, labels in loader:
            predicted = model(images).argmax(dim=1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
    return 100.0 * correct / total

def model_path(name, seed):
    """Path of the saved model for this dataset and seed. Used for loading and saving."""
    return os.path.join(config.MODEL_DIR, config.MODEL_FILES[name].format(seed=seed))
def load_model(path):
    model = TinyNet()
    model.load_state_dict(torch.load(path, map_location="cpu"))
    model.eval()
    return model

#________PRUNING__________
def prune_layers(model,amounts):
    for layer_name, amount in amounts.items():
            if amount > 0:
                prune.l1_unstructured(getattr(model, layer_name), name="weight", amount=amount)
    return model
    
    
def prune_single_layer(model, layer_name, amount):
    """Prune one layer, leave the others dense."""
    return prune_layers(model, {layer_name: amount})


def prune_uniform(model, amount):
    """Prune every layer by the same fraction (layer-wise uniform)."""
    return prune_layers(model, {name: amount for name in config.LAYERS})


def fresh_copy(model):
    """Independent copy of a trained model, so no pruning carries over."""
    return copy.deepcopy(model)


def measured_sparsity(model):
    per_layer,total_zero,total_count = {},0,0
    for name in config.LAYERS:
        weight  = getattr(model,name).weight
        zeros = (weight==0).sum().item()
        count = weight.numel()

        per_layer[name] = zeros/count
        total_zero += zeros
        total_count += count
    per_layer["global"] = total_zero / total_count
    return per_layer 