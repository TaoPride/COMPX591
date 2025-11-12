# @title Imports
import numpy as np
from tqdm import tqdm
import torch
from torch.utils.data import Dataset, DataLoader, Subset
import torchvision
from medmnist import RetinaMNIST, INFO, Evaluator
from torch.optim.lr_scheduler import LambdaLR
import os
# os.environ["CUDA_VISIBLE_DEVICES"] = "0,1"  # only GPU 0 and GPU 1 are visible

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# @title Hyper-parameters
num_epoch = 50
batch_size = 128
net = torchvision.models.resnet18()
resolution = 28

da_strength = 3
lr = 1e-3
temperature = 1
weight_decay = 0.05
label_smoothing = 0.8
limit_data = np.inf
# limit_data = batch_size * 5 # np.inf to train with whole training set

# @title Data
class DatasetWithIndices(Dataset):
    def __init__(self, dataset):
        self.dataset = dataset
        # avoids class ordering in dataset:
        self.permutation = np.random.permutation(len(dataset))

    def __getitem__(self, n):
        x, y = self.dataset[n]
        y = torch.tensor(y, dtype=torch.long).squeeze()
        n = torch.tensor([self.permutation[n]])
        return x, y, n

    def __len__(self):
        return len(self.dataset)

test_transform = [
    torchvision.transforms.ToTensor(),
]

# da_strength = 1 → crop + flip.
# da_strength = 2 → + color jitter + grayscale.
# da_strength = 3 → + blur + erasing.
if da_strength > 0:
    train_transform = test_transform + [
        # torchvision.transforms.Resize(32),
        # RandomResizedCrop(32): Randomly crops a portion of the image and resizes it to 32×32 (good for robustness to object scale/position).
	    # torchvision.transforms.RandomResizedCrop(32, antialias=True),
        # torchvision.transforms.RandomResizedCrop(resolution),
        # RandomHorizontalFlip(): With probability 0.5 flips the image horizontally.
        torchvision.transforms.RandomHorizontalFlip(),
    ]
if da_strength > 1:
    # add color-based distortions
    train_transform += [
        # RandomApply(..., p=0.3): Only apply the ColorJitter with 30% chance.
        torchvision.transforms.RandomApply(torch.nn.ModuleList(
            # ColorJitter(0.4, 0.4, 0.4, 0.2): Randomly changes brightness, contrast, saturation, and hue.
            [torchvision.transforms.ColorJitter(0.4, 0.4, 0.4, 0.2)]
        ), p=0.3),
        # RandomGrayscale(p=0.2): Convert to grayscale with 20% chance.
        torchvision.transforms.RandomGrayscale(p=0.2)
    ]
if da_strength > 2:
    train_transform += [
        torchvision.transforms.RandomApply(torch.nn.ModuleList(
            # GaussianBlur((3, 3), (1.0, 2.0)): Blurs the image with kernel size 3×3 and random sigma in [1.0, 2.0].
            [torchvision.transforms.GaussianBlur((3, 3), (1.0, 2.0))]
        ), p=0.2),
        # RandomErasing(p=0.25): Randomly selects a rectangular region of the tensor and erases it (fills with zeros or random values). This is a form of occlusion augmentation.
        torchvision.transforms.RandomErasing(p=0.25)
    ]

training_data = RetinaMNIST(
    split="train", download=True, size=resolution, root = './data',
    transform=torchvision.transforms.Compose(train_transform)
)
if limit_data < np.inf:
    indices = torch.arange(limit_data)
    training_data = Subset(training_data, indices)
training_data = DatasetWithIndices(training_data)
test_data = RetinaMNIST(
    split="test", download=True, size=resolution, root = './data',
    transform=torchvision.transforms.Compose(test_transform)
)

# make loaders
training_loader = DataLoader(
    training_data, batch_size=batch_size,
    # shuffle = True : Ensures the dataset is shuffled at the start of each epoch; Prevents the model from simply memorizing the order of samples.
    # drop_last: Controls what happens if the dataset size is not divisible by batch_size; If drop_last=False, the last smaller batch is kept.
    # num_workers=2: Sets how many subprocesses are used for loading data in parallel.
    shuffle=True, drop_last=False, num_workers=2
)
test_loader = DataLoader(
    test_data, batch_size=batch_size,
    shuffle=False, drop_last=False, num_workers=2
)

# @title Model and Optimizers

# modify for small (32x32) Dataset
# Original ResNet-18 has:
# conv1: 7×7 kernel, stride=2 → too aggressive downsampling for tiny 32×32 inputs.
net.conv1 = torch.nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=2, bias=False)
# Replaces maxpool with Identity() (i.e., no pooling).
net.maxpool = torch.nn.Identity()

### Remove the final classification layer, So now net(x) gives a representation, not class scores. ###
#embedding_dim is the dimension of that feature vector (512 for ResNet-18).
embedding_dim = net.fc.in_features
# net.fc is the final fully connected layer (for 1000 ImageNet classes).
# Replace with Identity(), so the network outputs just the embedding (feature vector).
net.fc = torch.nn.Identity()
net = torch.nn.DataParallel(net)
net.to(device)

data_flag = 'retinamnist'
download = True
info = INFO[data_flag]
# Multi-Class (7)
num_classes = len(info['label'])
# A linear classifier that maps embeddings → num_classes.
W_probe = torch.nn.Linear(embedding_dim, num_classes).to(device)
# A linear layer mapping embeddings → training_data.__len__() (i.e., one output per training sample).
W_diet = torch.nn.Linear(embedding_dim, training_data.__len__(), bias=False).to(device)

# Uses AdamW (Adam with decoupled weight decay).
optimizer = torch.optim.AdamW(
    list(net.parameters()) + list(W_probe.parameters()) + list(W_diet.parameters()),
    lr=lr, weight_decay=weight_decay
)

### Create a scheduler with warmup + cosine annealing ###
def lr_lambda(current_epoch):
    warmup_epochs = 10
    if current_epoch < warmup_epochs:
        # Linear warmup: scale from 0 → 1
        return float(current_epoch) / float(max(1, warmup_epochs))
    # Cosine annealing after warmup
    progress = float(current_epoch - warmup_epochs) / float(max(1, num_epoch - warmup_epochs))
    return 0.5 * (1.0 + np.cos(np.pi * progress))

scheduler = LambdaLR(optimizer, lr_lambda=lr_lambda)

### Loss functions ###
# criterion: standard cross entropy for the class probe (no smoothing).
criterion = torch.nn.CrossEntropyLoss(label_smoothing=0.0)
# criterion_diet: cross entropy for the diet classifier, but with label smoothing (softens the one-hot labels to avoid overconfidence).
criterion_diet = torch.nn.CrossEntropyLoss(label_smoothing=label_smoothing)

# @title Training
# Creates a tqdm progress bar (pbar) to track epochs.
pbar = tqdm(np.arange(num_epoch))
for epoch in pbar:
    # Train
    # Enables training behavior (e.g., dropout active, BatchNorm updates running stats).
    net.train()

    # Lists to store per-batch losses and accuracies for later averaging.
    run_loss_diet, run_acc = [], []
    for i, (x, y, n) in enumerate(training_loader):
        x = x.to(device)
        y = y.to(device)
        # .view(-1) makes sure n is a 1D tensor (needed for loss function).
        n = n.to(device).view(-1)
        z = net(x) # embeddings from ResNet

        ### forward pass & compute losses ###
        logits_diet = W_diet(z) / temperature
        # logits_diet = W_diet(z)# instance discrimination logits: predicts which training sample each embedding comes from (instance-level classification).
        loss_diet = criterion_diet(logits_diet, n) # cross-entropy for instance IDs (with label smoothing).
        logits_probe = W_probe(z.detach()) # class logits: predicts the dataset class (detach = stop gradient, so backbone is trained only via diet loss).
        loss_probe = criterion(logits_probe, y) # cross-entropy for classes.
        # Final loss = sum (so both objectives contribute).
        loss = loss_diet + loss_probe

        ### backpropagation ###
        # Clear old gradients, backprop, and update parameters (backbone + W_diet + W_probe).
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        ### logging per batch ###
        # loss_diet (instance discrimination loss).
        run_loss_diet.append(loss_diet.item())
        # accuracy (based on class probe predictions).
        run_acc.append(torch.mean((y == logits_probe.argmax(1)).to(float)).item())

        # logging
        pbar.set_description('epoch: %s/%s, iter: %s/%s, loss_diet=%.4e, accuracy=%.4f' % (
            epoch, num_epoch, i, len(training_loader),
            np.mean(run_loss_diet), np.mean(run_acc)))
    # <-- step scheduler once per epoch
    scheduler.step()
print('\nTraining done.')

### Test ###
# Sets the network to evaluation mode: BatchNorm layers use stored running statistics (not updated); Dropout is disabled (no randomness).
net.eval()
# Tells PyTorch not to compute or store gradients;
# Saves memory and speeds up evaluation since no backprop is needed.
with torch.no_grad():
    # Will collect batch accuracies for later averaging.
    run_acc_test = []
    for j, (x, y) in enumerate(test_loader):
        x = x.to(device)
        y = y.squeeze().long().to(device)
        # Passes images through the backbone ResNet → produces embeddings.
        z = net(x)
        logits_probe = W_probe(z.detach()) # .detach() → cuts off gradients, so probe doesn’t try to update the backbone during testing (not needed anyway in no_grad mode, but consistent with training).
        run_acc_test.append(torch.mean((y == logits_probe.argmax(1)).to(float)).item())
print('Test accuracy=%.4f' % np.mean(run_acc_test))
