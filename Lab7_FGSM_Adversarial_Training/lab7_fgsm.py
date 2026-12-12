# SEC6233 Lab 7 - FGSM attack and adversarial training
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib.pyplot as plt
from collections import Counter
from torchvision import datasets, transforms

torch.manual_seed(42)
EPSILONS = [0.0, 0.05, 0.1, 0.15, 0.2, 0.3]
CLASSES = ["T-shirt", "Trouser", "Pullover", "Dress", "Coat",
           "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot"]

# Task 1(i)
tf = transforms.ToTensor()
train_set = datasets.FashionMNIST("data", train=True, download=True, transform=tf)
test_set = datasets.FashionMNIST("data", train=False, download=True, transform=tf)
train_loader = torch.utils.data.DataLoader(train_set, batch_size=64, shuffle=True)
print("Train:", len(train_set), "Test:", len(test_set))


# Task 1(ii)
class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 10, kernel_size=5)
        self.conv2 = nn.Conv2d(10, 20, kernel_size=5)
        self.fc1 = nn.Linear(320, 50)
        self.fc2 = nn.Linear(50, 10)

    def forward(self, x):
        x = F.max_pool2d(F.relu(self.conv1(x)), 2)
        x = F.max_pool2d(F.relu(self.conv2(x)), 2)
        x = x.view(-1, 320)
        x = F.relu(self.fc1(x))
        return self.fc2(x)


# Task 1(iv)
def fgsm(model, images, labels, eps):
    images = images.clone().requires_grad_(True)
    loss = F.cross_entropy(model(images), labels)
    model.zero_grad()
    loss.backward()
    adv = images + eps * images.grad.sign()
    return adv.clamp(0, 1).detach()


def train(model, adversarial=False, eps=0.15):
    opt = torch.optim.Adam(model.parameters(), lr=0.001)
    for epoch in range(2):
        model.train()
        total = 0
        for x, y in train_loader:
            if adversarial:
                x_adv = fgsm(model, x, y, eps)
                x = torch.cat([x, x_adv])
                y = torch.cat([y, y])
            opt.zero_grad()
            loss = F.cross_entropy(model(x), y)
            loss.backward()
            opt.step()
            total += loss.item()
        print(f"  epoch {epoch + 1}: loss = {total / len(train_loader):.4f}")
    model.eval()
    return model


def accuracy(model, eps, n):
    x = torch.stack([test_set[i][0] for i in range(n)])
    y = torch.tensor([test_set[i][1] for i in range(n)])
    if eps > 0:
        x = fgsm(model, x, y, eps)
    with torch.no_grad():
        pred = model(x).argmax(1)
    return (pred == y).float().mean().item(), y, pred


print("\nTraining baseline CNN")
base = train(CNN())

# Task 1(iii)
test_loader = torch.utils.data.DataLoader(test_set, batch_size=1000)
correct = 0
with torch.no_grad():
    for x, y in test_loader:
        correct += (base(x).argmax(1) == y).sum().item()
print(f"\nClean test accuracy: {correct / len(test_set):.4f}")

# Task 1(v)
img, label = test_set[0]
img, label = img.unsqueeze(0), torch.tensor([label])
adv = fgsm(base, img, label, 0.15)
p_clean = base(img).argmax(1).item()
p_adv = base(adv).argmax(1).item()
print(f"\nSingle image: true = {CLASSES[label.item()]}, clean pred = {CLASSES[p_clean]}, "
      f"adversarial pred = {CLASSES[p_adv]}")

fig, ax = plt.subplots(1, 3, figsize=(10, 3.5))
ax[0].imshow(img.squeeze(), cmap="gray")
ax[0].set_title(f"Original\npred: {CLASSES[p_clean]}")
ax[1].imshow((adv - img).squeeze(), cmap="seismic")
ax[1].set_title("Perturbation (eps=0.15)")
ax[2].imshow(adv.squeeze().detach(), cmap="gray")
ax[2].set_title(f"Adversarial\npred: {CLASSES[p_adv]}")
for a in ax:
    a.axis("off")
plt.tight_layout()
plt.savefig("single_attack.png", dpi=150)

# Task 1(vi), 1(vii)
print("\nAccuracy vs epsilon (baseline, 200 samples)")
base_acc = {}
for eps in EPSILONS:
    base_acc[eps] = accuracy(base, eps, 200)[0]
    print(f"  eps = {eps:.2f}: {base_acc[eps]:.4f}")
below = [e for e in EPSILONS if base_acc[e] < 0.5]
print("Accuracy first drops below 50% at eps =", below[0] if below else "never")

# Task 2(i)
print("\nAdversarial training (eps = 0.15, batch 64 clean + 64 adversarial = 128)")
robust = train(CNN(), adversarial=True)

# Task 2(ii)
print("\nBaseline vs robust (150 samples)")
print(f"{'eps':>6} {'baseline':>9} {'robust':>8}")
b_curve, r_curve = [], []
for eps in EPSILONS:
    b_curve.append(accuracy(base, eps, 150)[0])
    r_curve.append(accuracy(robust, eps, 150)[0])
    print(f"{eps:>6.2f} {b_curve[-1]:>9.4f} {r_curve[-1]:>8.4f}")

# Task 2(iii)
plt.figure(figsize=(6, 4))
plt.plot(EPSILONS, b_curve, "o-", label="Baseline")
plt.plot(EPSILONS, r_curve, "s-", label="Adversarially trained")
plt.axhline(0.5, color="grey", ls="--", lw=1)
plt.xlabel("Epsilon")
plt.ylabel("Accuracy")
plt.title("FGSM: baseline vs robust model")
plt.legend()
plt.tight_layout()
plt.savefig("robustness_curves.png", dpi=150)

# Task 2(iv)
for name, model in [("Baseline", base), ("Robust", robust)]:
    _, y, pred = accuracy(model, 0.15, 1000)
    wrong = Counter((CLASSES[t], CLASSES[p]) for t, p in zip(y.tolist(), pred.tolist()) if t != p)
    print(f"\n{name} at eps = 0.15: {sum(wrong.values())} of 1000 misclassified. Top 5 mistakes:")
    for (t, p), n in wrong.most_common(5):
        print(f"  {t:>10} -> {p:<10} {n}")

plt.show()
