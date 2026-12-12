"""
model.py  -  EDITED BY OUR GROUP (one of the three template files we change).

featurise() returns the images unchanged (as float32), because two of our models are CNNs.
train.py then standardises every pixel with the TRAINING mean and SD. Pixels that never vary
in training (for example a corner that is always background) get SD ~ 1e-9, so a single ink
pixel there at test time would become enormous; every model therefore clips its input to
[-5, 5] first.

Models, selected by config["model"]:
    majority   trivial baseline: always predict the most frequent training class
    logistic   classical baseline: 16x16 INTER_AREA pixels -> multinomial logistic regression
    resnet18   published baseline: ResNet-18 (He et al., CVPR 2016), ImageNet weights, fine-tuned
    smallcnn   our network: four conv blocks, about 0.26 M parameters

About predict_proba: train.py stores column 1 as "probability". For ten classes that column
would mean "probability of digit 1", which is useless, so every model here returns
[1 - c, c] where c is the confidence (max softmax) of the PREDICTED class. evaluate.py then
lists the most confident mistakes, which is what the failure analysis needs.
"""

import numpy as np
from sklearn.linear_model import LogisticRegression

CLIP = 5.0


def featurise(X):
    """For CNNs: the images themselves."""
    return X.astype(np.float32)


def _two_column(proba):
    c = proba.max(1)
    return np.stack([1 - c, c], 1)


class Majority:
    def fit(self, X, y):
        self.label_ = int(np.bincount(y).argmax()); return self

    def predict(self, X):
        return np.full(len(X), self.label_)

    def predict_proba(self, X):
        return np.tile([0.0, 1.0], (len(X), 1))


class PixelLogistic:
    """Downsample to 16x16 with INTER_AREA (Lab 1) and fit a linear classifier on the pixels."""
    def __init__(self, seed):
        self.clf = LogisticRegression(max_iter=3000, C=1.0, random_state=seed)

    @staticmethod
    def _f(X):
        import cv2
        X = np.clip(X, -CLIP, CLIP)
        return np.stack([cv2.resize(x, (16, 16), interpolation=cv2.INTER_AREA) for x in X]).reshape(len(X), -1)

    def fit(self, X, y):
        self.clf.fit(self._f(X), y); return self

    def predict(self, X):
        return self.clf.predict(self._f(X))

    def predict_proba(self, X):
        return _two_column(self.clf.predict_proba(self._f(X)))


class TorchCNN:
    """A scikit-learn style wrapper so the given train.py can drive a PyTorch network."""

    def __init__(self, arch, seed, n_classes=10, epochs=12, batch=128, lr=1e-3,
                 max_lr=3e-3, weight_decay=1e-2, pretrained=True):
        self.arch, self.seed, self.n_classes = arch, seed, n_classes
        self.epochs, self.batch, self.lr, self.max_lr = epochs, batch, lr, max_lr
        self.weight_decay, self.pretrained = weight_decay, pretrained

    def _net(self, size):
        import torch.nn as nn
        if self.arch == "smallcnn":
            def block(i, o):
                return nn.Sequential(nn.Conv2d(i, o, 3, padding=1, bias=False),
                                     nn.BatchNorm2d(o), nn.ReLU(), nn.MaxPool2d(2))
            return nn.Sequential(block(1, 32), block(32, 64), block(64, 128), block(128, 128),
                                 nn.Flatten(), nn.Dropout(0.3),
                                 nn.Linear(128 * (size // 16) ** 2, self.n_classes))
        if self.arch == "resnet18":
            import torchvision
            w = torchvision.models.ResNet18_Weights.IMAGENET1K_V1 if self.pretrained else None
            net = torchvision.models.resnet18(weights=w)
            net.fc = nn.Linear(net.fc.in_features, self.n_classes)

            class Gray2RGB(nn.Module):              # one grayscale channel -> the three ImageNet channels
                def __init__(self, m):
                    super().__init__(); self.m = m
                def forward(self, x):
                    return self.m(x.expand(-1, 3, -1, -1))
            return Gray2RGB(net)
        raise KeyError("unknown architecture %r" % self.arch)

    def _tensor(self, X):
        import torch
        return torch.from_numpy(np.ascontiguousarray(np.clip(X, -CLIP, CLIP), dtype=np.float32)).unsqueeze(1)

    def fit(self, X, y):
        import torch, torch.nn as nn
        torch.manual_seed(self.seed); np.random.seed(self.seed)
        torch.backends.cudnn.benchmark = False
        self.dev = "cuda" if torch.cuda.is_available() else "cpu"
        x = self._tensor(X).to(self.dev)
        t = torch.from_numpy(np.asarray(y, dtype=np.int64)).to(self.dev)
        self.net = self._net(X.shape[-1]).to(self.dev)
        steps = max(1, len(x) // self.batch)
        opt = torch.optim.AdamW(self.net.parameters(), lr=self.lr, weight_decay=self.weight_decay)
        sch = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=self.max_lr, total_steps=steps * self.epochs)
        loss_fn = nn.CrossEntropyLoss()
        g = torch.Generator(device=self.dev).manual_seed(self.seed)
        self.net.train()
        for ep in range(self.epochs):
            order = torch.randperm(len(x), device=self.dev, generator=g)
            total = 0.0
            for b in range(steps):
                i = order[b * self.batch:(b + 1) * self.batch]
                opt.zero_grad()
                loss = loss_fn(self.net(x[i]), t[i])
                loss.backward(); opt.step(); sch.step()
                total += loss.item()
            print("    epoch %2d/%d  loss %.4f" % (ep + 1, self.epochs, total / steps))
        self.net.eval()                              # the final-epoch model is used: no test-based selection
        return self

    def _proba(self, X):
        import torch
        with torch.no_grad():
            x = self._tensor(X)
            return torch.cat([self.net(b.to(self.dev)).softmax(1).cpu() for b in x.split(1000)]).numpy()

    def predict(self, X):
        self.last_proba_ = self._proba(X)
        return self.last_proba_.argmax(1)

    def predict_proba(self, X):
        p = self.last_proba_ if getattr(self, "last_proba_", None) is not None and len(self.last_proba_) == len(X) \
            else self._proba(X)
        return _two_column(p)


def build_model(config, seed):
    """Return an unfitted model with .fit, .predict and .predict_proba."""
    name = config["model"]
    if name == "majority":
        return Majority()
    if name == "logistic":
        return PixelLogistic(seed)
    if name in ("smallcnn", "resnet18"):
        return TorchCNN(name, seed, n_classes=config.get("n_classes", 10),
                        epochs=config.get("epochs", 12), batch=config.get("batch", 128),
                        lr=config.get("lr", 1e-3), max_lr=config.get("max_lr", 3e-3),
                        weight_decay=config.get("weight_decay", 1e-2),
                        pretrained=config.get("pretrained", True))
    raise KeyError("unknown model %r" % name)
