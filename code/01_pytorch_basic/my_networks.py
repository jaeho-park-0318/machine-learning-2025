import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision as tv
import torchvision.transforms as T

class MyNet(nn.Module):
    def __init__(self):
        super().__init__()
        ##############################################################
        # TODO: implement forward pass
        ##############################################################

        # first apprach #1
        #self.features = nn.Sequential(
        #    nn.Conv2d(3, 32, kernel_size=3, padding=1, stride=1),
        #    nn.ReLU(inplace=False),
        #    nn.MaxPool2d(kernel_size=2, stride=2),
        #    nn.Conv2d(32, 64, kernel_size=3, padding=1, stride=1),
        #    nn.ReLU(inplace=False),
        #    nn.MaxPool2d(kernel_size=2, stride=2),
        #)
        #self.gap = nn.AdaptiveAvgPool2d(1)   # (N,64,1,1)
        #self.classifier = nn.Linear(64, 10)

        # second apprach #2
        def _block(c_in, c_out):
            return nn.Sequential(
                nn.Conv2d(c_in, c_out, kernel_size=3, padding=1, stride=1),
                nn.BatchNorm2d(c_out),
                nn.ReLU(inplace=False),
            )

        self.stem = nn.Sequential(
            _block(3, 32), _block(32, 32), nn.MaxPool2d(2, 2)
        )  # 32x32 → 16x16
        self.mid = nn.Sequential(
            _block(32, 64), _block(64, 64), nn.MaxPool2d(2, 2)
        )  # 16x16 → 8x8
        self.tail = nn.Sequential(
            _block(64, 128), _block(128, 128), nn.MaxPool2d(2, 2)
        )  # 8x8 → 4x4

        self.gap = nn.AdaptiveAvgPool2d(1)  # (N,128,1,1)
        self.classifier = nn.Linear(128, 10)
        
        ##############################################################
        # END OF YOUR CODE
        ##############################################################

    def forward(self, x):
        ##############################################################
        # TODO: implement forward pass
        ##############################################################
        # first apprach #1
        #x = self.features(x)                  # (N,64,8,8)
        #x = self.gap(x)                       # (N,64,1,1)
        #x = x.view(x.size(0), -1)             # (N,64)
        #x = self.classifier(x)                # (N,10)

        # second apprach #2
        x = self.stem(x)
        x = self.mid(x)
        x = self.tail(x)
        x = self.gap(x)
        x = x.view(x.size(0), -1)
        x = self.classifier(x)

        return x
        ##############################################################
        # END OF YOUR CODE
        ##############################################################

class Solver:
    def __init__(
        self,
        # add your hyper-parameters here
        lr: float = 0.005,
        epochs: int = 5,
        batch_size: int = 128,
        momentum: float = 0.9,
        weight_decay: float = 5e-4,
        device=None,
    ):
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        ##############################################################
        # TODO: implement solver initialization
        ##############################################################
        
        # Keep model on CPU to avoid using .to()/.cuda() in pass code
        self.device = torch.device("cpu")

        # first apprach #1
        #self.model = MyNet()
        #self.loss_func = nn.CrossEntropyLoss()
        #self.epochs = epochs
        #self.optimizer = torch.optim.SGD(
        #    self.model.parameters(),
        #    lr=lr,
        #    momentum=momentum,
        #    weight_decay=weight_decay,
        #)
        # DataLoader below expects a local 'batch_size' name
        #batch_size = batch_size

        # second apprach #2
        # Hyperparameters
        lr = 3e-3
        self.epochs = 50
        batch_size = 256  # <- 128

        # Model / criterion / optimizer / scheduler
        self.model = MyNet()
        self.loss_func = nn.CrossEntropyLoss(label_smoothing=0.1)
        self.optimizer = torch.optim.AdamW(
            self.model.parameters(), lr=lr, weight_decay=5e-4
        )
        # OneCycleLR needs loaders length; set after DataLoader is built in train()
        self.scheduler = None

        ##############################################################
        # END OF YOUR CODE
        ##############################################################

        # dataset preparation
        transform = T.Compose([T.ToTensor()])
        self.train_set = tv.datasets.CIFAR10("./", train=True, download=True, transform=transform)
        self.test_set  = tv.datasets.CIFAR10("./", train=False, download=True, transform=transform)

        self.train_loader = torch.utils.data.DataLoader(self.train_set, batch_size=batch_size, shuffle=True, num_workers=1)
        self.test_loader  = torch.utils.data.DataLoader(self.test_set, batch_size=batch_size, shuffle=False, num_workers=1)

        self.history = {"loss": [], "test_acc": []}

    def train(self):
        for epoch in range(1, self.epochs+1):
            self.model.train()

            for x, y in self.train_loader:
                ##########################################################
                # TODO: implement training loop
                ##########################################################

                # first apprach #1
                #self.optimizer.zero_grad()
                #logits = self.model(x)
                #loss = self.loss_func(logits, y)
                #loss.backward()
                #self.optimizer.step()                

                # second apprach #2                
                if self.scheduler is None:
                    steps = len(self.train_loader)
                    self.scheduler = torch.optim.lr_scheduler.OneCycleLR(
                        self.optimizer, max_lr=self.optimizer.param_groups[0]["lr"],
                        epochs=self.epochs, steps_per_epoch=steps
                    )

                self.optimizer.zero_grad()
                logits = self.model(x)
                loss = self.loss_func(logits, y)
                loss.backward()
                self.optimizer.step()
                self.scheduler.step()
                
                ##########################################################
                # END OF YOUR CODE
                ##########################################################
                self.history["loss"].append(loss.item())
                
            test_acc = evaluate(self.model, self.test_loader, self.device, self.loss_func)
            self.history["test_acc"].append(test_acc)
            print(f"[epoch: {epoch}] loss {loss:.4f}, test acc {test_acc:.3f}")


@torch.no_grad()
def evaluate(model, test_loader, device, criterion):
    model.eval()

    total_correct, total_count = 0, 0
    for x, y in test_loader:
        x, y = x.to(device), y.to(device)

        logits = model(x)
        loss = criterion(logits, y)

        total_correct += (logits.argmax(1) == y).sum().item()
        total_count += y.size(0)

    model.train()
    return total_correct / total_count
