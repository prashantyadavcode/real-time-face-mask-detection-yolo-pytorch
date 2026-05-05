import torchvision.models as models
import torch.nn as nn

def get_model(num_classes):
    model = models.resnet18(pretrained = True)

    # freeze base layers
    for param in model.parameters():
        param.requires_grad = False

    # replacing final layer
    model.fc = nn.Linear(model.fc.in_features, num_classes)

    return model