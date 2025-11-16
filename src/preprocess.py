import torch
import torchvision.datasets as datasets
import torchvision.transforms as transforms
import matplotlib.pyplot as plt

# Data Prep ----------------------------------------------------------------------------------------
def prepare_data():
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5), (0.5))
    ])
    train = datasets.CIFAR10(root="./data", train=True, download=True, transform=transform)
    test = datasets.CIFAR10(root="./data", train=False, download=True, transform=transform)
    
    classes = [0,1,2,3,4]
    train = filter_data(data=train, classes=classes)
    test = filter_data(data=test, classes=classes)
    

    # added for this assignment -------------------------------
    train = torch.utils.data.DataLoader(train, batch_size=32, shuffle=True)
    test = torch.utils.data.DataLoader(test, batch_size=32, shuffle=False)
    train = reduce_data(train, fraction=0.4)
    test = reduce_data(test, fraction=0.4)
    # --- end added ------------------------------------------

    #show_example(train)

    return train, test, classes

def show_example(dataset):
    plt.imshow(dataset.data[0])
    plt.title(f"Sample Image - Class:{dataset.targets[0]}")
    plt.axis("off")
    plt.show()

def reduce_data(loader, fraction=0.1):
    reduced_size = int(len(loader.dataset) * fraction)
    reduced_dataset = torch.utils.data.Subset(loader.dataset, range(reduced_size))
    reduced_loader = torch.utils.data.DataLoader(reduced_dataset, batch_size=loader.batch_size, shuffle=True)
    return reduced_loader

def filter_data(data, classes):
    data.data = data.data[[i for i in range(len(data.targets)) if data.targets[i] in classes]]
    data.targets = [data.targets[i] for i in range(len(data.targets)) if data.targets[i] in classes]
    return data
# End of Data Prep -------------------------------------------------------------------------------------------------


