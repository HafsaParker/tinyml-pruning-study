#____DATA_SETS_______
DATASETS = {
    'MNIST': {'mean': 0.1307, 'std':0.3081},
    'FashionMNIST': {'mean':0.2860, 'std': 0.3530},
    "KMNIST": {'mean':0.1918,'std':0.3483},
}
#____ MODEL_FILES_____
MODEL_FILES = {
    "MNIST": "tinynet_mnist_seed{seed}.pth",
    "FashionMNIST" : "tinynet_fashion_seed{seed}.pth",
    "KMNIST" : "tinynet_kmnist_seed{seed}.pth",
}
#______BASELINES_______
EXPECTED_BASELINES = {
    "MNIST":        {0: 98.60, 42: 98.78, 123: 98.72},
    "FashionMNIST": {0: 89.62, 42: 89.13, 123: 89.32},
    "KMNIST":       {0: 92.86, 42: 93.63, 123: 92.74},
}

#____SAME_VALUES__________
SEEDS = [0, 42, 123]
BATCH_SIZE = 64
LEARNING_RATE = 1e-3
EPOCHS = 5
TEST_BATCH_SIZE = 1000

#___PRUNINGSWEEP_________
LAYERS = ['conv1','conv2','fc1','fc2']
GRID = list(range(20, 91))
#______ONSETRULE_____
CALM_WINDOW = (20, 45)       
WOBBLE_FLOOR = 2.0           
WARNING_THRESHOLD = 2.0  

#____FOLDERS______
DATA_DIR = "./data"
MODEL_DIR = "./models"
RESULTS_DIR = "./results"
FIGURE_DIR = "./figures"