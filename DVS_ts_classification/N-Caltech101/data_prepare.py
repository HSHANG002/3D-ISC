from spikingjelly.datasets.n_caltech101 import NCaltech101
from torch.utils.data import DataLoader

data_dir = './../N-Caltech'
train_set = NCaltech101(data_dir)
test_set = NCaltech101(data_dir)
print(f'train samples = {train_set.__len__()}, test samples = {test_set.__len__()}')
print(f'total samples = {train_set.__len__() + test_set.__len__()}')
# train_data_loader = DataLoader(dataset=nmnist_train, batch_size=batch_size, shuffle=True, drop_last=False, num_workers=0)
# test_data_loader = DataLoader(dataset=nmnist_test, batch_size=batch_size, shuffle=True, drop_last=False, num_workers=0)

