from spikingjelly.datasets.dvs128_gesture import DVS128Gesture

data_dir = './../DvsGesture'
train_set = DVS128Gesture(data_dir, train=True)
test_set = DVS128Gesture(data_dir, train=False)
print(f'train samples = {train_set.__len__()}, test samples = {test_set.__len__()}')
print(f'total samples = {train_set.__len__() + test_set.__len__()}')

