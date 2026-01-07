import numpy as np
from matplotlib import pyplot as plt
import os
import logging
from global_defines import *

# 设置全局字体为 Arial
plt.rcParams['font.family'] = 'Arial'


def exponential_func(t, a, b):
    vmem = np.exp(-a * t) + b
    return vmem

def double_exponential_func(x, A1, tau1, A2, tau2, b):
    vmem = A1 * np.exp(-x/tau1) + A2 * np.exp(-x/tau2) + b
    return vmem

def get_random_params(curves, seed):
    np.random.seed(seed)
    random_index = np.random.randint(0, len(curves))
    random_params = curves[random_index]
    return random_params


def event2frames(path, time_window, curve_file):
    data = np.load(path)
    ts, x, y, p = data['t'], data['x'], data['y'], data['p']
    ts = ts - np.min(ts)

    curves = np.load(curve_file, allow_pickle=True)

    frame_max = int(np.max(ts) // time_window)
    datagrid_frame_list = []

    # 预先计算 `td` 和 `data_grid`，避免重复计算
    for index in range(frame_max):
        mask = ts // time_window == index
        if not np.any(mask):
            continue

        ts_frame, x_frame, y_frame, p_frame = ts[mask], x[mask], y[mask], p[mask]

        td = -(ts_frame - ts_frame.max()) * 1e-6
        data_grid = np.zeros((180, 240))

        # 使用向量化方式，避免 for 循环
        seeds = [hash((xi, yi)) % (2**32) for xi, yi in zip(x_frame, y_frame)]
        random_params = [get_random_params(curves, seed) for seed in seeds]
        
        # 将计算结果一次性更新到 data_grid
        for (xi, yi, ti, params) in zip(x_frame, y_frame, td, random_params):
            vmem = double_exponential_func(ti, *params) - 0.2
            data_grid[yi, xi] = vmem

        datagrid_frame_list.append(data_grid)

    return np.array(datagrid_frame_list)


def process_dataset(root_path, save_prefix=''):
    save_prefix += 'doublefit_'
    
    # check whether files have already existed
    output_files = [
        os.path.join(f'./save_processed_dataset', f'{save_prefix}train_inputs-{TIME_WINDOW}.npy'),
        os.path.join(f'./save_processed_dataset', f'{save_prefix}train_outputs-{TIME_WINDOW}.npy')
    ]
    print(output_files)

    if all(os.path.exists(f) for f in output_files):
        logging.info(f"Files already exist, skipping processing.")
        return
    
    r_p = np.random.random(1000)

    classes = sorted(os.listdir(root_path))
    count = 0
    for label_id, class_label in enumerate(classes):
        logging.info('The data belonging to label-'+str(label_id)+' have been processing.')
        dir_path = os.path.join(root_path, class_label)
        file_path_list = sorted(os.listdir(dir_path))
        
        datagrid_event_all_frames_train = []
        datagrid_event_all_frames_test = []

        for file_path in file_path_list:
            event_path = os.path.join(dir_path, file_path)
            datagrid_event = event2frames(event_path, time_window, curve_file)
  
            if r_p[count % 1000] > 0.8:
                testframe_save_path = os.path.join(f'./save_processed_dataset/test_dataset', f"{save_prefix}{class_label}_{file_path.split('.')[0]}.npy")
                np.save(testframe_save_path, datagrid_event)
                labels_test = np.ones((datagrid_event.shape[0], 1)) * label_id
                testlabel_save_path = os.path.join(f'./save_processed_dataset/test_dataset', f"{save_prefix}{class_label}_{file_path.split('.')[0]}_label.npy")
                np.save(testlabel_save_path, labels_test)
            else:
                datagrid_event_all_frames_train.append(datagrid_event)
            
            count += 1
            logging.info(f"{file_path} has been processed.")
        
        datagrid_event_all_frames_train = np.concatenate(datagrid_event_all_frames_train, axis=0)
        labels_event_all_frames_train = np.ones((datagrid_event_all_frames_train.shape[0], 1)) * label_id


        if label_id == 0:
            inputs_train = datagrid_event_all_frames_train
            outputs_train = labels_event_all_frames_train

        else:
            inputs_train = np.concatenate([inputs_train, datagrid_event_all_frames_train], axis=0)
            outputs_train = np.concatenate([outputs_train, labels_event_all_frames_train], axis=0)


    np.save(os.path.join(f'./save_processed_dataset/train_dataset', f'{save_prefix}train_inputs-{TIME_WINDOW}.npy'), inputs_train)
    np.save(os.path.join(f'./save_processed_dataset/train_dataset', f'{save_prefix}train_outputs-{TIME_WINDOW}.npy'), outputs_train)


if __name__ == '__main__':
    logging.basicConfig(format='%(asctime)s - %(filename)s[line:%(lineno)d] - %(levelname)s: %(message)s',
                        level=logging.DEBUG,
                        filename='data logging.log',
                        filemode='a')


    curve_file = 'curves_20f_double_fit.npy'

    time_window = TIME_WINDOW * 1e3
    root_path = './../N-Caltech/events_np/'
    process_dataset(root_path)

