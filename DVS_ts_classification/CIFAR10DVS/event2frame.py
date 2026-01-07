import numpy as np
from matplotlib import pyplot as plt
import os
import logging
from global_defines import *


def double_exponential_func(x, A1, tau1, A2, tau2, b):
    vmem = A1 * np.exp(-x/tau1) + A2 * np.exp(-x/tau2) + b
    return vmem

def get_random_params(curves, seed):
    np.random.seed(seed)
    random_index = np.random.randint(0, len(curves))
    random_params = curves[random_index]
    return random_params

def get_single_frame(ts, x, y, p, curves, use_polarity=False):
    td = -(ts - ts.max()) * 1e-6
    data_grid_positive = np.zeros((128, 128))  # 正极性通道
    data_grid_negative = np.zeros((128, 128))  # 负极性通道
    
    for xi, yi, td_i, pi in zip(x, y, td, p):
        seed = xi + 128 * yi
        random_params = get_random_params(curves, seed)
        
        vmem = double_exponential_func(td_i, *random_params) - 0.2

        if use_polarity:
            # 原始逻辑：按极性分到两个通道
            if pi > 0:  # 正极性事件
                data_grid_positive[yi, xi] = vmem
            else:       # 负极性事件
                data_grid_negative[yi, xi] = vmem
        else:
            # 忽略极性：所有事件都写到同一个通道（这里选正通道）
            data_grid_positive[yi, xi] = vmem
            # data_grid_negative 保持为 0

    return data_grid_positive, data_grid_negative


def event2frames(path, time_window, curve_file, max_frames=22, use_polarity=False):
    data = np.load(path)
    ts, x, y, p = data['t'], data['x'], data['y'], data['p']
    ts = ts - np.min(ts)

    curves = np.load(curve_file, allow_pickle=True)

    frame_number = min(int(np.max(ts) // time_window), max_frames)  # frame数不大于22
    datagrid_frame_list_pos = []
    datagrid_frame_list_neg = []
    
    for index in range(frame_number):
        mask = ts // time_window == index
        if not np.any(mask):
            continue
        
        ts_frame  = ts[mask]
        x_frame   = x[mask]
        y_frame   = y[mask]
        p_frame   = p[mask]

        data_grid_pos, data_grid_neg = get_single_frame(
            ts_frame, x_frame, y_frame, p_frame, curves, use_polarity=use_polarity
        )
        datagrid_frame_list_pos.append(data_grid_pos)
        datagrid_frame_list_neg.append(data_grid_neg)

    return np.array(datagrid_frame_list_pos), np.array(datagrid_frame_list_neg)


def process_dataset(root_path, use_polarity=False):
    # ---------- 前缀：seperate_polarity_ 在 doublefit_ 前面 ----------
    parts = []
    if use_polarity:
        parts.append('seperate_polarity')
    parts.append('doublefit')
    save_prefix = '_'.join(parts) + '_'   # 例如：seperate_polarity_doublefit_

    base_dir = '/gpfs1/scratch/hongshang4/CIFAR10DVS/Code/save_processed_dataset'
    train_dir = os.path.join(base_dir, 'train_dataset')
    test_dir  = os.path.join(base_dir, 'test_dataset')
    os.makedirs(train_dir, exist_ok=True)
    os.makedirs(test_dir,  exist_ok=True)

    # ---------- 检查是否已存在训练集 ----------
    output_files = [
        os.path.join(train_dir, f'{save_prefix}train_inputs-{TIME_WINDOW}.npy'),
        os.path.join(train_dir, f'{save_prefix}train_outputs-{TIME_WINDOW}.npy')
    ]
    print(output_files)

    if all(os.path.exists(f) for f in output_files):
        logging.info(f"Files already exist, skipping processing.")
        return

    # 随机数，用来决定 train / test
    r_p = np.random.random(1000)

    classes = sorted(os.listdir(root_path))
    count = 0

    inputs_train = None
    outputs_train = None

    for label_id, class_label in enumerate(classes):
        logging.info(f'The data belonging to label-{label_id} have been processing.')
        dir_path = os.path.join(root_path, class_label)
        file_path_list = sorted(os.listdir(dir_path))

        datagrid_event_all_frames_train = []

        for file_path in file_path_list:
            event_path = os.path.join(dir_path, file_path)

            # 带 use_polarity 的 event2frames
            datagrid_frame_list_pos, datagrid_frame_list_neg = event2frames(
                event_path, TIME_WINDOW * 1e3, curve_file, max_frames=22,
                use_polarity=use_polarity
            )

            if use_polarity:
                # 两个通道 [pos, neg]
                datagrid_event = np.stack(
                    [datagrid_frame_list_pos, datagrid_frame_list_neg], axis=1
                )   # 形状大致：(F, 2, H, W)
            else:
                # 忽略极性：只用一个通道（get_single_frame 已经把所有事件合并到 pos 通道）
                datagrid_event = datagrid_frame_list_pos  # 形状：(F, H, W)

            # 按随机数划分 train / test（约 80 / 20）
            if r_p[count % 1000] > 0.8:
                # ------- 单独保存每个 test 样本 -------
                name_base = f"{save_prefix}{class_label}_{file_path.split('.')[0]}"
                testframe_save_path = os.path.join(test_dir, f"{name_base}.npy")
                np.save(testframe_save_path, datagrid_event)

                labels_test = np.ones((datagrid_event.shape[0], 1)) * label_id
                testlabel_save_path = os.path.join(test_dir, f"{name_base}_label.npy")
                np.save(testlabel_save_path, labels_test)
            else:
                # ------- 先缓存 train，后面再整体拼接 -------
                datagrid_event_all_frames_train.append(datagrid_event)

            count += 1
            logging.info(f"{file_path} has been processed.")

        # 本类所有 train 样本拼成一个大数组
        if len(datagrid_event_all_frames_train) == 0:
            continue

        datagrid_event_all_frames_train = np.concatenate(datagrid_event_all_frames_train, axis=0)
        labels_event_all_frames_train = np.ones(
            (datagrid_event_all_frames_train.shape[0], 1)
        ) * label_id

        if inputs_train is None:
            inputs_train = datagrid_event_all_frames_train
            outputs_train = labels_event_all_frames_train
        else:
            inputs_train = np.concatenate([inputs_train, datagrid_event_all_frames_train], axis=0)
            outputs_train = np.concatenate([outputs_train, labels_event_all_frames_train], axis=0)

    # ---------- 最后一次性保存训练集 ----------
    np.save(os.path.join(train_dir, f'{save_prefix}train_inputs-{TIME_WINDOW}.npy'), inputs_train)
    np.save(os.path.join(train_dir, f'{save_prefix}train_outputs-{TIME_WINDOW}.npy'), outputs_train)



if __name__ == '__main__':
    logging.basicConfig(format='%(asctime)s - %(filename)s[line:%(lineno)d] - %(levelname)s: %(message)s',
                        level=logging.DEBUG,
                        filename='data logging.log',
                        filemode='a')


    curve_file = f'curves_20f_double_fit.npy'

    time_window = TIME_WINDOW * 1e3
    root_path = './../CIFAR10DVS/events_np/'
    process_dataset(root_path, False)

