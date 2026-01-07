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

def get_single_frame(ts, x, y, curves):
    td = -(ts - ts.max()) * 1e-6
    data_grid = np.zeros((128, 128))
    for xi, yi, ti in zip(x, y, td):
        seed = hash((xi, yi)) % (2**32)  # 固定种子
        random_params = get_random_params(curves, seed)
        if fit_curve == 'double':
            vmem = double_exponential_func(ti, *random_params) - 0.2
            data_grid[yi, xi] = vmem
        elif fit_curve == 'single':
            vmem = exponential_func(ti, *random_params) - 0.2
            data_grid[yi, xi] = vmem
    return data_grid

def event2frames(path, time_window, curve_file):
    data = np.load(path)
    ts, x, y, p = data['t'], data['x'], data['y'], data['p']
    ts = ts - np.min(ts)

    curves = np.load(curve_file, allow_pickle=True)
    # random_params = get_random_params(curve_file, seed=0)

    frame_max = int(np.max(ts) // time_window)
    datagrid_frame_list = []
    for index in range(frame_max):
        mask = ts // (time_window) == index
        # 如果当前时间窗口内没有事件（mask全为False），则跳过
        if not np.any(mask):
            continue  # 跳出本次循环，进入下一次迭代
        # 正常处理有事件的帧
        ts_frame, x_frame, y_frame, p_frame = ts[mask], x[mask], y[mask], p[mask]
        data_grid = get_single_frame(ts_frame, x_frame, y_frame, curves)
        datagrid_frame_list.append(data_grid)
        # if index%5 == 1:
        #     plot(data_grid, './Figures-100ms/'+'user29_fluorescent_led_0'+'_'+str(index))
    return np.array(datagrid_frame_list)

# # 1 is for only timesurface
# def process_dataset(root_path, save_prefix):

#     if fit_curve == 'double':
#         save_prefix += 'doublefit_'
#     elif fit_curve == 'single':
#         save_prefix += 'singlefit_'  # default is single fit

#     # check whether files have already exised
#     output_files = [
#         f'{save_prefix}inputs-{TIME_WINDOW}.npy',
#         f'{save_prefix}outputs-{TIME_WINDOW}.npy'
#     ]

#     print(output_files)
#     if all(os.path.exists(f) for f in output_files):
#         logging.info(f"Files already exist, skipping processing.")
#         return

#     labels_count = num_classes
#     for label_id in range(labels_count):
#         logging.info('The data belonging to label-'+str(label_id)+' have been processing.')
#         dir_path = root_path + str(label_id)
#         file_path_list = os.listdir(dir_path)
#         datagrid_event_all_frames = []
#         for file_path in file_path_list:
#             event_path = dir_path + '/' + file_path
#             datagrid_event = event2frames(event_path, time_window, curve_file)
#             datagrid_event_all_frames.append(datagrid_event)
#             # print(file_path + ' has been processed.')
#         datagrid_event_all_frames = np.concatenate(datagrid_event_all_frames)
#         labels_event_all_frames = np.ones((datagrid_event_all_frames.shape[0], 1)) * label_id

#         if label_id == 0:
#             inputs = datagrid_event_all_frames
#             outputs = labels_event_all_frames
#         else:
#             inputs = np.concatenate([inputs, datagrid_event_all_frames], axis=0)
#             outputs = np.concatenate([outputs, labels_event_all_frames], axis=0)

#     np.save(f'{save_prefix}inputs-{TIME_WINDOW}.npy', inputs)
#     np.save(f'{save_prefix}outputs-{TIME_WINDOW}.npy', outputs)

# # 1 is for two channel, one for timesurface, one for count


def process_dataset(root_path, save_prefix=''):
    save_prefix += 'doublefit_'

    # 先看 train 的总文件是否已经存在
    train_inputs_path = os.path.join('./save_processed_dataset/train_dataset',
                                     f'{save_prefix}train_inputs-{TIME_WINDOW}.npy')
    train_outputs_path = os.path.join('./save_processed_dataset/train_dataset',
                                      f'{save_prefix}train_outputs-{TIME_WINDOW}.npy')
    if os.path.exists(train_inputs_path) and os.path.exists(train_outputs_path):
        logging.info("Train files already exist, skipping processing.")
        return

    train_root = os.path.join(root_path, 'train')
    test_root  = os.path.join(root_path, 'test')

    # ==== 1) 处理训练集 ====
    classes = sorted(os.listdir(train_root))
    inputs_train, outputs_train = None, None

    for label_id, class_label in enumerate(classes):
        logging.info(f'Train: label-{label_id} ({class_label}) is being processed.')
        dir_path = os.path.join(train_root, class_label)
        if not os.path.isdir(dir_path):
            continue

        file_path_list = sorted(os.listdir(dir_path))

        datagrid_event_all_frames_train = []

        for file_path in file_path_list:
            event_path = os.path.join(dir_path, file_path)
            datagrid_event = event2frames(event_path, time_window, curve_file)  # 你原来的函数

            datagrid_event_all_frames_train.append(datagrid_event)
            logging.info(f"[TRAIN] {file_path} has been processed.")

        if len(datagrid_event_all_frames_train) == 0:
            continue

        datagrid_event_all_frames_train = np.concatenate(datagrid_event_all_frames_train, axis=0)
        labels_event_all_frames_train = np.ones((datagrid_event_all_frames_train.shape[0], 1)) * label_id

        if label_id == 0 or inputs_train is None:
            inputs_train = datagrid_event_all_frames_train
            outputs_train = labels_event_all_frames_train
        else:
            inputs_train = np.concatenate([inputs_train, datagrid_event_all_frames_train], axis=0)
            outputs_train = np.concatenate([outputs_train, labels_event_all_frames_train], axis=0)

    # 保存训练集
    os.makedirs('./save_processed_dataset/train_dataset', exist_ok=True)
    np.save(train_inputs_path, inputs_train)
    np.save(train_outputs_path, outputs_train)
    logging.info("Train dataset saved.")

    # ==== 2) 处理测试集 ====
    # 测试集沿用你原来“每个样本单独存文件+label”的方式，
    # 只是现在不再随机，而是直接用 test 文件夹里的数据。
    os.makedirs('./save_processed_dataset/test_dataset', exist_ok=True)

    for label_id, class_label in enumerate(classes):
        logging.info(f'Test: label-{label_id} ({class_label}) is being processed.')
        dir_path = os.path.join(test_root, class_label)
        if not os.path.isdir(dir_path):
            continue

        file_path_list = sorted(os.listdir(dir_path))

        for file_path in file_path_list:
            event_path = os.path.join(dir_path, file_path)
            datagrid_event = event2frames(event_path, time_window, curve_file)

            # 保存每个样本的帧
            base_name = f"{save_prefix}{class_label}_{file_path.split('.')[0]}"
            testframe_save_path = os.path.join('./save_processed_dataset/test_dataset',
                                               f"{base_name}.npy")
            np.save(testframe_save_path, datagrid_event)

            # 保存对应标签（和你原来的格式一样：一帧一个label）
            labels_test = np.ones((datagrid_event.shape[0], 1)) * label_id
            testlabel_save_path = os.path.join('./save_processed_dataset/test_dataset',
                                               f"{base_name}_label.npy")
            np.save(testlabel_save_path, labels_test)

            logging.info(f"[TEST] {file_path} has been processed.")



if __name__ == '__main__':
    logging.basicConfig(format='%(asctime)s - %(filename)s[line:%(lineno)d] - %(levelname)s: %(message)s',
                        level=logging.DEBUG,
                        filename='data logging.log',
                        filemode='a')

    curve_file = 'curves_20f_double_fit.npy'

    time_window = TIME_WINDOW * 1e3
    root_path = './../DvsGesture/events_np/'
    process_dataset(root_path)

