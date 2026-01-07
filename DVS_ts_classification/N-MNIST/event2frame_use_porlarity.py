import numpy as np
from matplotlib import pyplot as plt
import os
import logging
from global_defines import *

# 设置全局字体为 Arial
plt.rcParams['font.family'] = 'Arial'

# def plot(data_grid, title):
#     # 创建一个蓝色渐变色的 colormap
#     cmap = plt.get_cmap('Blues')
#     # 旋转图像 90 度（逆时针）
#     data_grid_rotated = np.rot90(data_grid, k=1)  # k=1 表示逆时针旋转

#     # 显示图像
#     plt.figure(figsize=(8, 8))
#     plt.imshow(data_grid_rotated, cmap=cmap, interpolation='nearest', origin='lower', aspect='auto')  # 使用 nearest 插值

#     # 创建颜色条
#     cbar = plt.colorbar(pad=0.01)
#     cbar.set_label('Vmem (V)', fontsize=18)  # 设置颜色条标签的字体大小
#     cbar.ax.tick_params(labelsize=18)

#     # 反转 y 轴
#     plt.gca().invert_yaxis()

#     plt.grid(False)  # 关闭网格

#     # 设置 y 轴范围
#     # plt.ylim(128, 0)  # 只显示 y 轴范围 0 到 80
#     # 设置刻度标签的字体大小
#     plt.tick_params(axis='both', labelsize=18)  # X 和 Y 轴刻度
#     plt.savefig(title + '.png', bbox_inches='tight')  # 保存为新文件
#     plt.close()  # 关闭图像，释放内存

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

def get_single_frame(ts, x, y, curves):
    td = -(ts - ts.max()) * 1e-6
    data_grid = np.zeros((34, 34))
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
    ts_org, x_org, y_org, p = data['t'], data['x'], data['y'], data['p']
    if use_polarity == True:
        mask_p = (p == 1)  
        p, ts, x, y = p[mask_p].reshape(-1, 1), ts_org[mask_p].reshape(-1, 1), x_org[mask_p].reshape(-1, 1), y_org[mask_p].reshape(-1, 1)
    else:
        p, ts, x, y = p, ts_org, x_org, y_org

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


def get_single_frame2(x, y, p):
    # 创建34x34的网格
    data_grid = np.zeros((34, 34))
    # 统计每个位置的事件总数（忽略极性）
    for xi, yi, _ in zip(x, y, p):  # 不使用pi
        data_grid[yi, xi] += 1
    # 归一化到[0,1]范围
    if np.max(data_grid) > 0:  # 避免除以0
        data_grid = data_grid / np.max(data_grid)
    return data_grid


def event2frames2(path, time_window):
    data = np.load(path)
    ts_org, x_org, y_org, p = data['t'], data['x'], data['y'], data['p']
    if use_polarity == True:
        mask_p = (p == 1)  
        p, ts, x, y = p[mask_p].reshape(-1, 1), ts_org[mask_p].reshape(-1, 1), x_org[mask_p].reshape(-1, 1), y_org[mask_p].reshape(-1, 1)
    else:
        p, ts, x, y = p, ts_org, x_org, y_org

    ts = ts - np.min(ts)
    frame_max = int(np.max(ts) // time_window)
    datagrid_frame_list = []
    for index in range(frame_max):
        mask = ts // (time_window) == index
        # 如果当前时间窗口内没有事件（mask全为False），则跳过
        if not np.any(mask):
            continue  # 跳出本次循环，进入下一次迭代
        # 正常处理有事件的帧
        ts_frame, x_frame, y_frame, p_frame = ts[mask], x[mask], y[mask], p[mask]
        data_grid = get_single_frame2(x_frame, y_frame, p_frame)
        datagrid_frame_list.append(data_grid)
    return np.array(datagrid_frame_list)

# 1 is for only timesurface
def process_dataset1 (root_path, save_prefix):

    if fit_curve == 'double':
        save_prefix += 'doublefit_'
    elif fit_curve == 'single':
        save_prefix += 'singlefit_'  # default is single fit

    if use_polarity == True:
        save_suffix = '_two_p'
    elif use_polarity == False:
        save_suffix = '_one_p'  # default is single fit

    # check whether files have already exised
    output_files = [
        f'{save_prefix}inputs-{TIME_WINDOW}{save_suffix}.npy',
        f'{save_prefix}outputs-{TIME_WINDOW}{save_suffix}.npy'
    ]

    print(output_files)
    if all(os.path.exists(f) for f in output_files):
        logging.info(f"Files already exist, skipping processing.")
        return
    
    labels_count = num_classes
    for label_id in range(labels_count):
        logging.info('The data belonging to label-'+str(label_id)+' have been processing.')
        dir_path = root_path + str(label_id)
        file_path_list = os.listdir(dir_path)
        datagrid_event_all_frames = []
        for file_path in file_path_list:
            event_path = dir_path + '/' + file_path
            datagrid_event = event2frames(event_path, time_window, curve_file)
            datagrid_event_all_frames.append(datagrid_event)
            # print(file_path + ' has been processed.')
        datagrid_event_all_frames = np.concatenate(datagrid_event_all_frames)
        labels_event_all_frames = np.ones((datagrid_event_all_frames.shape[0], 1)) * label_id

        if label_id == 0:
            inputs = datagrid_event_all_frames
            outputs = labels_event_all_frames
        else:
            inputs = np.concatenate([inputs, datagrid_event_all_frames], axis=0)
            outputs = np.concatenate([outputs, labels_event_all_frames], axis=0)

    np.save(f'{save_prefix}inputs-{TIME_WINDOW}{save_suffix}.npy', inputs)
    np.save(f'{save_prefix}outputs-{TIME_WINDOW}{save_suffix}.npy', outputs)

# 2 is for two channel, one for timesurface, one for count
def process_dataset2(root_path, save_prefix):
    if use_polarity == True:
        save_suffix = '_two_p'
    elif use_polarity == False:
        save_suffix = '_one_p'  # default is single fit
    
    labels_count = num_classes
    # pdb.set_trace()
    for label_id in range(labels_count):
        logging.info('The data belonging to label-'+str(label_id)+' have been processing.')
        dir_path = root_path + str(label_id)
        # print(os.listdir(dir_path))
        file_path_list = os.listdir(dir_path)
        
        datagrid_event_all_frames = []
        datagrid_count_all_frames = []
        for file_path in file_path_list:
            event_path = dir_path + '/' + file_path
            datagrid_event = event2frames(event_path, time_window, curve_file)
            datagrid_count = event2frames2(event_path, time_window)
            datagrid_event_all_frames.append(datagrid_event)
            datagrid_count_all_frames.append(datagrid_count)
            
            # print(file_path + ' has been processed.')
        datagrid_event_all_frames = np.concatenate(datagrid_event_all_frames)
        datagrid_count_all_frames = np.concatenate(datagrid_count_all_frames)

        double_channel_data_all_frames = np.stack([datagrid_event_all_frames, datagrid_count_all_frames], axis=1)
        labels_event_all_frames = np.ones((datagrid_event_all_frames.shape[0], 1)) * label_id

        if label_id == 0:
            inputs = double_channel_data_all_frames
            outputs = labels_event_all_frames
        else:
            inputs = np.concatenate([inputs, double_channel_data_all_frames], axis=0)
            outputs = np.concatenate([outputs, labels_event_all_frames], axis=0)

    np.save(f'wicnt_{save_prefix}_inputs-{TIME_WINDOW}{save_suffix}.npy', inputs)
    np.save(f'wicnt_{save_prefix}_outputs-{TIME_WINDOW}{save_suffix}.npy', outputs)

if __name__ == '__main__':
    logging.basicConfig(format='%(asctime)s - %(filename)s[line:%(lineno)d] - %(levelname)s: %(message)s',
                        level=logging.DEBUG,
                        filename='data logging.log',
                        filemode='a')

    cap = 20
    if fit_curve == 'single':
        if cap == 10:
            curve_file = 'curves_10f_single_fit.npy'
        elif cap == 20:
            curve_file = 'curves_20f_single_fit.npy'
        else:
            raise "capacitor is wrong"
    elif fit_curve == 'double':
        if cap == 10:
            curve_file = 'curves_10f_double_fit.npy'
        elif cap == 20:
            curve_file = 'curves_20f_double_fit.npy'
        else:
            raise "capacitor is wrong"
    else:
        raise "fit curve value is wrong, see global_defines.py"

    time_window = TIME_WINDOW * 1e3
    root_path = './../N-MNIST/events_np/'
    train_root_path = root_path + 'train/'
    test_root_path = root_path + 'test/'

    process_dataset1(train_root_path, 'train_')
    process_dataset1(test_root_path, 'test_')

    # process_dataset2(train_root_path, 'train_')
    # process_dataset2(test_root_path, 'test_')
