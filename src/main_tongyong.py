#!/usr/bin/env python3
"""
TY 标准脑电预处理
支持 data.bdf+evt.bdf 与 data_raw.fif 两种格式
输入: 原始脑电 .bdf 文件（通过 DAEST_DATA_ROOT 环境变量指定）
"""
import os
import argparse
import copy
import json
from datetime import datetime, timezone
from glob import glob

import numpy as np
import pandas as pd
import mne

from Preprocessing_tongyong import (
    Preprocessing,
    unit_check,
    inter_impedance_inspect,
    data_concat,
    eeg_save,
    channel_modify,
)

parser = argparse.ArgumentParser(description='whether to implement clisa')
parser.add_argument('--clisa-or-not', default='no', type=str,
                    help='implement the clisa preprocessing step, yes or no')
parser.add_argument('--task-type', default='both', type=str,
                    help='which task to process: communication, movie, or both')
parser.add_argument('--no-skip', action='store_true',
                    help='do not skip already processed subjects (reprocess all)')
parser.add_argument('--protocol', choices=('ty', 'rs'), default='ty',
                    help='rs: read EEG/ and 行为数据/ under DAEST_DATA_ROOT and expect 18 communication trials')
args = parser.parse_args()
clisa_or_not = args.clisa_or_not
task_type = args.task_type
skip_processed = not args.no_skip


def _padded_id(subject_id):
    """与 eeg_save 一致的 ID 格式化"""
    s = str(subject_id)
    if len(s) == 1:
        return '00' + s
    if len(s) == 2:
        return '0' + s
    return s


def _output_exists(subject_id, save_dir, clisa_save_dir=None, require_video_ids=False):
    """
    检查该任务是否已有输出（跳过已处理）
    如果 clisa_save_dir 不为 None，则同时检查 CLISA 输出是否存在
    """
    stem = _padded_id(subject_id)
    folders = [save_dir] if clisa_save_dir is None else [save_dir, clisa_save_dir]
    return all(os.path.isfile(os.path.join(folder, stem + '.pkl')) and
               (not require_video_ids or os.path.isfile(os.path.join(folder, stem + '.videos.json')))
               for folder in folders)


def _save_rs_video_ids(subject_id, video_order, save_dir):
    """The RS communication array rows follow these sorted original film IDs."""
    path = os.path.join(save_dir, _padded_id(subject_id) + '.videos.json')
    with open(path, 'w', encoding='utf-8') as stream:
        json.dump(sorted(int(video) for video in video_order), stream)
        stream.write('\n')


def read_video_order_from_csv(questionnaire_dir, subject_id, task_name='exp1'):
    """
    从问卷CSV文件中读取视频播放顺序

    参数:
        questionnaire_dir: 问卷数据根目录
        subject_id: 受试者ID
        task_name: 任务名称 'exp1' (交流) 或 'exp0' (电影)

    返回:
        video_order: 视频播放顺序数组 (videoIndex列)
    """
    subject_questionnaire_dir = os.path.join(questionnaire_dir, str(subject_id))

    if not os.path.exists(subject_questionnaire_dir):
        raise FileNotFoundError(f"Questionnaire directory not found for subject {subject_id}")

    # 查找对应任务的rating.csv文件
    rating_files = glob(os.path.join(subject_questionnaire_dir, f'{task_name}_*_rating.csv'))

    if len(rating_files) != 1:
        raise ValueError(f"Expected one {task_name} rating CSV for subject {subject_id}, found {len(rating_files)}")

    rating_file = rating_files[0]

    # 读取CSV文件
    df = pd.read_csv(rating_file)

    # 获取videoIndex列（第一列）
    if 'videoIndex' not in df.columns:
        raise ValueError(f"videoIndex column not found in {rating_file}")

    video_order = pd.to_numeric(df['videoIndex'], errors='raise').to_numpy(dtype=float)
    if not np.all(np.isfinite(video_order) & (video_order == np.floor(video_order))
                  & (video_order >= 1) & (video_order <= 28)):
        raise ValueError(f"Invalid videoIndex in {rating_file}")
    return video_order.astype(int)


def _get_data_files_in_folder(folder_path):
    """
    获取任务文件夹中的数据文件列表（支持多 BDF 合并）
    优先 data_raw.fif，否则收集 data*.bdf 按名字排序（data.bdf, data.1.bdf, ...）
    """
    fif_path = os.path.join(folder_path, 'data_raw.fif')
    if os.path.exists(fif_path):
        return ['fif', [fif_path]]

    bdf_files = glob(os.path.join(folder_path, 'data*.bdf'))
    bdf_files = [f for f in bdf_files if 'evt' not in os.path.basename(f).lower()]
    # 按 data.bdf, data.1.bdf, data.2.bdf 顺序
    def _bdf_sort_key(p):
        b = os.path.basename(p)
        if b == 'data.bdf':
            return (0,)
        if b.startswith('data.') and b.endswith('.bdf'):
            try:
                n = int(b[5:-4])
                return (1, n)
            except ValueError:
                return (2, b)
        return (2, b)
    bdf_files = sorted(bdf_files, key=_bdf_sort_key)
    if bdf_files:
        return ['bdf', bdf_files]
    return [None, []]


def _get_annotations_from_folder(folder_path, fmt='auto'):
    """从文件夹获取 annotations，支持 BDF 和 FIF 两种格式"""
    fif_path = os.path.join(folder_path, 'data_raw.fif')
    evt_path = os.path.join(folder_path, 'evt.bdf')

    if os.path.exists(fif_path):
        raw = mne.io.read_raw_fif(fif_path, preload=False, verbose=False)
        if raw.annotations is None or len(raw.annotations) == 0:
            raise RuntimeError(f"FIF 文件中无 annotations: {fif_path}")
        return raw.annotations
    if os.path.exists(evt_path):
        return mne.read_annotations(evt_path)
    raise FileNotFoundError(f"未找到事件文件: 需要 data_raw.fif 或 evt.bdf")


def _bdf_header_start(path):
    """Read the whole-second timestamp stored in the BDF file header."""
    with open(path, 'rb') as stream:
        stream.seek(168)
        timestamp = stream.read(16).decode('ascii')
    return datetime.strptime(timestamp, '%d.%m.%y%H.%M.%S').replace(tzinfo=timezone.utc)


def _bdf_segment_layout(raws, evt_path, metadata_path):
    """Map recording-clock intervals to their positions in the joined buffer."""
    nonempty = [(i, raw) for i, raw in enumerate(raws) if raw.n_times > 0]
    if not nonempty:
        raise ValueError("BDF contains no EEG samples")
    fs = nonempty[0][1].info['sfreq']
    if any(raw.info['sfreq'] != fs for _, raw in nonempty):
        raise ValueError("BDF segments have different sampling rates")

    def layout(offsets):
        joined, previous_stop = 0, 0
        result = []
        for seconds, (_, raw) in zip(offsets, nonempty):
            if not np.isfinite(seconds) or seconds < 0:
                raise ValueError("Invalid BDF segment start")
            start = round(seconds * fs)
            if start < previous_stop:
                raise ValueError("BDF segment clocks overlap or repeat")
            end = start + raw.n_times
            result.append((start, end, joined))
            previous_stop = end
            joined += raw.n_times
        return result

    if os.path.isfile(metadata_path):
        try:
            with open(metadata_path, encoding='utf-8-sig') as stream:
                files = json.load(stream)['DataFileInformations']
            if len(files) != len(raws):
                raise ValueError("Metadata does not match the number of BDF files")
            offsets = [float(files[i]['BeginTimeStamp']) / 1000 for i, _ in nonempty]
            return layout(offsets), 'BeginTimeStamp'
        except (KeyError, TypeError, ValueError) as exc:
            print(f"  Warning: cannot use BDF recording metadata: {exc}")

    if len(nonempty) == 1 and nonempty[0][0] == 0 and len(raws) == 1:
        return layout([0]), 'unsplit recording'

    try:
        evt_start = _bdf_header_start(evt_path)
        offsets = [(raw.info['meas_date'] - evt_start).total_seconds() for _, raw in nonempty]
        return layout(offsets), 'BDF header timestamps'
    except (TypeError, ValueError, UnicodeError) as exc:
        raise ValueError("Cannot establish BDF segment timing relative to evt.bdf") from exc


def _map_bdf_tail_ends(onsets, segments, fs):
    """Only map a film end if the entire inclusive 30 s tail is in one segment."""
    original = np.asarray(onsets, dtype=int)
    mapped = np.full(original.shape, -1, dtype=int)
    samples = round(30 * fs)
    for start, end, joined in segments:
        usable = (original - samples >= start) & (original < end)
        mapped[usable] = joined + original[usable] - start
    return mapped


def read_data_new(folder_path):
    """
    读取数据，支持：
    - data_raw.fif（单文件）
    - data.bdf / data.1.bdf / ... 多个 BDF 合并 + evt.bdf
    使用事件标记 21(开始) 22(结束)
    """
    fmt, files = _get_data_files_in_folder(folder_path)
    if not files:
        raise FileNotFoundError(f"未找到数据: {folder_path}")

    segments = None
    if fmt == 'fif':
        rawdata = mne.io.read_raw_fif(files[0], preload=True, verbose=False)
    elif fmt == 'bdf':
        raws = [mne.io.read_raw_bdf(f, preload=False, verbose=False) for f in files]
        segments, clock = _bdf_segment_layout(
            raws, os.path.join(folder_path, 'evt.bdf'),
            os.path.join(folder_path, 'recordInformation.json'),
        )
        nonempty = [raw for raw in raws if raw.n_times > 0]
        rawdata = nonempty[0] if len(nonempty) == 1 else mne.concatenate_raws(nonempty, verbose=False)
        rawdata.load_data()
        print(f"  BDF time alignment: {clock} for {len(nonempty)} nonempty segment(s)")
    else:
        raise FileNotFoundError(f"未找到数据: {folder_path}")

    rawdata, unit = unit_check(rawdata)
    fs = rawdata.info['sfreq']

    ann = _get_annotations_from_folder(folder_path)
    onset_sec = np.array(ann.onset)
    duration_sec = np.array(ann.duration)
    trigger = np.array([str(x) for x in ann.description])
    print(f"  Original trigger events: {np.unique(trigger)}")

    onset = np.array([int(x * fs) for x in onset_sec])
    if segments is not None and len(segments) > 1:
        onset = np.rint(onset_sec * fs).astype(int)
    duration = np.array([int(x * fs) for x in duration_sec])

    trigger, onset, duration, impedance = inter_impedance_inspect(
        trigger, onset, duration
    )

    trigger_numeric = []
    for t in trigger:
        try:
            trigger_numeric.append(int(float(t)))
        except (ValueError, TypeError):
            trigger_numeric.append(-1)
    trigger = np.array(trigger_numeric)
    if segments is not None:
        end_events = trigger == 22
        onset[end_events] = _map_bdf_tail_ends(onset[end_events], segments, fs)

    return trigger, onset, duration, rawdata, [unit, impedance]


def process_single_task(rawdata, trigger, onset, duration, video_order,
                       task_start_event=21, task_end_event=22,
                       task_index=0, clisa_or_not='no', expected_trials=None):
    """
    处理单个任务的数据

    参数:
        rawdata: 原始EEG数据
        trigger: 事件触发器
        onset: 事件开始时间
        duration: 事件持续时间
        video_order: 视频播放顺序
        task_start_event: 任务开始事件 (21)
        task_end_event: 任务结束事件 (22)
        task_index: 任务索引 (0=第一个任务, 1=第二个任务)
        clisa_or_not: 是否处理CLISA数据

    返回:
        eeg_Data_saved: 处理后的EEG数据
        eeg_clisa: CLISA数据 (如果需要)
    """
    # 找到所有21和22的位置
    start_positions = np.where(trigger == task_start_event)[0]
    end_positions = np.where(trigger == task_end_event)[0]

    print(f"  Found {len(start_positions)} start events (21) and {len(end_positions)} end events (22)")

    # 以 event 22 为锚点创建 epoch（tmin=-30, tmax=0），故 21-22 不配对时仍可用 22
    # 如被试19：27个21、28个22（首个21缺失）→ 用28个22创建28个epoch
    if len(start_positions) != len(end_positions):
        print(f"  Warning: 21-22 mismatch, using event 22 as anchor ({len(end_positions)} trials)")

    n_end = len(end_positions)
    if expected_trials is not None:
        if n_end != expected_trials or task_index != 0:
            raise ValueError(f"Expected {expected_trials} end events for this task, found {n_end}")
        pair_start, pair_end = 0, n_end
    elif n_end < 20:
        print(f"  Error: Too few end events ({n_end})")
        return None, None
    elif n_end >= 50:
        if n_end != 56 or task_index not in (0, 1):
            raise ValueError(f"Cannot identify the boundary between two 28-trial tasks from {n_end} end events")
        pair_start, pair_end = task_index * 28, (task_index + 1) * 28
    elif task_index == 0 and n_end <= 28:
        pair_start, pair_end = 0, n_end
    else:
        raise ValueError(f"Cannot identify task {task_index} from {n_end} end events")

    task_end_positions = end_positions[pair_start:pair_end]
    print(f"  Task {task_index}: using event 22 at indices {pair_start}-{pair_end-1} ({len(task_end_positions)} epochs)")
    video_order = np.asarray(video_order)
    if (len(video_order) != len(task_end_positions)
            or len(np.unique(video_order)) != len(video_order)):
        raise ValueError("Cannot bind film IDs: rating order and end events must match without duplicates")
    unrecorded = onset[task_end_positions] < 0
    if np.any(unrecorded):
        raise ValueError(f"Missing recorded samples in the 30 s tail of films {video_order[unrecorded].tolist()}")

    # 为每个21-22对创建epochs
    # 方法：使用event 22，向前取30秒（因为原代码期望30秒数据）
    original_raw = rawdata.copy()

    # 构建只包含当前任务的22事件的events数组
    # MNE 格式: [sample_index, duration_in_samples, event_id]
    # onset 已在 read_data_new 中转为样本数
    task_events_list = []
    for end_pos_idx in task_end_positions:
        sample_idx = int(onset[end_pos_idx])
        duration_samples = int(duration[end_pos_idx])
        task_events_list.append([sample_idx, duration_samples, task_end_event])

    task_events = np.array(task_events_list, dtype=int)

    try:
        # 使用event 22，向前取30秒
        epochs = mne.Epochs(original_raw, task_events, event_id=task_end_event,
                           tmin=-30, tmax=0, preload=True)
        print(f"  Created {len(epochs)} epochs (30s each, ending at event 22)")
    except Exception as e:
        print(f"  Error creating epochs: {e}")
        return None, None

    # MNE selection indexes the original event rows. The output array has no
    # film IDs, so a partial export would shift slots in downstream readers.
    selected = epochs.selection
    missing = np.setdiff1d(np.arange(len(video_order)), selected)
    if missing.size:
        raise ValueError(f"EEG epochs were dropped for films {video_order[missing].tolist()}; task was not saved")

    eeg_Data_saved = None
    eeg_clisa = None if clisa_or_not == 'no' else None

    for index, original_index in enumerate(selected):
        video = video_order[original_index]

        print(f"    Processing video {index+1}/{len(selected)}: videoIndex={video}")

        try:
            # The final 30s trial
            processed_epoch_ = Preprocessing(epochs[index])
            processed_epoch_.down_sample(250)
            processed_epoch_.band_pass_filter(0.05, 47)
            processed_epoch_.bad_channels_interpolate(thresh1=3, proportion=0.3)
            processed_epoch_.eeg_ica()

            if clisa_or_not == 'yes':
                processed_epoch_clisa = copy.deepcopy(processed_epoch_)
                processed_epoch_clisa.band_pass_filter(4, 47)
                processed_epoch_clisa.average_ref()
                eeg_clisa = data_concat(eeg_clisa, processed_epoch_clisa.raw.get_data(), video)

            processed_epoch_.average_ref()

            # Save the data
            eeg_Data_saved = data_concat(eeg_Data_saved, processed_epoch_.raw.get_data(), video)

        except Exception as e:
            raise RuntimeError(f"Error processing film {video}; task was not saved") from e

    return eeg_Data_saved, eeg_clisa


def _count_22_in_folder(folder_path):
    """统计文件夹内事件22数量，支持 BDF 和 FIF"""
    try:
        ann = _get_annotations_from_folder(folder_path)
        return int(np.sum(np.array([str(x) for x in ann.description]) == '22'))
    except Exception:
        return 0


def _has_data_in_folder(folder_path):
    """检查文件夹是否有数据文件（含多 BDF）"""
    if os.path.exists(os.path.join(folder_path, 'data_raw.fif')):
        return True
    bdf_files = [f for f in glob(os.path.join(folder_path, 'data*.bdf'))
                 if 'evt' not in os.path.basename(f).lower()]
    return len(bdf_files) > 0


if __name__ == '__main__':
    # 数据路径（标准脑电）
    DAEST_DATA_ROOT = os.environ.get("DAEST_DATA_ROOT", "")
    if args.protocol == 'rs':
        eeg_data_dir = os.path.join(DAEST_DATA_ROOT, 'EEG')
        questionnaire_dir = os.path.join(DAEST_DATA_ROOT, '行为数据')
    else:
        eeg_data_dir = os.path.join(DAEST_DATA_ROOT, 'data-tongyong/原始数据/脑电近红外/标准脑电')
        questionnaire_dir = os.path.join(DAEST_DATA_ROOT, 'data-tongyong/原始数据/问卷')
    save_dir_base = os.environ.get("DAEST_PREP_ROOT", "./output")

    save_dir_communication = os.path.join(save_dir_base, 'communication')
    save_dir_movie = os.path.join(save_dir_base, 'movie')
    os.makedirs(save_dir_communication, exist_ok=True)
    os.makedirs(save_dir_movie, exist_ok=True)

    if clisa_or_not == 'yes':
        clisa_save_dir_communication = os.path.join(save_dir_base, 'clisa_communication')
        clisa_save_dir_movie = os.path.join(save_dir_base, 'clisa_movie')
        os.makedirs(clisa_save_dir_communication, exist_ok=True)
        os.makedirs(clisa_save_dir_movie, exist_ok=True)
        print('Also do the preprocess for CLISA.')

    subject_dirs = glob(os.path.join(eeg_data_dir, '*'))
    subject_ids = sorted(
        [os.path.basename(d) for d in subject_dirs if os.path.isdir(d)],
        key=lambda x: int(x) if str(x).isdigit() else 9999,
    )
    print(f"找到 {len(subject_ids)} 个受试者")

    # 处理每个受试者
    processed_count = {'communication': 0, 'movie': 0}
    error_count = 0

    for idx, sub in enumerate(subject_ids):

        print(f"\n{'='*80}")
        print(f"[{idx+1}/{len(subject_ids)}] Processing subject: {sub}")
        print('='*80)

        try:
            sub_path = os.path.join(eeg_data_dir, sub)

            # 检查数据结构
            subdirs = [d for d in os.listdir(sub_path) if os.path.isdir(os.path.join(sub_path, d))]

            movie_folder = '观影' if args.protocol == 'rs' and '观影' in subdirs else '电影'
            if '交流' in subdirs or movie_folder in subdirs:
                # 分离文件夹结构
                print(f"  Structure: Separate folders")

                # 处理交流任务
                if '交流' in subdirs and (task_type in ['communication', 'both']):
                    rs_communication = args.protocol == 'rs'
                    clisa_dir = clisa_save_dir_communication if clisa_or_not == 'yes' else None
                    if skip_processed and _output_exists(
                        sub, save_dir_communication, clisa_dir, require_video_ids=rs_communication,
                    ):
                        print(f"\n  Skip Communication (already processed)")
                    else:
                        print(f"\n  Processing Communication task...")
                        comm_path = os.path.join(sub_path, '交流')

                        try:
                            trigger, onset, duration, rawdata, [unit, impedance] = read_data_new(comm_path)
                            video_order = read_video_order_from_csv(questionnaire_dir, sub, 'exp1')

                            eeg_data, eeg_clisa = process_single_task(
                                rawdata, trigger, onset, duration, video_order,
                                task_start_event=21, task_end_event=22, task_index=0,
                                clisa_or_not=clisa_or_not,
                                expected_trials=18 if rs_communication else None,
                            )

                            if eeg_data is not None:
                                try:
                                    sub_num = int(sub)
                                    batch = 1 if sub_num < 100 else 2
                                    eeg_data = channel_modify(eeg_data, batch)
                                    if eeg_clisa is not None:
                                        eeg_clisa = channel_modify(eeg_clisa, batch)
                                except:
                                    if rs_communication:
                                        raise
                                    print(f"  Warning: Cannot determine batch, skipping channel_modify")

                                eeg_save(sub, eeg_data, save_dir_communication)
                                if rs_communication:
                                    _save_rs_video_ids(sub, video_order, save_dir_communication)
                                if eeg_clisa is not None:
                                    eeg_save(sub, eeg_clisa, clisa_save_dir_communication)
                                    if rs_communication:
                                        _save_rs_video_ids(sub, video_order, clisa_save_dir_communication)
                                processed_count['communication'] += 1
                                print(f"  ✓ Communication task saved")

                        except Exception as e:
                            print(f"  ✗ Error processing communication task: {e}")

                # 处理电影任务
                if movie_folder in subdirs and (task_type in ['movie', 'both']):
                    clisa_dir = clisa_save_dir_movie if clisa_or_not == 'yes' else None
                    if skip_processed and _output_exists(sub, save_dir_movie, clisa_dir):
                        print(f"\n  Skip Movie (already processed)")
                    else:
                        print(f"\n  Processing Movie task...")
                        movie_path = os.path.join(sub_path, movie_folder)

                        try:
                            trigger, onset, duration, rawdata, [unit, impedance] = read_data_new(movie_path)
                            video_order = read_video_order_from_csv(questionnaire_dir, sub, 'exp0')

                            eeg_data, eeg_clisa = process_single_task(
                                rawdata, trigger, onset, duration, video_order,
                                task_start_event=21, task_end_event=22, task_index=0,
                                clisa_or_not=clisa_or_not
                            )

                            if eeg_data is not None:
                                try:
                                    sub_num = int(sub)
                                    batch = 1 if sub_num < 100 else 2
                                    eeg_data = channel_modify(eeg_data, batch)
                                    if eeg_clisa is not None:
                                        eeg_clisa = channel_modify(eeg_clisa, batch)
                                except:
                                    print(f"  Warning: Cannot determine batch, skipping channel_modify")

                                eeg_save(sub, eeg_data, save_dir_movie)
                                if eeg_clisa is not None:
                                    eeg_save(sub, eeg_clisa, clisa_save_dir_movie)
                                processed_count['movie'] += 1
                                print(f"  ✓ Movie task saved")

                        except Exception as e:
                            print(f"  ✗ Error processing movie task: {e}")

            elif args.protocol == 'ty' and _has_data_in_folder(sub_path):
                # 单文件结构（根目录有 data.bdf 或 data_raw.fif）
                print(f"  Structure: Single file")

                trigger, onset, duration, rawdata, [unit, impedance] = read_data_new(sub_path)

                event_22_count = np.sum(trigger == 22)
                print(f"  Found {event_22_count} task end events")

                if event_22_count >= 50:
                    # 双任务：第一个是交流，第二个是电影
                    print(f"  Detected dual task in single file")

                    # 处理交流任务
                    if task_type in ['communication', 'both']:
                        clisa_dir = clisa_save_dir_communication if clisa_or_not == 'yes' else None
                        if skip_processed and _output_exists(sub, save_dir_communication, clisa_dir):
                            print(f"\n  Skip Communication (already processed)")
                        else:
                            print(f"\n  Processing Communication task (task 0)...")
                            try:
                                video_order = read_video_order_from_csv(questionnaire_dir, sub, 'exp1')
                                eeg_data, eeg_clisa = process_single_task(
                                    rawdata, trigger, onset, duration, video_order,
                                    task_start_event=21, task_end_event=22, task_index=0,
                                    clisa_or_not=clisa_or_not
                                )

                                if eeg_data is not None:
                                    try:
                                        sub_num = int(sub)
                                        batch = 1 if sub_num < 100 else 2
                                        eeg_data = channel_modify(eeg_data, batch)
                                        if eeg_clisa is not None:
                                            eeg_clisa = channel_modify(eeg_clisa, batch)
                                    except:
                                        pass

                                    eeg_save(sub, eeg_data, save_dir_communication)
                                    if eeg_clisa is not None:
                                        eeg_save(sub, eeg_clisa, clisa_save_dir_communication)
                                    processed_count['communication'] += 1
                                    print(f"  ✓ Communication task saved")
                            except Exception as e:
                                print(f"  ✗ Error processing communication task: {e}")

                    # 处理电影任务
                    if task_type in ['movie', 'both']:
                        clisa_dir = clisa_save_dir_movie if clisa_or_not == 'yes' else None
                        if skip_processed and _output_exists(sub, save_dir_movie, clisa_dir):
                            print(f"\n  Skip Movie (already processed)")
                        else:
                            print(f"\n  Processing Movie task (task 1)...")
                            try:
                                video_order = read_video_order_from_csv(questionnaire_dir, sub, 'exp0')
                                eeg_data, eeg_clisa = process_single_task(
                                    rawdata, trigger, onset, duration, video_order,
                                    task_start_event=21, task_end_event=22, task_index=1,
                                    clisa_or_not=clisa_or_not
                                )

                                if eeg_data is not None:
                                    try:
                                        sub_num = int(sub)
                                        batch = 1 if sub_num < 100 else 2
                                        eeg_data = channel_modify(eeg_data, batch)
                                        if eeg_clisa is not None:
                                            eeg_clisa = channel_modify(eeg_clisa, batch)
                                    except:
                                        pass

                                    eeg_save(sub, eeg_data, save_dir_movie)
                                    if eeg_clisa is not None:
                                        eeg_save(sub, eeg_clisa, clisa_save_dir_movie)
                                    processed_count['movie'] += 1
                                    print(f"  ✓ Movie task saved")
                            except Exception as e:
                                print(f"  ✗ Error processing movie task: {e}")

                elif 20 <= event_22_count < 50:
                    # 单任务（约28个视频，假设是交流任务）
                    if task_type in ['communication', 'both']:
                        clisa_dir = clisa_save_dir_communication if clisa_or_not == 'yes' else None
                        if skip_processed and _output_exists(sub, save_dir_communication, clisa_dir):
                            print(f"\n  Skip single task (already processed)")
                        else:
                            print(f"\n  Processing single task (assumed communication)...")
                            try:
                                video_order = read_video_order_from_csv(questionnaire_dir, sub, 'exp1')
                                eeg_data, eeg_clisa = process_single_task(
                                    rawdata, trigger, onset, duration, video_order,
                                    task_start_event=21, task_end_event=22, task_index=0,
                                    clisa_or_not=clisa_or_not
                                )

                                if eeg_data is not None:
                                    try:
                                        sub_num = int(sub)
                                        batch = 1 if sub_num < 100 else 2
                                        eeg_data = channel_modify(eeg_data, batch)
                                        if eeg_clisa is not None:
                                            eeg_clisa = channel_modify(eeg_clisa, batch)
                                    except:
                                        pass

                                    eeg_save(sub, eeg_data, save_dir_communication)
                                    if eeg_clisa is not None:
                                        eeg_save(sub, eeg_clisa, clisa_save_dir_communication)
                                    processed_count['communication'] += 1
                                    print(f"  ✓ Communication task saved")
                            except Exception as e:
                                print(f"  ✗ Error processing communication task: {e}")

            else:
                print(f"  Skip: 无有效数据结构")

        except Exception as e:
            print(f"  ✗ Error processing subject {sub}: {str(e)}")
            error_count += 1
            continue

    print(f"\n{'='*80}")
    print("处理完成!")
    print(f"{'='*80}")
    print(f"成功处理:")
    print(f"  交流任务: {processed_count['communication']} 个受试者")
    print(f"  电影任务: {processed_count['movie']} 个受试者")
    print(f"错误: {error_count} 个受试者")
    print(f"\n输出目录:")
    print(f"  交流任务: {save_dir_communication}")
    print(f"  电影任务: {save_dir_movie}")
    print('='*80)
