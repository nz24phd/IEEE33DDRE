import os
import sys
import yaml
import json
import torch
import random
import warnings
import importlib
import numpy as np
import pandas as pd
from datetime import datetime, timedelta

def load_yaml_config(path):
    with open(path) as f:
        config = yaml.full_load(f)
    return config

def save_config_to_yaml(config, path):
    assert path.endswith('.yaml')
    with open(path, 'w') as f:
        f.write(yaml.dump(config))
        f.close()

def save_dict_to_json(d, path, indent=None):
    json.dump(d, open(path, 'w'), indent=indent)

def load_dict_from_json(path):
    return json.load(open(path, 'r'))

def write_args(args, path):
    args_dict = dict((name, getattr(args, name)) for name in dir(args)if not name.startswith('_'))
    with open(path, 'a') as args_file:
        args_file.write('==> torch version: {}\n'.format(torch.__version__))
        args_file.write('==> cudnn version: {}\n'.format(torch.backends.cudnn.version()))
        args_file.write('==> Cmd:\n')
        args_file.write(str(sys.argv))
        args_file.write('\n==> args:\n')
        for k, v in sorted(args_dict.items()):
            args_file.write('  %s: %s\n' % (str(k), str(v)))
        args_file.close()

def seed_everything(seed, cudnn_deterministic=False):
    """
    Function that sets seed for pseudo-random number generators in:
    pytorch, numpy, python.random
    
    Args:
        seed: the integer value seed for global random state
    """
    if seed is not None:
        print(f"Global seed set to {seed}")
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = False

    if cudnn_deterministic:
        torch.backends.cudnn.deterministic = True
        warnings.warn('You have chosen to seed training. '
                      'This will turn on the CUDNN deterministic setting, '
                      'which can slow down your training considerably! '
                      'You may see unexpected behavior when restarting '
                      'from checkpoints.')

def merge_opts_to_config(config, opts):
    def modify_dict(c, nl, v):
        if len(nl) == 1:
            c[nl[0]] = type(c[nl[0]])(v)
        else:
            # print(nl)
            c[nl[0]] = modify_dict(c[nl[0]], nl[1:], v)
        return c

    if opts is not None and len(opts) > 0:
        assert len(opts) % 2 == 0, "each opts should be given by the name and values! The length shall be even number!"
        for i in range(len(opts) // 2):
            name = opts[2*i]
            value = opts[2*i+1]
            config = modify_dict(config, name.split('.'), value)
    return config 

def modify_config_for_debug(config):
    config['dataloader']['num_workers'] = 0
    config['dataloader']['batch_size'] = 1
    return config

def get_model_parameters_info(model):
    # for mn, m in model.named_modules():
    parameters = {'overall': {'trainable': 0, 'non_trainable': 0, 'total': 0}}
    for child_name, child_module in model.named_children():
        parameters[child_name] = {'trainable': 0, 'non_trainable': 0}
        for pn, p in child_module.named_parameters():
            if p.requires_grad:
                parameters[child_name]['trainable'] += p.numel()
            else:
                parameters[child_name]['non_trainable'] += p.numel()
        parameters[child_name]['total'] = parameters[child_name]['trainable'] + parameters[child_name]['non_trainable']
        
        parameters['overall']['trainable'] += parameters[child_name]['trainable']
        parameters['overall']['non_trainable'] += parameters[child_name]['non_trainable']
        parameters['overall']['total'] += parameters[child_name]['total']
    
    # format the numbers
    def format_number(num):
        K = 2**10
        M = 2**20
        G = 2**30
        if num > G: # K
            uint = 'G'
            num = round(float(num)/G, 2)
        elif num > M:
            uint = 'M'
            num = round(float(num)/M, 2)
        elif num > K:
            uint = 'K'
            num = round(float(num)/K, 2)
        else:
            uint = ''
        
        return '{}{}'.format(num, uint)
    
    def format_dict(d):
        for k, v in d.items():
            if isinstance(v, dict):
                format_dict(v)
            else:
                d[k] = format_number(v)
    
    format_dict(parameters)
    return parameters

def format_seconds(seconds):
    h = int(seconds // 3600)
    m = int(seconds // 60 - h * 60)
    s = int(seconds % 60)

    d = int(h // 24)
    h = h - d * 24

    if d == 0:
        if h == 0:
            if m == 0:
                ft = '{:02d}s'.format(s)
            else:
                ft = '{:02d}m:{:02d}s'.format(m, s)
        else:
           ft = '{:02d}h:{:02d}m:{:02d}s'.format(h, m, s)
 
    else:
        ft = '{:d}d:{:02d}h:{:02d}m:{:02d}s'.format(d, h, m, s)

    return ft

def instantiate_from_config(config):
    if config is None:
        return None
    if not "target" in config:
        raise KeyError("Expected key `target` to instantiate.")
    module, cls = config["target"].rsplit(".", 1)
    cls = getattr(importlib.import_module(module, package=None), cls)
    return cls(**config.get("params", dict()))

def class_from_string(class_name):
    module, cls = class_name.rsplit(".", 1)
    cls = getattr(importlib.import_module(module, package=None), cls)
    return cls

def get_all_file(dir, end_with='.h5'):
    if isinstance(end_with, str):
        end_with = [end_with]
    filenames = []
    for root, dirs, files in os.walk(dir):
        for f in files:
            for ew in end_with:
                if f.endswith(ew):
                    filenames.append(os.path.join(root, f))
                    break
    return filenames

def get_sub_dirs(dir, abs=True):
    sub_dirs = os.listdir(dir)
    if abs:
        sub_dirs = [os.path.join(dir, s) for s in sub_dirs]
    return sub_dirs

def get_model_buffer(model):
    state_dict = model.state_dict()
    buffers_ = {}
    params_ = {n: p for n, p in model.named_parameters()}

    for k in state_dict:
        if k not in params_:
            buffers_[k] = state_dict[k]
    return buffers_

def save_wind(sample):

    num_days = 365
    points_per_day = 96
    total_points = num_days * points_per_day  # 35040 points

    start_time = pd.Timestamp('2022-07-01 00:00:00')
    timestamp = pd.date_range(
        start=start_time,
        periods=total_points,
        freq='15T'
    )

    wind_power = sample[:num_days, :, 0].flatten()

    assert len(timestamp) == len(wind_power) == total_points, \
        f"got different length: timestamp={len(timestamp)}, wind_power={len(wind_power)}, expected={total_points}"

    # DataFrame
    fake_df_1 = pd.DataFrame({
        'timestamp': timestamp,
        'wind_power': wind_power
    })

    df_shifted = fake_df_1.copy()
    df_shifted['timestamp'] = pd.to_datetime(df_shifted['timestamp'])

    df_shifted['timestamp'] = df_shifted['timestamp'] + pd.DateOffset(months=8)
    original_start = fake_df_1['timestamp'].min()
    original_end = fake_df_1['timestamp'].max()
    shifted_start = df_shifted['timestamp'].min()
    shifted_end = df_shifted['timestamp'].max()
    year_diff = shifted_start.year - original_start.year

    if year_diff != 0:
        df_shifted['timestamp'] = df_shifted['timestamp'] - pd.DateOffset(years=year_diff)

    df_shifted = df_shifted.sort_values('timestamp').reset_index(drop=True)

    df_copy = df_shifted.copy()
    df_copy['timestamp'] = pd.to_datetime(df_copy['timestamp'])

    mask_early_2022 = (
            (df_copy['timestamp'].dt.year == 2022) &
            (df_copy['timestamp'].dt.month >= 3) &
            (df_copy['timestamp'].dt.month <= 6)
    )

    mask_keep = (
            ((df_copy['timestamp'].dt.year == 2022) & (df_copy['timestamp'].dt.month >= 7)) |
            ((df_copy['timestamp'].dt.year == 2023) & (df_copy['timestamp'].dt.month <= 2))
    )

    data_to_move = df_copy[mask_early_2022].copy()
    data_to_keep = df_copy[mask_keep].copy()
    data_to_move['timestamp'] = data_to_move['timestamp'] + pd.DateOffset(years=1)

    df_final = pd.concat([data_to_keep, data_to_move], ignore_index=True)
    df_final = df_final.sort_values('timestamp').reset_index(drop=True)

    return df_final

def save_solar(sample):

    num_days = 365
    points_per_day = 96
    total_points = num_days * points_per_day  # 35040 points
    tempdf = pd.read_csv('./Data/datasets/temp.csv')
    start_time = pd.Timestamp('2022-07-01 00:00:00')
    timestamp = pd.date_range(
        start=start_time,
        periods=total_points,
        freq='15T'
    )

    solar_power = sample[:num_days, :, 0].flatten()

    assert len(timestamp) == len(solar_power) == total_points, \
        f"got different length: timestamp={len(timestamp)}, wind_power={len(solar_power)}, expected={total_points}"

    # DataFrame
    fake_df_1 = pd.DataFrame({
        'timestamp': timestamp,
        'wind_power': solar_power
    })

    df_shifted = fake_df_1.copy()
    df_shifted['timestamp'] = pd.to_datetime(df_shifted['timestamp'])

    df_shifted['timestamp'] = df_shifted['timestamp'] + pd.DateOffset(months=8)
    original_start = fake_df_1['timestamp'].min()
    original_end = fake_df_1['timestamp'].max()
    shifted_start = df_shifted['timestamp'].min()
    shifted_end = df_shifted['timestamp'].max()
    year_diff = shifted_start.year - original_start.year

    if year_diff != 0:
        df_shifted['timestamp'] = df_shifted['timestamp'] - pd.DateOffset(years=year_diff)

    df_shifted = df_shifted.sort_values('timestamp').reset_index(drop=True)

    df_copy = df_shifted.copy()
    df_copy['timestamp'] = pd.to_datetime(df_copy['timestamp'])

    mask_early_2022 = (
            (df_copy['timestamp'].dt.year == 2022) &
            (df_copy['timestamp'].dt.month >= 3) &
            (df_copy['timestamp'].dt.month <= 6)
    )

    mask_keep = (
            ((df_copy['timestamp'].dt.year == 2022) & (df_copy['timestamp'].dt.month >= 7)) |
            ((df_copy['timestamp'].dt.year == 2023) & (df_copy['timestamp'].dt.month <= 2))
    )

    data_to_move = df_copy[mask_early_2022].copy()
    data_to_keep = df_copy[mask_keep].copy()
    data_to_move['timestamp'] = data_to_move['timestamp'] + pd.DateOffset(years=1)

    df_final = pd.concat([data_to_keep, data_to_move], ignore_index=True)
    if np.max(np.array(df_final.iloc[:96,1])) ==0:
        df_final = df_final.sort_values('timestamp').reset_index(drop=True)
    else:
        df_final = tempdf
        os.remove('./Data/datasets/temp.csv')

    return df_final


def solar_process(solace_15m, type=1):
    from datetime import datetime, timedelta
    def analyze_monthly_generation_periods(solace_15m, power_threshold=0.005):
        def round_to_quarter_hour(hour, minute):
            rounded_minute = round(minute / 15) * 15

            if rounded_minute == 60:
                hour += 1
                rounded_minute = 0
            return hour, int(rounded_minute)

        df = solace_15m.copy()
        df['timestamp'] = pd.to_datetime(df['timestamp'])
        df['date'] = df['timestamp'].dt.date
        df['time'] = df['timestamp'].dt.time
        df['hour'] = df['timestamp'].dt.hour
        df['minute'] = df['timestamp'].dt.minute
        df['month'] = df['timestamp'].dt.month
        df['time_decimal'] = df['hour'] + df['minute'] / 60.0
        df['has_generation'] = df['OT'] > power_threshold

        monthly_periods = []
        month_names = ['7月', '8月', '9月', '10月', '11月', '12月',
                       '1月', '2月', '3月', '4月', '5月', '6月']

        for i, month_num in enumerate([7, 8, 9, 10, 11, 12, 1, 2, 3, 4, 5, 6]):
            if month_num <= 6:
                month_data = df[(df['month'] == month_num) & (df['timestamp'].dt.year == 2023)]
            else:
                month_data = df[(df['month'] == month_num) & (df['timestamp'].dt.year == 2022)]

            if len(month_data) == 0:
                monthly_periods.append(['non', 'non'])
                continue

            daily_periods = []

            for date, day_data in month_data.groupby('date'):
                generation_data = day_data[day_data['has_generation']]

                if len(generation_data) > 0:
                    start_time = generation_data['time_decimal'].min()
                    end_time = generation_data['time_decimal'].max()
                    daily_periods.append([start_time, end_time])

            if len(daily_periods) > 0:
                start_times = [period[0] for period in daily_periods]
                end_times = [period[1] for period in daily_periods]
                avg_start = np.mean(start_times)
                avg_end = np.mean(end_times)
                start_hour = int(avg_start)
                start_minute = (avg_start - start_hour) * 60
                end_hour = int(avg_end)
                end_minute = (avg_end - end_hour) * 60
                start_hour_rounded, start_minute_rounded = round_to_quarter_hour(start_hour, start_minute)
                end_hour_rounded, end_minute_rounded = round_to_quarter_hour(end_hour, end_minute)
                start_hour_rounded = start_hour_rounded % 24
                end_hour_rounded = end_hour_rounded % 24
                start_str = f"{start_hour_rounded:02d}:{start_minute_rounded:02d}"
                end_str = f"{end_hour_rounded:02d}:{end_minute_rounded:02d}"
                monthly_periods.append([start_str, end_str])

            else:
                monthly_periods.append(['non', 'non'])

        return monthly_periods

    monthly_periods = analyze_monthly_generation_periods(solace_15m)

    def extract_baseline_profiles(processed_15m, monthly_periods):
        def classify_daily_weather(day_data, generation_period):
            if generation_period == ['non', 'non']:
                return 'rainy'

            daily_total = day_data['OT'].sum()
            generation_data = day_data[day_data['OT'] > 0.001]
            if len(generation_data) == 0:
                return 'rainy'

            avg_power = generation_data['OT'].mean()
            max_power = day_data['OT'].max()
            sharpness = max_power / avg_power if avg_power > 0 else 0

            if daily_total < 2.0:
                return 'rainy'
            elif daily_total < 8.0 or sharpness < 2.0:
                return 'cloudy'
            else:
                return 'sunny'

        def create_time_grid(start_time_str, end_time_str):
            if start_time_str == 'non' or end_time_str == 'non':
                return []

            start_hour, start_min = map(int, start_time_str.split(':'))
            end_hour, end_min = map(int, end_time_str.split(':'))
            start_decimal = start_hour + start_min / 60.0
            end_decimal = end_hour + end_min / 60.0

            time_points = []
            current = start_decimal
            while current <= end_decimal:
                hour = int(current)
                minute = int((current - hour) * 60)
                minute = round(minute / 15) * 15
                if minute == 60:
                    hour += 1
                    minute = 0
                time_points.append(hour + minute / 60.0)
                current += 0.25

            return sorted(list(set(time_points)))

        df = processed_15m.copy()
        df['timestamp'] = pd.to_datetime(df['timestamp'])
        df['date'] = df['timestamp'].dt.date
        df['hour'] = df['timestamp'].dt.hour
        df['minute'] = df['timestamp'].dt.minute
        df['month'] = df['timestamp'].dt.month
        df['time_decimal'] = df['hour'] + df['minute'] / 60.0
        baseline_profiles = {}
        weather_stats = {}
        month_names = ['7月', '8月', '9月', '10月', '11月', '12月',
                       '1月', '2月', '3月', '4月', '5月', '6月']

        for i, month_num in enumerate([7, 8, 9, 10, 11, 12, 1, 2, 3, 4, 5, 6]):
            month_name = month_names[i]
            generation_period = monthly_periods[i]

            if month_num <= 6:
                month_data = df[(df['month'] == month_num) & (df['timestamp'].dt.year == 2023)]
            else:
                month_data = df[(df['month'] == month_num) & (df['timestamp'].dt.year == 2022)]

            if len(month_data) == 0:
                print(f"  {month_name}: non")
                continue

            time_grid = create_time_grid(generation_period[0], generation_period[1])
            if not time_grid:
                print(f"  {month_name}: no generation")
                continue

            daily_weather = {}
            daily_profiles = {'sunny': [], 'cloudy': [], 'rainy': []}

            for date, day_data in month_data.groupby('date'):
                weather_type = classify_daily_weather(day_data, generation_period)
                daily_weather[date] = weather_type

                day_profile = []
                for time_point in time_grid:
                    closest_data = day_data[abs(day_data['time_decimal'] - time_point) < 0.126]  # 7.5分钟容差
                    if len(closest_data) > 0:
                        power_value = closest_data['OT'].iloc[0]
                    else:
                        power_value = 0.0
                    day_profile.append(power_value)
                daily_profiles[weather_type].append(day_profile)

            weather_counts = {weather: len(profiles) for weather, profiles in daily_profiles.items()}
            weather_stats[month_name] = weather_counts

            baseline_methods = {}

            if daily_profiles['sunny']:
                sunny_profiles = np.array(daily_profiles['sunny'])
                baseline_methods['sunny_mean'] = np.mean(sunny_profiles, axis=0)

            if any(daily_profiles.values()):
                all_profiles = []
                for profiles in daily_profiles.values():
                    all_profiles.extend(profiles)
                if all_profiles:
                    all_profiles_array = np.array(all_profiles)
                    baseline_methods['percentile_90'] = np.percentile(all_profiles_array, 90, axis=0)

            all_days_with_total = []
            for weather_type, profiles in daily_profiles.items():
                for profile in profiles:
                    daily_total = sum(profile)
                    all_days_with_total.append((daily_total, profile))

            if all_days_with_total:
                all_days_with_total.sort(key=lambda x: x[0], reverse=True)
                top_30_percent = int(len(all_days_with_total) * 0.3) or 1
                top_profiles = [profile for _, profile in all_days_with_total[:top_30_percent]]
                baseline_methods['top_30_percent'] = np.mean(top_profiles, axis=0)

            if 'sunny_mean' in baseline_methods and weather_counts['sunny'] >= 5:
                best_baseline = baseline_methods['sunny_mean']
                method_used = 'sunny_mean'
            elif 'percentile_90' in baseline_methods:
                best_baseline = baseline_methods['percentile_90']
                method_used = 'percentile_90'
            elif 'top_30_percent' in baseline_methods:
                best_baseline = baseline_methods['top_30_percent']
                method_used = 'top_30_percent'
            else:
                print(f"  {month_name}: baseline extract fail")
                continue

            weather_coefficients = {}
            if 'sunny_mean' in baseline_methods:
                sunny_baseline = baseline_methods['sunny_mean']
                baseline_peak = max(sunny_baseline) if sunny_baseline.size > 0 else 1.0

                for weather_type in ['sunny', 'cloudy', 'rainy']:
                    if daily_profiles[weather_type]:
                        weather_profiles = np.array(daily_profiles[weather_type])
                        weather_mean = np.mean(weather_profiles, axis=0)
                        weather_peak = max(weather_mean) if weather_mean.size > 0 else 0.0
                        coefficient = weather_peak / baseline_peak if baseline_peak > 0 else 0.0
                        weather_coefficients[weather_type] = coefficient
                    else:
                        weather_coefficients[weather_type] = 0.0
            else:
                weather_coefficients = {'sunny': 1.0, 'cloudy': 0.6, 'rainy': 0.2}

            baseline_profiles[month_name] = {
                'time_grid': time_grid,
                'baseline': best_baseline.tolist(),
                'method_used': method_used,
                'weather_coefficients': weather_coefficients,
                'all_methods': {k: v.tolist() for k, v in baseline_methods.items()}
            }

        return baseline_profiles, weather_stats

    baseline_profiles, weather_stats = extract_baseline_profiles(solace_15m, monthly_periods)

    def get_baseline_data(baseline_profiles, month_name, weather_type='sunny'):
        if month_name not in baseline_profiles:
            print(f"no{month_name}baseline")
            return None, None, None

        profile_data = baseline_profiles[month_name]
        time_grid = profile_data['time_grid']
        baseline = profile_data['baseline']
        weather_coeffs = profile_data['weather_coefficients']

        if weather_type in weather_coeffs:
            coefficient = weather_coeffs[weather_type]
        else:
            print(f"unknown type: {weather_type}")
            coefficient = 1.0

        power_values = [power * coefficient for power in baseline]

        time_strings = []
        for time_point in time_grid:
            hour = int(time_point)
            minute = int((time_point - hour) * 60)
            time_strings.append(f"{hour:02d}:{minute:02d}")

        return time_grid, power_values, time_strings

    time_grid, power_values, time_strings = get_baseline_data(baseline_profiles, '7月', 'sunny')

    expert_rainy_coeffs = {
        '7月': 0.121,
        '8月': 0.125,
        '9月': 0.125,
        '10月': 0.102,
        '11月': 0.118,
        '12月': 0.051,
        '1月': 0.036,
        '2月': 0.047,
        '3月': 0.083,
        '4月': 0.128,
        '5月': 0.121,
        '6月': 0.122
    }
    for month_name, profile_data in baseline_profiles.items():
        old_rainy_coeff = profile_data['weather_coefficients']['rainy']
    for month_name, new_coeff in expert_rainy_coeffs.items():
        if month_name in baseline_profiles:
            baseline_profiles[month_name]['weather_coefficients']['rainy'] = new_coeff
        else:
            print()
    for month_name, profile_data in baseline_profiles.items():
        new_rainy_coeff = profile_data['weather_coefficients']['rainy']
        expert_coeff = expert_rainy_coeffs.get(month_name, "N/A")

    def generate_noise(baseline_profiles, month_name, noise_type='sunny_clear', smoothness=0.7, seed=None):
        if seed is not None:
            np.random.seed(seed)

        if month_name not in baseline_profiles:
            print(f"no{month_name}baseline")
            return None, None, None

        profile_data = baseline_profiles[month_name]
        time_grid = profile_data['time_grid']
        num_points = len(time_grid)

        if num_points == 0:
            return [], [], []

        noise_params = {
            'sunny_clear': {
                'range': [-0.10, 0.02],
                'bias': -0.020,
                'variance': 0.03,
                'description': 'sunny_clear'
            },
            'sunny_cloudy': {
                'range': [-0.20, 0.02],
                'bias': -0.09,
                'variance': 0.05,
                'description': 'sunny_cloudy'
            },
            'cloudy': {
                'range': [-0.1, 0.01],
                'bias': -0.045,
                'variance': 0.03,
                'description': 'cloudy'
            },
            'rainy': {
                'range': [-0.08, 0.005],
                'bias': -0.03,
                'variance': 0.01,
                'description': 'rainy'
            }
        }

        if noise_type not in noise_params:
            print(f"unknown type: {noise_type}")
            print(f"choice: {list(noise_params.keys())}")
            return None, None, None

        params = noise_params[noise_type]

        raw_noise = np.random.normal(params['bias'], params['variance'], num_points)

        if smoothness > 0 and num_points > 1:
            window_size = max(1, int(num_points * smoothness * 0.1))
            if window_size > 1:
                kernel = np.ones(window_size) / window_size
                raw_noise = np.convolve(raw_noise, kernel, mode='same')
        noise_percentages = np.clip(raw_noise, params['range'][0], params['range'][1])
        noise_coefficients = 1 + noise_percentages
        noise_coefficients = np.maximum(noise_coefficients, 0.0)

        return time_grid, noise_percentages.tolist(), noise_coefficients.tolist()

    def apply_noise_to_baseline(baseline_profiles, month_name, weather_type='sunny', noise_type='sunny_clear',
                                seed=None):
        time_grid, baseline_power, time_strings = get_baseline_data(baseline_profiles, month_name, weather_type)

        if time_grid is None:
            return None, None, None, None

        _, noise_percentages, noise_coefficients = generate_noise(baseline_profiles, month_name, noise_type, seed=seed)

        if noise_coefficients is None:
            return None, None, None, None

        if seed is not None:
            np.random.seed(seed + 1000)

        fluctuation_ranges = {
            'sunny': [0.9, 1.0],
            'cloudy': [0.8, 1.2],
            'rainy': [0.7, 1.0]
        }

        if weather_type in fluctuation_ranges:
            min_factor, max_factor = fluctuation_ranges[weather_type]
        else:
            print(f"unknown type {weather_type}, use default")
            min_factor, max_factor = 0.9, 1.0

        fluctuation_factor = np.random.uniform(min_factor, max_factor)
        fluctuated_baseline = [baseline * fluctuation_factor for baseline in baseline_power]
        synthetic_power = [baseline * coeff for baseline, coeff in zip(fluctuated_baseline, noise_coefficients)]

        noise_info = {
            'baseline_weather': weather_type,
            'noise_type': noise_type,
            'noise_percentages': noise_percentages,
            'fluctuation_factor': fluctuation_factor,
            'peak_original_baseline': max(baseline_power),
            'peak_fluctuated_baseline': max(fluctuated_baseline),
            'peak_synthetic': max(synthetic_power),
            'baseline_fluctuation': (fluctuation_factor - 1) * 100,
            'final_change_factor': max(synthetic_power) / max(baseline_power) if max(baseline_power) > 0 else 1.0
        }

        return time_grid, synthetic_power, time_strings, noise_info

    def generate_daily_synthetic_data(baseline_profiles, month_name, weather_type='sunny', noise_type='sunny_clear',
                                      num_days=30, seed=None):
        full_time_grid = []
        full_time_strings = []
        for hour in range(24):
            for minute in [0, 15, 30, 45]:
                time_decimal = hour + minute / 60.0
                time_string = f"{hour:02d}:{minute:02d}"
                full_time_grid.append(time_decimal)
                full_time_strings.append(time_string)

        daily_data = []

        for day in range(num_days):
            day_seed = seed + day if seed is not None else None
            generation_time_grid, synthetic_power, generation_time_strings, noise_info = apply_noise_to_baseline(
                baseline_profiles, month_name, weather_type, noise_type, day_seed
            )

            if synthetic_power is None:
                continue

            full_day_power = [0.0] * len(full_time_grid)

            for gen_time, gen_power in zip(generation_time_grid, synthetic_power):
                for i, full_time in enumerate(full_time_grid):
                    if abs(full_time - gen_time) < 0.01:
                        full_day_power[i] = gen_power
                        break

            daily_data.append({
                'day': day + 1,
                'time_grid': full_time_grid.copy(),
                'power': full_day_power.copy(),
                'time_strings': full_time_strings.copy(),
                'generation_period': {
                    'start_time': generation_time_strings[0] if generation_time_strings else '无',
                    'end_time': generation_time_strings[-1] if generation_time_strings else '无',
                    'generation_points': len(synthetic_power)
                },
                'noise_info': noise_info
            })

        return daily_data

    def generate_annual_synthetic_data(baseline_profiles, climate_type=1, year=2022, seed=None):
        if seed is not None:
            np.random.seed(seed)

        climate_configs = {
            0: {
                'name': 'Tropical Monsoon Climate',
                'base_ratios': {'sunny': 0.77, 'cloudy': 0.125, 'rainy': 0.105},
                'summer_rain_boost': 0.15,
                'winter_dry': False,
                'sunny_cloud_ratio': {'clear': 0.3, 'cloudy': 0.7},
                'seasonal_months': {'summer': [6, 7, 8, 9], 'winter': [12, 1, 2, 3]}
            },
            1: {
                'name': 'Subtropical Monsoon Climate',
                'base_ratios': {'sunny': 0.67, 'cloudy': 0.175, 'rainy': 0.155},
                'summer_rain_boost': 0.095,
                'winter_dry': False,
                'sunny_cloud_ratio': {'clear': 0.5, 'cloudy': 0.5},
                'seasonal_months': {'summer': [6, 7, 8], 'winter': [12, 1, 2]}
            },
            2: {
                'name': 'Temperate Monsoon Climate',
                'base_ratios': {'sunny': 0.55, 'cloudy': 0.325, 'rainy': 0.125},
                'summer_rain_boost': 0.075,
                'winter_dry': True,
                'sunny_cloud_ratio': {'clear': 0.4, 'cloudy': 0.6},
                'seasonal_months': {'summer': [6, 7, 8], 'winter': [12, 1, 2]}
            },
            3: {
                'name': 'Temperate Continental Climate',
                'base_ratios': {'sunny': 0.77, 'cloudy': 0.075, 'rainy': 0.155},
                'summer_rain_boost': 0.045,
                'winter_dry': True,
                'sunny_cloud_ratio': {'clear': 0.7, 'cloudy': 0.3},
                'seasonal_months': {'summer': [6, 7, 8], 'winter': [12, 1, 2]}
            },
            4: {
                'name': 'Plateau Climate',
                'base_ratios': {'sunny': 0.75, 'cloudy': 0.125, 'rainy': 0.125},
                'summer_rain_boost': 0.05,
                'winter_snow_boost': 0.175,
                'winter_dry': False,
                'sunny_cloud_ratio': {'clear': 0.8, 'cloudy': 0.2},
                'seasonal_months': {'summer': [6, 7, 8], 'winter': [12, 1, 2, 3]}
            },
            5: {
                'name': 'Arid Climate',
                'base_ratios': {'sunny': 0.875, 'cloudy': 0.075, 'rainy': 0.05},
                'summer_rain_boost': 0.01,
                'winter_dry': True,
                'sunny_cloud_ratio': {'clear': 0.9, 'cloudy': 0.1},
                'seasonal_months': {'summer': [6, 7, 8], 'winter': [12, 1, 2]}
            }
        }

        config = climate_configs[climate_type]

        daily_weather = []
        daily_noise_types = []
        month_days = [31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31]

        for month in range(1, 13):
            days_in_month = month_days[month - 1]

            base_sunny = config['base_ratios']['sunny']
            base_cloudy = config['base_ratios']['cloudy']
            base_rainy = config['base_ratios']['rainy']

            if month in config['seasonal_months']['summer']:
                rainy_ratio = min(base_rainy + config['summer_rain_boost'], 0.3)
                sunny_ratio = base_sunny - (rainy_ratio - base_rainy) * 0.7
                cloudy_ratio = 1 - sunny_ratio - rainy_ratio
            elif month in config['seasonal_months']['winter']:
                if config.get('winter_snow_boost'):
                    rainy_ratio = min(base_rainy + config['winter_snow_boost'], 0.3)
                    sunny_ratio = base_sunny - (rainy_ratio - base_rainy) * 0.5
                    cloudy_ratio = 1 - sunny_ratio - rainy_ratio
                elif config['winter_dry']:
                    rainy_ratio = base_rainy * 0.5
                    sunny_ratio = base_sunny + (base_rainy - rainy_ratio) * 0.6
                    cloudy_ratio = 1 - sunny_ratio - rainy_ratio
                else:
                    sunny_ratio, cloudy_ratio, rainy_ratio = base_sunny, base_cloudy, base_rainy
            else:
                sunny_ratio, cloudy_ratio, rainy_ratio = base_sunny, base_cloudy, base_rainy

            weather_choices = ['sunny'] * int(days_in_month * sunny_ratio) + \
                              ['cloudy'] * int(days_in_month * cloudy_ratio) + \
                              ['rainy'] * int(days_in_month * rainy_ratio)

            while len(weather_choices) < days_in_month:
                weather_choices.append('sunny')
            weather_choices = weather_choices[:days_in_month]

            np.random.shuffle(weather_choices)
            daily_weather.extend(weather_choices)

            for weather in weather_choices:
                if weather == 'sunny':
                    if np.random.random() < config['sunny_cloud_ratio']['clear']:
                        daily_noise_types.append('sunny_clear')
                    else:
                        daily_noise_types.append('sunny_cloudy')
                elif weather == 'cloudy':
                    daily_noise_types.append('cloudy')
                else:  # rainy
                    daily_noise_types.append('rainy')

        weather_stats = {
            'sunny': daily_weather.count('sunny'),
            'cloudy': daily_weather.count('cloudy'),
            'rainy': daily_weather.count('rainy')
        }
        noise_stats = {
            'sunny_clear': daily_noise_types.count('sunny_clear'),
            'sunny_cloudy': daily_noise_types.count('sunny_cloudy'),
            'cloudy': daily_noise_types.count('cloudy'),
            'rainy': daily_noise_types.count('rainy')
        }

        all_timestamps = []
        all_power_values = []
        month_names = ['7月', '8月', '9月', '10月', '11月', '12月',
                       '1月', '2月', '3月', '4月', '5月', '6月']
        month_mapping = {i + 1: month_names[i if i < 6 else i - 6] for i in range(12)}

        start_date = pd.Timestamp(f'{year}-07-01')

        for day_idx in range(365):
            current_date = start_date + pd.Timedelta(days=day_idx)
            month_num = current_date.month
            month_name = month_mapping[month_num]
            weather_type = daily_weather[day_idx]
            noise_type = daily_noise_types[day_idx]

            daily_data = generate_daily_synthetic_data(
                baseline_profiles, month_name, weather_type, noise_type,
                num_days=1, seed=seed + day_idx if seed else None
            )

            if daily_data and len(daily_data) > 0:
                day_data = daily_data[0]

                for i, time_str in enumerate(day_data['time_strings']):
                    hour, minute = map(int, time_str.split(':'))
                    timestamp = current_date.replace(hour=hour, minute=minute)
                    all_timestamps.append(timestamp)
                    all_power_values.append(day_data['power'][i])
            else:
                for hour in range(24):
                    for minute in [0, 15, 30, 45]:
                        timestamp = current_date.replace(hour=hour, minute=minute)
                        all_timestamps.append(timestamp)
                        all_power_values.append(0.0)

        annual_df = pd.DataFrame({
            'timestamp': all_timestamps,
            'PV_power': all_power_values
        })

        return annual_df, daily_weather

    annual_df, daily_weather = generate_annual_synthetic_data(baseline_profiles, climate_type=type, seed=42)

    return annual_df

