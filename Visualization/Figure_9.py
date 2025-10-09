# -*- coding: utf-8 -*-
"""
Created on Tue Jul  1 09:48:45 2025

@author: USER
"""
import matplotlib.pyplot as plt
import numpy as np
import os
import re
from pathlib import Path
from datetime import datetime
from sklearn.manifold import TSNE
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score
import pandas as pd
from typing import List
import scienceplots
import seaborn as sns
from datetime import datetime, timedelta
from matplotlib.ticker import MultipleLocator
from matplotlib.colors import LinearSegmentedColormap
from scipy import stats
import matplotlib.colors as mcolors
from matplotlib.colors import to_rgb
import warnings

plt.rcParams['savefig.dpi'] = 300
plt.rcParams['figure.dpi'] = 300
plt.rcParams['font.family']='Times New Roman'
plt.rcParams['axes.unicode_minus']= False
sns.set(style='ticks')
plt.style.use(sorted(plt.style.available)[31])

wind_series_500 = pd.read_csv(r"../Data/datasets/node_22_wind.csv")
power_df = pd.read_csv(r"../Data/datasets/node_18_PV.csv")
Solar = pd.read_csv(r"../Data/datasets/al-pv-2006/Actual_30.45_-88.25_2006_UPV_70MW_5_Min.csv")
sdwpf_ori = pd.read_csv(r"../Data/datasets/sdwpf.csv")
GEFCom2014 = pd.read_csv(r"../Data/datasets/Task1_W_Zone1.csv")
kaggle = pd.read_csv(r"../Data/datasets/Turbine_Data.csv")
boxplot_data = []
boxplot_data.append(np.array(wind_series_500.iloc[:,1]))
arr = np.array(power_df.iloc[:,1])
arr = arr[arr != 0]
boxplot_data.append(arr)
boxplot_data.append(np.array(Solar.iloc[:,1]))
boxplot_data.append(np.array(sdwpf_ori['Patv']))
#boxplot_data.append(np.array(GEFCom2014['TARGETVAR']))
boxplot_data.append(np.array(kaggle['ActivePower']))

color = ['#F3A69B', '#FCC999', '#FFEAC1', '#E0EDE0', '#A6D1DF']


def handle_missing_values(data, data_name):
    nan_count = np.sum(np.isnan(data))
    
    if nan_count > 0:

        valid_data = data[~np.isnan(data)]
        if len(valid_data) > 0:
            mean_value = np.mean(valid_data)
            data = np.where(np.isnan(data), mean_value, data)
        else:
            print()
    else:
        print()
    
    return data


def normalize_with_normal_range(original_data, normal_data, outlier_mask, min_value=None):
    if len(normal_data) == 0:
        warnings.warn("No normal values for normalization, returning original data")
        return original_data.copy()
    
    normal_min = np.min(normal_data)
    normal_max = np.max(normal_data)
    
    if min_value is not None:
        normal_min = max(normal_min, min_value)
    
    if normal_max == normal_min:
        warnings.warn("Normal value range is 0, cannot normalize")
        return original_data.copy()
    
    normalized_data = (original_data - normal_min) / (normal_max - normal_min)
    return normalized_data

def darken_color(color, factor=0.7):
    rgb = to_rgb(color)
    darkened_rgb = tuple(c * factor for c in rgb)
    return darkened_rgb



def plot_raincloud_boxplots2(processed_data, outlier_info=None, labels=None, iqr_multiplier=None):
    from scipy.stats import gaussian_kde

    colors = ['#F3A69B', '#FCC999', '#FFEAC1', '#E0EDE0', '#A6D1DF']
    darkened_colors = [darken_color(color) for color in colors]

    labels = ['DDRE-33 wind', 'DDRE-33 PV', 'Solar', 'SDWPF', 'Kaggle']

    fig = plt.figure(figsize=(10, 5))

    n_data = len(processed_data)
    total_cols = n_data * 2

    kde_axes = []
    box_axes = []
    
    for i in range(n_data):
        kde_ax = plt.subplot2grid((1, total_cols), (0, i*2), colspan=1)
        kde_axes.append(kde_ax)

        box_ax = plt.subplot2grid((1, total_cols), (0, i*2+1), colspan=1)
        box_axes.append(box_ax)

    all_data = np.concatenate(processed_data)
    y_min, y_max = np.min(all_data), np.max(all_data)
    y_range = y_max - y_min
    y_padding = y_range * 0.05
    global_ylim = (y_min - y_padding, y_max + y_padding)

    for i, data in enumerate(processed_data):
        show_outliers = i >= 2
        kde_ax = kde_axes[i]

        if len(data) > 1:
            kde_data = data[~np.isnan(data)] if np.any(np.isnan(data)) else data
            
            if len(kde_data) > 1:
                kde = gaussian_kde(kde_data)

                y_points = np.linspace(global_ylim[0], global_ylim[1], 200)
                density = kde(y_points)

                kde_ax.fill_betweenx(y_points, -density, 0, 
                                   color=colors[i], alpha=0.7, 
                                   edgecolor=darkened_colors[i], linewidth=1)
                kde_ax.plot(-density, y_points, 
                          color=darkened_colors[i], linewidth=1.5)

        kde_ax.set_ylim(global_ylim)
        kde_ax.set_xlim(right=0)
        kde_ax.set_xticks([])
        kde_ax.set_yticks([])
        kde_ax.spines['top'].set_visible(False)
        kde_ax.spines['right'].set_visible(False)
        kde_ax.spines['bottom'].set_visible(False)
        kde_ax.spines['left'].set_visible(False)

        box_ax = box_axes[i]
        
        bp = box_ax.boxplot(data, positions=[0.5], widths=0.6, 
                           patch_artist=True, showfliers=show_outliers,
                           boxprops=dict(facecolor=colors[i], color=darkened_colors[i], linewidth=1.5),
                           whiskerprops=dict(color=darkened_colors[i], linewidth=1.5),
                           capprops=dict(color=darkened_colors[i], linewidth=1.5),
                           medianprops=dict(color=darkened_colors[i], linewidth=2),
                           flierprops=dict(marker='o', markerfacecolor=colors[i], 
                                         markeredgecolor=darkened_colors[i], markersize=4, alpha=0.7))

        if i == 4:
            negative_values = data[data < 0]
            if len(negative_values) > 0:
                for neg_val in negative_values:
                    box_ax.scatter(0.5, neg_val, marker='o', 
                                 facecolor=colors[i], edgecolor=darkened_colors[i], 
                                 s=16, alpha=0.7, zorder=3)

        box_ax.set_ylim(global_ylim)
        box_ax.set_xlim(0, 1)
        box_ax.set_xticks([])
        box_ax.set_yticks([])
        box_ax.spines['top'].set_visible(False)
        box_ax.spines['right'].set_visible(False)
        box_ax.spines['left'].set_visible(False)
        box_ax.spines['bottom'].set_visible(False)

    plt.subplots_adjust(left=0, right=1, top=1, bottom=0, wspace=0.05)
    
    plt.show()

plot_raincloud_boxplots2(boxplot_data)











