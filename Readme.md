# DDRE-33: A Large-Scale Dataset of Distributed Renewable Energy Scenarios on the IEEE-33 Bus Network
## Basic Information
The DDRE-33 dataset provides comprehensive scenarios for distributed wind and photovoltaic (PV) power generation suitable for IEEE-33 distribution system studies. This dataset includes both individual node generation scenarios and integrated power output scenario sets that can be directly applied to IEEE-33 distribution system analysis.

![The steps of DDRE-33 generation](framework.png)

## Dataset Structure
The dataset consists of 14 CSV files and 4 compressed archive files

Photovoltaic (PV) Generation Scenarios\
Node 18 PV Generation:\
node_18_PV.csv - Per-unit PV power output scenarios for Node 18\
node_18_PV_actual.csv - Actual PV power output scenarios for Node 18 (MW)\
node_18_PV_labels.csv - Weather condition labels for Node 18 PV scenarios\
node_18_PV_labels_climate.csv - Climate labels for Node 18 PV scenarios\
Node 33 PV Generation:\
node_33_PV.csv - Per-unit PV power output scenarios for Node 33\
node_33_PV_actual.csv - Actual PV power output scenarios for Node 33 (MW)\
node_33_PV_labels.csv - Weather condition labels for Node 33 PV scenarios\
node_33_PV_labels_climate.csv - Climate labels for Node 33 PV scenarios

Wind Power Generation Scenarios\
Node 22 Wind Generation:\
node_22_wind.csv - Per-unit wind power output scenarios for Node 22\
node_22_wind_actual.csv - Actual wind power output scenarios for Node 22 (MW)\
node_22_wind_labels.csv - Climate type labels for Node 22 wind scenarios\
Node 25 Wind Generation:\
node_25_wind.csv - Per-unit wind power output scenarios for Node 25\
node_25_wind_actual.csv - Actual wind power output scenarios for Node 25 (MW)\
node_25_wind_labels.csv - Climate type labels for Node 25 wind scenarios

Integrated Scenario Sets (Compressed Archives)\
1-Day Scenarios.7z - Contains 200 one-day integrated power output scenarios (per-unit values)\
1-Day Scenarios Actual.7z - Contains 200 one-day integrated power output scenarios (actual MW values)\
1-Week Scenarios.7z - Contains 100 one-week integrated power output scenarios (per-unit values)\
1-Week Scenarios Actual.7z - Contains 100 one-week integrated power output scenarios (actual MW values)\
Note: Each compressed archive includes separate data documentation files.

## Project Structure
Download the DDRE-33 datasets from https://figshare.com/articles/dataset/DDRE-33_Dataset_for_Distributed_Renewable_Energy_Scenarios/29374640. Place the downloaded data in the `./Data/datasets` folder.

```
DDRE-33-CHIME/
│───Readme.md                           # Project documentation
│───requirements.txt                    # Python dependencies
│───main.py                             # Main entry point for training and testing
│───Config/                             # Training and evaluation configuration
│───Data/                               # Dataset directory
│   │───datasets/                       # ALL datasets
│   │   │───node_22_wind_1.csv              
│   │   │───node_22_wind_1_preprocess.csv
│   │   └───...
│   │───build_dataloader.py             # Dataloader
│───engine/                             # Basic pipeline
│───Models/                             # Main model architecture
│   │───Diffusion/                      # Time series diffusion model
│   │───ts2vec/                         # Time series encoding
│   │───feature_hallucination.py        # Feature Hallucination module
│   └───...
│───OUTPUT/                             # Output directory
│   │───solar/                          # Generated time series (Solar)
│   │───wind/                           # Generated time series (Wind)
│───Utils/                              # Utility functions
│───Visualization/                      # Visualization functions
└───...
```

## Quick Start
Set the parameter `train` to 1 and run `main.py` to start training.  
Set the parameter `train` to 0 to run sampling. The generated results can be found in the `OUTPUT` folder.  
Modify the parameters `name` and `config_file` to switch between wind and solar.

> **Note**:  
> - Make sure you have downloaded the datasets and placed them in the correct directory.  
> - If you want to use a custom dataset, ensure that its format is consistent with the provided dataset. 
