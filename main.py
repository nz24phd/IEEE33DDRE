import os
import torch
import argparse
import numpy as np
from engine.logger import Logger
from engine.solver import Trainer
from Data.build_dataloader import build_dataloader, build_dataloader_cond
from Models.Diffusion.model_utils import unnormalize_to_zero_to_one
from Utils.io_utils import load_yaml_config, seed_everything, merge_opts_to_config, instantiate_from_config, save_wind, save_solar


def parse_args():
    parser = argparse.ArgumentParser(description='DDRE-33-CHIME')
    parser.add_argument('--name', type=str, default='solar', help='solar or wind')
    parser.add_argument('--config_file', type=str, default='Config/solar.yaml', help='path of config file')
    parser.add_argument('--output', type=str, default='OUTPUT', help='directory to save the results')
    parser.add_argument('--tensorboard', action='store_true', help='use tensorboard for logging')

    # args for random
    parser.add_argument('--cudnn_deterministic', action='store_true', default=False, help='set cudnn.deterministic True')
    parser.add_argument('--seed', type=int, default=12345, help='seed for initializing training.')
    parser.add_argument('--gpu', type=int, default=0,
                        help='GPU id to use. If given, only the specific gpu will be used, and ddp will be disabled')
    
    # args for training
    parser.add_argument('--train', action='store_true', default=1, help='1:Train or 0:Test.')
    parser.add_argument('--sample', type=int, default=0, choices=[0, 1], help='1: Condition or 0: Uncondition.')
    parser.add_argument('--mode', type=str, default='predict', help='Infilling or Forecasting.')
    parser.add_argument('--milestone', type=int, default=9)
    parser.add_argument('--missing_ratio', type=float, default=0., help='Ratio of Missing Values.')
    parser.add_argument('--pred_len', type=int, default=24, help='Length of Predictions.')
    parser.add_argument('--feature_hallucination', type=int, default=1, help='Use Feature Hallucination.')
    
    # args for modify config
    parser.add_argument('opts', help='Modify config options using the command-line', default=None, nargs=argparse.REMAINDER)

    args = parser.parse_args()
    args.save_dir = os.path.join(args.output, f'{args.name}')

    return args

def main():
    args = parse_args()

    if args.seed is not None:
        seed_everything(args.seed)

    if args.gpu is not None:
        torch.cuda.set_device(args.gpu)
    
    config = load_yaml_config(args.config_file)
    config = merge_opts_to_config(config, args.opts)

    logger = Logger(args)
    logger.save_config(config)

    model = instantiate_from_config(config['model']).cuda()
    if args.sample == 1 and args.mode in ['infill', 'predict']:
        test_dataloader_info = build_dataloader_cond(config, args)
    dataloader_info = build_dataloader(config, args)
    trainer = Trainer(config=config, args=args, model=model, dataloader=dataloader_info, logger=logger)

    if args.train == 1 and args.feature_hallucination == 1:
        trainer.train()
    elif args.sample == 1 and args.mode in ['infill', 'predict']:
        trainer.load(args.milestone)
        dataloader, dataset = test_dataloader_info['dataloader'], test_dataloader_info['dataset']
        coef = config['dataloader']['test_dataset']['coefficient']
        stepsize = config['dataloader']['test_dataset']['step_size']
        sampling_steps = config['dataloader']['test_dataset']['sampling_steps']
        samples, *_ = trainer.restore(dataloader, [dataset.window, dataset.var_num], coef, stepsize, sampling_steps)
        if dataset.auto_norm:
            samples = unnormalize_to_zero_to_one(samples)
            # samples = dataset.scaler.inverse_transform(samples.reshape(-1, samples.shape[-1])).reshape(samples.shape)
        np.save(os.path.join(args.save_dir, f'ddpm_{args.mode}_{args.name}.npy'), samples)
    else: # uncondition
        trainer.load(args.milestone)
        dataset = dataloader_info['dataset']
        samples = trainer.sample(num=len(dataset), size_every=2001, shape=[dataset.window, dataset.var_num])
        if dataset.auto_norm:
            samples = unnormalize_to_zero_to_one(samples)
            # samples = dataset.scaler.inverse_transform(samples.reshape(-1, samples.shape[-1])).reshape(samples.shape)
        if args.name == 'wind':
            df = save_wind(samples)
            df.to_csv(os.path.join(args.save_dir, f'ddpm_syn_{args.name}.csv'), index=False)
        if args.name == 'solar':
            df = save_solar(samples)
            df.to_csv(os.path.join(args.save_dir, f'ddpm_syn_{args.name}.csv'), index=False)

if __name__ == '__main__':
    main()
