import argparse
from src.utils.common import load_config, load_run
from src.data import load_data
import os

parser = argparse.ArgumentParser(description='Input configs')
parser.add_argument('--config', type=str, required=True, help='config file path')
parser.add_argument('--infer', default=None, nargs="+")
parser.add_argument('--device', default=None, help='override infer_params.device (cpu / cuda / mps)')
parser.add_argument('--limit', type=int, default=None, help='inference smoke test: only the first N dialogues')
parser.add_argument('--dump_dir', default=None, help='override infer_params.dump_dir (per-dialogue probability dump)')
parser.add_argument('--epochs', type=int, default=None, help='training: override run_params.epochs (smoke runs)')

def main():
    cfg = load_config([args.config])
    if args.infer is not None:
        if args.device is not None:
            cfg.infer_params.device = args.device
        if args.dump_dir is not None:
            cfg.infer_params.dump_dir = args.dump_dir
        if args.limit is not None:
            for name in cfg.data.datasets:
                cfg.data.datasets[name].num_samples = {mode: args.limit for mode in cfg.data.modes}
        runnames = args.infer
        for runname in runnames:
            args.infer = runname
            cfg.wandb.run_name = args.infer
            print("Infering with run name: ", cfg.wandb.run_name)

            model, cfg, trainer, feat_extractor = load_run(cfg)
            loaders = load_data(cfg, feat_extractor)
            trainer(cfg, model, loaders, config_paths=[args.config])
    else:   # training
        if args.device is not None:
            cfg.run_params.device = args.device
        if args.epochs is not None:
            cfg.run_params.epochs = args.epochs
        if args.limit is not None:
            for name in cfg.data.datasets:
                cfg.data.datasets[name].num_samples = {mode: args.limit for mode in cfg.data.modes}
        model, cfg, trainer, feat_extractor = load_run(cfg)
        loaders = load_data(cfg, feat_extractor)
        trainer(cfg, model, loaders, config_paths=[args.config])

if __name__ == '__main__':
    args = parser.parse_args()
    main()
