"""
main.py - Entry point of the Model module (Step 8 training, Step 9 testing).

How to run (from the News-Classification folder; on Google Colab with a GPU):
    python Model/main.py train --limit 2000 --epochs 1   # quick test (1-2 minutes on GPU)
    python Model/main.py train                           # full training
    python Model/main.py train --resume                  # continue after a stop / disconnect
    python Model/main.py test                            # final scores on the test set
    python Model/main.py test --split train              # same scores on the train set
    python Model/main.py predict "headline one" "headline two"
"""

import argparse
import os
import sys

from transformers.utils import logging as hf_logging

from dataset import load_config, project_path, setup_logger

hf_logging.set_verbosity_error()          # hide the long "LOAD REPORT" table

def main():
    parser = argparse.ArgumentParser(description="News category classifier")
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("train", help="fine-tune the transformer")
    p.add_argument("--limit", type=int, default=None, help="use only N train articles (test run)")
    p.add_argument("--epochs", type=int, default=None, help="override config epochs")
    p.add_argument("--resume", action="store_true", help="continue from checkpoint/last.pt")
    p = sub.add_parser("test", help="evaluate best_model.pt on the test set")
    p.add_argument("--limit", type=int, default=None, help="use only N articles")
    p.add_argument("--split", choices=["test", "val", "train"], default="test",
                   help="which set to score (default test)")
    p = sub.add_parser("predict", help="predict the category of one or more texts")
    p.add_argument("text", nargs="+")
    args = parser.parse_args()

    cfg = load_config()
    os.makedirs(project_path(cfg["output"]["checkpoint_dir"]), exist_ok=True)

    if args.command == "train":
        from train import train
        log = setup_logger(project_path(cfg["output"]["log_path"]))
        try:
            train(cfg, args, log)
        except KeyboardInterrupt:
            log.info("Stopped by user. Continue later with:  python Model/main.py train --resume")
            sys.exit(1)
    elif args.command == "test":
        from test import run_test
        log = setup_logger(project_path(cfg["output"]["result_dir"] + f"/{args.split}.log"))
        run_test(cfg, args, log)
    elif args.command == "predict":
        from test import predict_texts
        for text, top in zip(args.text, predict_texts(cfg, args.text)):
            print(text)
            for name, prob in top:
                print(f"   {prob:6.1%}  {name}")


if __name__ == "__main__":
    main()