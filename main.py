import argparse
import os
from pathlib import Path

from load_data import get_loader
from model import HashingModel
from train import train_model
from utils import InfoNCELoss, creat_result_dict, logger, run_name, save_result_dict, set_seed


def parse_bool(value):
    if value.lower() in ("true", "1", "yes"):
        return True
    if value.lower() in ("false", "0", "no"):
        return False
    raise argparse.ArgumentTypeError("Expected true or false.")


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Train and evaluate CASH across sequential tasks.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    parser.add_argument("--runid", type=str, default="996", help="Subdirectory for this run.")

    parser.add_argument(
        "--data_path",
        default="/path/to/data/",
        type=str,
        help="Parent directory of dataset folders.",
    )
    parser.add_argument("--output_dir", default="./outputs/", type=str)

    parser.add_argument("--epoch", default=100, type=int)
    parser.add_argument(
        "--valid",
        type=parse_bool,
        default=True,
        help="Evaluate during training to select the checkpoint.",
    )
    parser.add_argument("--valid_epoch", type=int, default=1, help="Evaluation interval in epochs.")
    parser.add_argument("--seed", type=int, default=88)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--feature_dim", type=int, default=512, help="Input feature dimension.")
    parser.add_argument("--num_tasks", type=int, default=5, help="Number of sequential tasks.")
    parser.add_argument("--learning_rate", type=float, default=0.00001)

    parser.add_argument(
        "--dataset_name",
        default="MSCOCO",
        choices=("MSCOCO", "NUSWIDE", "MSCOCO_NoMean", "NUSWIDE_NoMean"),
    )
    parser.add_argument("--bit", default=16, type=int, help="Hash length in bits.")
    parser.add_argument(
        "--prompt_mode",
        default="share",
        choices=("share", "separate"),
        help="Prompt sharing across modalities.",
    )
    parser.add_argument(
        "--prompt_length", type=int, default=10, help="Number of prompt tokens per task."
    )
    parser.add_argument(
        "--prompt_add_length",
        type=int,
        default=3,
        help="Legacy parameter used in output filenames.",
    )
    parser.add_argument(
        "--old_dataset_code_is_useful",
        type=parse_bool,
        default=True,
        help="Reuse stored database codes for previous tasks.",
    )

    parser.add_argument(
        "--quantify_loss", type=float, default=1.0, help="Quantization loss weight."
    )
    parser.add_argument("--fine_loss", type=float, default=0.01, help="Loss weight.")
    parser.add_argument("--coarse_loss", type=float, default=10.0, help="Loss weight.")
    parser.add_argument("--task_distinct_loss", type=float, default=1.0, help="Loss weight.")
    parser.add_argument("--exclude_loss", type=float, default=1.0, help="Loss weight.")
    parser.add_argument("--distill_loss", type=float, default=10.0, help="Loss weight.")

    args = parser.parse_args(argv)
    if not args.valid:
        parser.error("Training requires evaluation to save the checkpoint for each task.")
    if min(args.valid_epoch, args.epoch, args.batch_size, args.num_tasks) < 1:
        parser.error("Epochs, evaluation interval, batch size and task count must be positive.")
    args.extend_learning_rate = args.learning_rate * 0.1
    args.num_classes = 80 if args.dataset_name.startswith("MSCOCO") else 81
    return args


def main():
    args = parse_args()
    set_seed(args.seed)
    args.dataset_path = os.path.join(args.data_path, args.dataset_name)
    log = logger(args)
    base = Path(args.output_dir)
    checkpoint_folder = base / "checkpoints" / args.runid
    csv_folder = base / "csv_result" / args.runid
    checkpoint_folder.mkdir(parents=True, exist_ok=True)
    csv_folder.mkdir(parents=True, exist_ok=True)
    name = run_name(args)
    checkpoints_path = str(checkpoint_folder / f"{name}_hash_model.pth")
    args.image_old_dataset_hash_code_path = str(checkpoint_folder / f"{name}_image_old_code.pt")
    args.text_old_dataset_hash_code_path = str(checkpoint_folder / f"{name}_text_old_code.pt")
    result_dict = creat_result_dict(args)

    hashing_model = HashingModel(args).cuda()

    f_Fine_grained_similarity_loss = InfoNCELoss()

    history_database_code_list_image = []
    history_database_code_list_text = []

    for task_index in range(args.num_tasks):
        input_data_par, dataloader = get_loader(args, task_index=task_index)

        train_model(
            args,
            log,
            hashing_model,
            input_data_par,
            dataloader,
            task_index,
            result_dict,
            checkpoints_path,
            f_Fine_grained_similarity_loss,
            history_database_code_list_image,
            history_database_code_list_text,
        )
        log.info("Completed task %d of %d", task_index + 1, args.num_tasks)

    save_result_dict(args, result_dict, csv_folder)


if __name__ == "__main__":
    main()
