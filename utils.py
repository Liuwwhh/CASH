import logging
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def set_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)


def run_name(args):
    values = (
        args.dataset_name,
        args.bit,
        args.prompt_mode,
        args.learning_rate,
        args.prompt_length,
        args.prompt_add_length,
        args.quantify_loss,
        args.fine_loss,
        args.coarse_loss,
        args.task_distinct_loss,
        args.exclude_loss,
        args.distill_loss,
        args.old_dataset_code_is_useful,
    )
    return "_".join(map(str, values))


def logger(args):
    folder = Path(args.output_dir) / "logs" / args.runid
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{run_name(args)}.log"
    log = logging.getLogger(f"CASH.{args.runid}")
    log.setLevel(logging.DEBUG)
    for handler in list(log.handlers):
        if isinstance(handler, logging.FileHandler):
            log.removeHandler(handler)
            handler.close()
    handler = logging.FileHandler(path)
    handler.setFormatter(
        logging.Formatter("[%(asctime)s][%(levelname)s] %(message)s", "%m/%d %H:%M:%S")
    )
    log.addHandler(handler)
    print(f"Log file: {path}")
    return log


def creat_result_dict(args):
    I2T = np.zeros((args.num_tasks, args.num_tasks + 3))
    T2I = np.zeros((args.num_tasks, args.num_tasks + 3))
    result_dict = {
        "I2T": I2T,
        "T2I": T2I,
    }
    return result_dict


def save_result_dict(args, result_dict, csv_folder):
    for i in range(args.num_tasks):
        map_sum_I2T = 0
        map_sum_T2I = 0
        for j in range(i + 1):
            map_sum_I2T += result_dict["I2T"][i, j]
            map_sum_T2I += result_dict["T2I"][i, j]
        result_dict["I2T"][i, args.num_tasks] = map_sum_I2T / (i + 1)
        result_dict["T2I"][i, args.num_tasks] = map_sum_T2I / (i + 1)

    folder = Path(csv_folder)
    folder.mkdir(parents=True, exist_ok=True)
    csv_file = folder / f"{run_name(args)}.csv"

    with open(csv_file, "w") as f:
        for key, matrix in result_dict.items():

            f.write(key + "\n")
            np.savetxt(f, matrix, delimiter=",", fmt="%f")
    print(f"Results: {csv_file}")


def calc_map_k(qu_B, re_B, qu_L, re_L, topk=None):
    """Rank by Hamming distance, preserving database order for ties."""

    num_query = qu_L.shape[0]
    map = 0
    if topk is None:
        topk = re_L.shape[0]
    for iter in range(num_query):
        q_L = qu_L[iter]
        if len(q_L.shape) < 2:
            q_L = q_L.unsqueeze(0)
        gnd = (q_L.mm(re_L.transpose(0, 1)) > 0).squeeze().type(torch.float32)
        hamm = calc_hammingDist(qu_B[iter, :], re_B)
        _, ind = torch.sort(hamm, stable=True)
        ind.squeeze_()
        gnd = gnd[ind]
        tgnd = gnd[:topk]
        tsum = torch.sum(tgnd)
        if tsum == 0:
            continue
        count = torch.arange(1, int(tsum) + 1).type(torch.float32)
        tindex = torch.nonzero(tgnd).squeeze().type(torch.float32) + 1.0
        if tindex.is_cuda:
            count = count.cuda()
        map = map + torch.mean(count / tindex)
    map = map / num_query
    return map


def calc_hammingDist(B1, B2):
    q = B2.shape[1]
    if len(B1.shape) < 2:
        B1 = B1.unsqueeze(0)
    distH = 0.5 * (q - B1.mm(B2.transpose(0, 1)))
    return distH


def calc_neighbor(label1, label2, device):
    Sim = (label1.matmul(label2.transpose(0, 1)) > 0).type(torch.FloatTensor)
    Sim = Sim.to(device)
    return Sim


def f_quantifyloss(x):
    batch_size, bit = x.shape
    quantization_loss = torch.sum(torch.pow(torch.sign(x) - x, 2)) / (batch_size * bit)
    return quantization_loss


class InfoNCELoss(nn.Module):
    def __init__(self, temperature=0.07):
        super().__init__()

        self.register_buffer("scale", torch.tensor(1.0 / temperature))

    def forward(self, image_embeddings, text_embeddings):
        logits_per_image = (
            image_embeddings @ text_embeddings.T * self.scale.to(image_embeddings.dtype)
        )
        logits_per_text = logits_per_image.T

        B = image_embeddings.shape[0]
        labels = torch.arange(B, device=image_embeddings.device)

        loss_i2t = F.cross_entropy(logits_per_image, labels)
        loss_t2i = F.cross_entropy(logits_per_text, labels)
        return (loss_i2t + loss_t2i) / 2


def l2_normalize(x):
    return x / (x.norm(p=2, dim=1, keepdim=True) + 1e-8)


def f_Coarse_grained_similarity_loss(label_batch, label_all, hash_batch, hash_all):
    label_batch = l2_normalize(label_batch)
    label_all = l2_normalize(label_all)

    sim_label = torch.matmul(label_batch, label_all.t())
    sim_hash = torch.relu(torch.matmul(hash_batch, hash_all.t()))

    loss = torch.mean((sim_hash - sim_label) ** 2)

    return loss


def bit_balance_loss_pm1(Z_or_B, use_tanh=True):
    H = torch.tanh(Z_or_B) if use_tanh else Z_or_B
    col_mean = H.mean(dim=0)
    loss = (col_mean**2).mean()
    return loss


class BinarizeSTE(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        return (x > 0).float()

    @staticmethod
    def backward(ctx, g):
        return g
