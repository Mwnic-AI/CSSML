import os
import sys
from tqdm import tqdm
import logging
import argparse
import random
import numpy as np
import torch
from torch.utils.data import DataLoader
from util.acdc_utils import test_tow_model_volume
import yaml
from dataset.dataset_acdc import BaseDataSets
from model.semseg.mydeeplabv3plus import Discrepancy_DeepLabV3Plus
from model.semseg.unet import U_Net

class_to_name = {0: 'RV', 1: 'Myo', 2: 'LV'}



def inference(model_d, model_u, testloader):
    model_d.eval()
    first_total = 0.0
    second_total = 0.0
    third_total = 0.0
    for i_batch, sampled_batch in tqdm(enumerate(testloader)):
        image, label = sampled_batch['image'], sampled_batch['label']
        first_metric, second_metric, third_metric = test_tow_model_volume(image, label, model_d, model_u, patch_size=[256, 256])
        first_total += np.asarray(first_metric)
        second_total += np.asarray(second_metric)
        third_total += np.asarray(third_metric)
    avg_metric = [first_total / len(testloader), second_total /
                  len(testloader), third_total / len(testloader)]
    for j in range(len(avg_metric)):
        logging.info('class name, %s , %f , %f , %f , %f, %f' % (
            class_to_name[j], avg_metric[j][0], avg_metric[j][1], avg_metric[j][2], avg_metric[j][3], avg_metric[j][4]))
    logging.info((avg_metric[0] + avg_metric[1] + avg_metric[2]) / 3)
    return 1


if __name__ == '__main__':
    def str2bool(v):
        """
        Input:
            v - string
        output:
            True/False
        """
        if isinstance(v, bool):
            return v
        if v.lower() in ('yes', 'true', 't', 'y', '1'):
            return True
        elif v.lower() in ('no', 'false', 'f', 'n', '0'):
            return False
        else:
            raise argparse.ArgumentTypeError('Boolean value expected.')
    parser = argparse.ArgumentParser()
    # network settings
    parser.add_argument('--gpus', default=1, type=int, help='number of gpus per node')
    parser.add_argument('--mode_mapping', default='else',
                        type=str)  # both or else, the only difference is whether to use mapping on branch1
    parser.add_argument('--use_MLP', default=False, type=str2bool)
    parser.add_argument('--use_norm', default=False, type=str2bool)
    parser.add_argument('--use_dropout', default=False, type=str2bool)
    parser.add_argument('--backbone', default='resnet101', type=str)
    parser.add_argument('--config', default='configs/acdc.yaml', type=str)
    parser.add_argument('--num_classes', type=int, default=4)
    parser.add_argument('--root_path', default='data/ACDC', type=str)
    parser.add_argument('--output_dir', type=str, default='results')
    parser.add_argument('--seed', type=int, default=1234, help='random seed')
    parser.add_argument('--my_d_model', type=str, default='checkpoints/acdc/acdc_deeplabv3_checkpoint.pth',
                        help='')
    parser.add_argument('--my_u_model', type=str, default='checkpoints/acdc/acdc_unet_checkpoint.pth',
                        help='')
    parser.add_argument('--num_workers', default=0, type=int)

    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed(args.seed)

    if not os.path.exists(args.output_dir):
        os.makedirs(args.output_dir)

    cfg = yaml.load(open(args.config, "r"), Loader=yaml.Loader)
    cfg['n_gpu'] = args.gpus

    model_d = Discrepancy_DeepLabV3Plus(args, cfg)
    model_u = U_Net(args)

    checkpoint = torch.load(args.my_d_model)
    model_d.load_state_dict(checkpoint)
    checkpoint = torch.load(args.my_u_model)
    model_u.load_state_dict(checkpoint)

    db_val = BaseDataSets(base_dir=args.root_path, split="test")
    valloader = DataLoader(db_val, batch_size=1, pin_memory=True, num_workers=args.num_workers, drop_last=False,
                           shuffle=False)

    log_folder = os.path.join(args.output_dir, 'acdc_test_result')
    os.makedirs(log_folder, exist_ok=True)
    logging.basicConfig(filename=log_folder + '/' + 'log.txt', level=logging.INFO,
                        format='[%(asctime)s.%(msecs)03d] %(message)s', datefmt='%H:%M:%S')
    logging.getLogger().addHandler(logging.StreamHandler(sys.stdout))
    logging.info(str(args))

    inference(model_d, model_u, valloader)





