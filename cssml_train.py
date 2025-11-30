import argparse
import sys
import logging
import os
import pprint
import random
import time
import torch
from torch import nn
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn.functional as F
import torch.backends.cudnn as cudnn
from torch.optim import SGD
from torch.utils.data import DataLoader
import yaml
from model.semseg.mydeeplabv3plus import Discrepancy_DeepLabV3Plus
from model.semseg.unet import U_Net
from util.utils import compute_gmps_consistency
from torchvision import transforms
from utils import DiceLoss, FocalLoss
from torch.nn.modules.loss import CrossEntropyLoss
from dataset.dataset_acdc import BaseDataSets, RandomGenerator, UnlabelRandomGenerator
from my_test_acdc_single_model import evaluate_tow_model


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

parser = argparse.ArgumentParser(description='Semi-Supervised Semantic Segmentation')
# default settings
parser.add_argument('--config', default='configs/acdc.yaml', type=str)
parser.add_argument('--root_path', default='data/ACDC', type=str)
parser.add_argument('--num_classes', type=int, default=4, help='output channel of network')
parser.add_argument('--backbone', default='resnet101', type=str)
parser.add_argument('--another_backbone', default='unet', type=str)
parser.add_argument('--save_path', default='acdc_results/a_new1_cssml', type=str)
parser.add_argument('--new_save_path', default='new_test', type=str)
parser.add_argument('--load_path', default='test', type=str)
parser.add_argument('--port', default=2020, type=int)
parser.add_argument('--max_iterations', default=30000, type=int)
parser.add_argument('--batch_size', default=12, type=int)                        # batch size per GPU
parser.add_argument('--labeled_batch_size', default=4, type=int)                        # batch size per GPU
parser.add_argument('--unlabeled_batch_size', default=4, type=int)                        # batch size per GPU
parser.add_argument('--patch_size', type=list,  default=[256, 256],
                    help='patch size of network input')
parser.add_argument('--seed', default=1337, type=int)                             # 512 or 321
parser.add_argument('--num_workers', default=0, type=int)                             # 512 or 321
# ddp settings
parser.add_argument('--gpus', default=1, type=int, help='number of gpus per node')
parser.add_argument('--nodes', default=1, type=int, help='number of nodes')
parser.add_argument("--ddp", default=True, type=str2bool, help='distributed data parallel training or not')
# network settings
parser.add_argument('--mode_criterion', default='CE', type=str, choices=['CE', 'OHEM'])
parser.add_argument('--mode_mapping', default='else', type=str)                         # both or else, the only difference is whether to use mapping on branch1
parser.add_argument('--use_MLP', default=False, type=str2bool)
parser.add_argument('--use_norm', default=False, type=str2bool)
parser.add_argument('--use_dropout', default=False, type=str2bool)
parser.add_argument('--dropout', default=0.5, type=float)
parser.add_argument('--mode_confident', default='no', type=str, choices=['normal', 'soft', 'vote', 'vote_threshold', 'vote_soft', 'no'])
parser.add_argument('--use_SPL', default=False, type=str2bool)
parser.add_argument('--use_aug', default=True, type=str2bool)

# optimizer settings
parser.add_argument('--base_lr', default=0.002, type=float)
parser.add_argument('--lr_network', default=5.0, type=float)                            # coefficient of the lr of other modules of the model
parser.add_argument('--lr_backbone', default=5.0, type=float)                           # coefficient of the lr of the backbone of the model
parser.add_argument('--mul_scheduler', default=0.9, type=float)                         # coefficient of the exp scheduler

args = parser.parse_args()

args.world_size = args.gpus * args.nodes
args.ddp = True if args.gpus > 1 else False

def main(gpu, ngpus_per_node, cfg, args):

    args.local_rank = gpu

    if args.local_rank <= 0:
        os.makedirs(args.save_path, exist_ok=True)

    logging.basicConfig(filename=args.save_path + "/log.txt", level=logging.INFO,
                        format='[%(asctime)s.%(msecs)03d] %(message)s', datefmt='%H:%M:%S')
    logging.getLogger().addHandler(logging.StreamHandler(sys.stdout))

    if args.ddp:
        dist.init_process_group(backend='gloo', rank=args.local_rank, world_size=args.world_size)

    if args.local_rank <= 0:
        logging.info('{}\n'.format(pprint.pformat(cfg)))

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    torch.backends.cudnn.benchmark = True

    model_d = Discrepancy_DeepLabV3Plus(args, cfg)
    model_u = U_Net(args)

    optimizer = SGD([{'params': model_d.branch1.backbone.parameters(), 'lr': args.base_lr * args.lr_backbone},
                     {'params': model_u.parameters(), 'lr': args.base_lr * args.lr_backbone},
                     {'params': [param for name, param in model_d.named_parameters() if 'backbone' not in name],
                      'lr': args.base_lr * args.lr_network}], lr=args.base_lr, momentum=0.9, weight_decay=1e-4)

    model_d.cuda()
    model_u.cuda()

    dice_loss = DiceLoss(args.num_classes)

    # ------- #
    # dataset #
    # ------- #
    trainset_u = BaseDataSets(base_dir=args.root_path, split="unlabeled", num=None, transform=transforms.Compose([
        UnlabelRandomGenerator(args.patch_size)
    ]))
    trainset_l = BaseDataSets(base_dir=args.root_path, split="labeled", num=len(trainset_u.sample_list), transform=transforms.Compose([
        RandomGenerator(args.patch_size)
    ]))
    valset = BaseDataSets(base_dir=args.root_path, split="val")

    if args.ddp:
        trainsampler_l = torch.utils.data.distributed.DistributedSampler(trainset_l)
    else:
        trainsampler_l = None
    trainloader_l = DataLoader(trainset_l, batch_size=args.labeled_batch_size,
                               pin_memory=True, num_workers=args.num_workers, drop_last=False, sampler=trainsampler_l)

    if args.ddp:
        trainsampler_u = torch.utils.data.distributed.DistributedSampler(trainset_l)
    else:
        trainsampler_u = None

    trainloader_u = DataLoader(trainset_u, batch_size=args.unlabeled_batch_size,
                               pin_memory=True, num_workers=args.num_workers, drop_last=True, sampler=trainsampler_u)

    valloader = DataLoader(valset, batch_size=1, pin_memory=False, num_workers=args.num_workers, drop_last=False, shuffle=False)

    previous_best_dice = 0.0
    total_iters = args.max_iterations
    epochs = total_iters // len(trainloader_l) + 1
    logging.info('total epochs: {:}'.format(epochs))
    for epoch in range(epochs):
        if args.local_rank <= 0:
            logging.info('===========> Epoch: {:}, backbone1 LR: {:.4f}, backbone2 LR: {:.4f}, segmentation LR: {:.4f}'.format(
                epoch, optimizer.param_groups[0]['lr'], optimizer.param_groups[1]['lr'], optimizer.param_groups[-1]['lr']))
            logging.info('===========> Epoch: {:}, Previous best mean_dice: {:.2f}'.format(
                epoch, previous_best_dice))

        total_loss, total_loss_dice, total_loss_con, total_loss_dis = 0.0, 0.0, 0.0, 0.0
        loader = zip(trainloader_l, trainloader_u)
        for i, sampled_batch in enumerate(loader):
            labeled_data = sampled_batch[0]
            unlabeled_data = sampled_batch[1]
            labeled_img, labeled_img_mask = labeled_data['image'], labeled_data['label']
            unlabeled_img = unlabeled_data['image']
            labeled_img, labeled_img_mask = labeled_img.cuda(), labeled_img_mask.cuda()
            unlabeled_img = unlabeled_img.cuda()

            optimizer.zero_grad()


            model_d.train()
            model_u.train()
            feature_d, pred_d = model_d(labeled_img)
            feature_u, pred_u = model_u(labeled_img)


            unlabeled_feature_d, unlabeled_pred_d = model_d(unlabeled_img)
            unlabeled_feature_u, unlabeled_pred_u = model_u(unlabeled_img)

            labeled_pred1 = pred_d
            labeled_pred2 = pred_u

            loss_dice1 = dice_loss(labeled_pred1, labeled_img_mask)
            loss_dice2 = dice_loss(labeled_pred2, labeled_img_mask)

            loss_dice = (loss_dice1 + loss_dice2) / 2

            # -------------
            # unlabeled
            # -------------
            # 使用GMPS方法计算一致性损失
            loss_con, same_pred1, same_pred2, similar_pred1, similar_pred2 = compute_gmps_consistency(
                unlabeled_pred_d, unlabeled_pred_u, unlabeled_feature_d, unlabeled_feature_u, args.num_classes,
                epoch, epochs
            )

            cos_dis = nn.CosineSimilarity(dim=1, eps=1e-6)
            labeled_feature1 = feature_d
            labeled_feature2 = feature_u
            loss_dis_labeled1 = 1 + cos_dis(labeled_feature1.detach(), labeled_feature2).mean()
            loss_dis_labeled2 = 1 + cos_dis(labeled_feature2.detach(), labeled_feature1).mean()
            deeplab_loss_dis_labeled = (loss_dis_labeled1 + loss_dis_labeled2) / 2
            deeplab_loss_dis_labeled = deeplab_loss_dis_labeled

            unlabeled_feature1 = unlabeled_feature_d
            unlabeled_feature2 = unlabeled_feature_u
            loss_dis_unlabeled1 = 1 + cos_dis(unlabeled_feature1.detach(), unlabeled_feature2).mean()
            loss_dis_unlabeled2 = 1 + cos_dis(unlabeled_feature2.detach(), unlabeled_feature1).mean()
            deeplab_loss_dis_unlabeled = (loss_dis_unlabeled1 + loss_dis_unlabeled2) / 2
            deeplab_loss_dis_unlabeled = deeplab_loss_dis_unlabeled

            deeplab_loss_dis = deeplab_loss_dis_labeled + deeplab_loss_dis_unlabeled


            loss = loss_dice + loss_con + deeplab_loss_dis
            loss.backward()
            optimizer.step()

            total_loss += loss.item()
            total_loss_dice += loss_dice.item()
            total_loss_con += loss_con.item()
            total_loss_dis += deeplab_loss_dis.item()

            iters = epoch * len(trainloader_l) + i



            backbone_lr = args.base_lr * (1 - iters / total_iters) ** args.mul_scheduler
            backbone_lr = backbone_lr * args.lr_backbone

            seg_lr = args.base_lr * (1 - iters / total_iters) ** args.mul_scheduler
            seg_lr = seg_lr * args.lr_network

            optimizer.param_groups[0]['lr'] = backbone_lr
            optimizer.param_groups[1]['lr'] = backbone_lr
            for ii in range(2, len(optimizer.param_groups)):
                optimizer.param_groups[ii]['lr'] = seg_lr

            if (i % (len(trainloader_u) // 8) == 0) and (args.local_rank <= 0):
                logging.info('Iters: {:}, Total loss: {:.3f}, Loss dice: {:.3f}, '
                            'Loss consistency: {:.3f}, discrepancy loss {:.3f}'.format(i, total_loss / (i + 1), total_loss_dice / (i + 1),
                                                              total_loss_con / (i + 1), total_loss_dis / (i + 1)))

        if (args.local_rank <= 0):
            evaluate_result = evaluate_tow_model(model_d, model_u, valloader, args)
            performance = evaluate_result['performance']
            mean_hd95 = evaluate_result['mean_hd95']
            logging.info('***** mean_dice: {:.2f}\n'.format(performance))
            logging.info('***** mean_hd95: {:.2f}\n'.format(mean_hd95))
            if performance > previous_best_dice:
                previous_best_dice = performance
                torch.save(model_d.state_dict(),
                           os.path.join(args.save_path,
                                        'epoch_%d_acdc_0.2_cdfl+_deep_0.01_%.4f.pth' % (
                                        epoch, previous_best_dice)))
                torch.save(model_u.state_dict(),
                           os.path.join(args.save_path,
                                        'epoch_%d_acdc_0.2_cdfl+_unet_0.01_%.4f.pth' % (
                                        epoch, previous_best_dice)))


if __name__ == '__main__':

    cfg = yaml.load(open(args.config, "r"), Loader=yaml.Loader)

    cfg['n_gpu'] = args.gpus

    if args.ddp:
        os.environ['MASTER_ADDR'] = '127.0.0.1'
        os.environ['MASTER_PORT'] = str(args.port)
        os.environ["PL_TORCH_DISTRIBUTED_BACKEND"] = "gloo"

    if args.ddp:
        mp.spawn(main, nprocs=cfg['n_gpu'], args=(cfg['n_gpu'], cfg, args))
    else:
        main(-1, 1, cfg, args)