import os
import numpy as np
import torch
from medpy import metric
from scipy.ndimage import zoom
import torch.nn as nn
import torch.nn.functional as F
import imageio
from einops import repeat
from sklearn.metrics import roc_curve
import cv2
import random
from PIL import Image

class Focal_loss(nn.Module):
    def __init__(self, alpha=0.25, gamma=2, num_classes=3, size_average=True):
        super(Focal_loss, self).__init__()
        self.size_average = size_average
        if isinstance(alpha, list):
            assert len(alpha) == num_classes
            print(f'Focal loss alpha={alpha}, will assign alpha values for each class')
            self.alpha = torch.Tensor(alpha)
        else:
            assert alpha < 1
            print(f'Focal loss alpha={alpha}, will shrink the impact in background')
            self.alpha = torch.zeros(num_classes)
            self.alpha[0] = alpha
            self.alpha[1:] = 1 - alpha
        self.gamma = gamma
        self.num_classes = num_classes

    def forward(self, preds, labels):
        """
        Calc focal loss
        :param preds: size: [B, N, C] or [B, C], corresponds to detection and classification tasks  [B, C, H, W]: segmentation
        :param labels: size: [B, N] or [B]  [B, H, W]: segmentation
        :return:
        """
        self.alpha = self.alpha.to(preds.device)
        preds = preds.permute(0, 2, 3, 1).contiguous()
        preds = preds.view(-1, preds.size(-1))
        B, H, W = labels.shape
        assert B * H * W == preds.shape[0]
        assert preds.shape[-1] == self.num_classes
        preds_logsoft = F.log_softmax(preds, dim=1)  # log softmax
        preds_softmax = torch.exp(preds_logsoft)  # softmax

        preds_softmax = preds_softmax.gather(1, labels.view(-1, 1))
        preds_logsoft = preds_logsoft.gather(1, labels.view(-1, 1))
        alpha = self.alpha.gather(0, labels.view(-1))
        loss = -torch.mul(torch.pow((1 - preds_softmax), self.gamma),
                          preds_logsoft)  # torch.low(1 - preds_softmax) == (1 - pt) ** r

        loss = torch.mul(alpha, loss.t())
        if self.size_average:
            loss = loss.mean()
        else:
            loss = loss.sum()
        return loss


class DiceLoss(nn.Module):
    def __init__(self, n_classes):
        super(DiceLoss, self).__init__()
        self.n_classes = n_classes

    def _one_hot_encoder(self, input_tensor):
        tensor_list = []
        for i in range(self.n_classes):
            temp_prob = input_tensor == i  # * torch.ones_like(input_tensor)
            tensor_list.append(temp_prob.unsqueeze(1))
        output_tensor = torch.cat(tensor_list, dim=1)
        return output_tensor.float()

    def _dice_loss(self, score, target):
        target = target.float()
        smooth = 1e-5
        intersect = torch.sum(score * target)
        y_sum = torch.sum(target * target)
        z_sum = torch.sum(score * score)
        loss = (2 * intersect + smooth) / (z_sum + y_sum + smooth)
        loss = 1 - loss
        return loss

    def forward(self, inputs, target, weight=None, softmax=False):
        if softmax:
            inputs = torch.softmax(inputs, dim=1)
        target = self._one_hot_encoder(target)
        if weight is None:
            weight = [1] * self.n_classes
        assert inputs.size() == target.size(), 'predict {} & target {} shape do not match'.format(inputs.size(),
                                                                                                  target.size())
        class_wise_dice = []
        loss = 0.0
        for i in range(0, self.n_classes):
            dice = self._dice_loss(inputs[:, i], target[:, i])
            class_wise_dice.append(1.0 - dice.item())
            loss += dice * weight[i]
        return loss / self.n_classes

def FPR_np(y_pred, y_true):
    """
    :param y_pred: prediction
    :param y_true: target ground-truth
    :return: sensitivity
    """

    y_true_f = y_true.flatten()
    y_pred_f = y_pred.flatten()
    fpr, tpr, thre = roc_curve(y_true_f, y_pred_f)
    index = list(thre).index(1)
    FPR = fpr[index]
    TPR = tpr[index]
    return FPR,TPR

def calculate_metric_percase(pred, gt):
    pred[pred > 0] = 1
    gt[gt > 0] = 1
    if pred.sum() > 0 and gt.sum() > 0:
        dice = metric.binary.dc(pred, gt)
        hd95 = metric.binary.hd95(pred, gt)
        jc = metric.binary.jc(pred, gt)
        precision = metric.binary.precision(pred, gt)
        fpr, tpr = FPR_np(pred, gt)
        return dice, hd95, jc, precision, tpr
    elif pred.sum() > 0 and gt.sum() == 0:
        return 0, 0, 0, 0, 0
    else:
        return 0, 0, 0, 0, 0



def test_single_volume(local_rank, image, label, net_d, net_u, classes, patch_size=[320, 320], input_size=[224, 224]):
    image, label = image.squeeze(0).cpu().detach().numpy(), label.squeeze(0).cpu().detach().numpy()
    net_d.cuda()
    net_u.cuda()
    if len(image.shape) == 3:
        prediction = np.zeros_like(label)
        for ind in range(image.shape[0]):
            slice = image[ind, :, :]
            x, y = slice.shape[0], slice.shape[1]
            if x != input_size[0] or y != input_size[1]:
                slice = zoom(slice, (input_size[0] / x, input_size[1] / y), order=3)  # previous using 0
            new_x, new_y = slice.shape[0], slice.shape[1]  # [input_size[0], input_size[1]]
            if new_x != patch_size[0] or new_y != patch_size[1]:
                slice = zoom(slice, (patch_size[0] / new_x, patch_size[1] / new_y), order=3)  # previous using 0, patch_size[0], patch_size[1]
            inputs = torch.from_numpy(slice).unsqueeze(0).unsqueeze(0).float().cuda()
            inputs = repeat(inputs, 'b c h w -> b (repeat c) h w', repeat=3)
            net_d.eval()
            net_u.eval()
            with torch.no_grad():
                feature_d, pred_d = net_d(inputs)
                feature_u, pred_u = net_u(inputs)
                pred1 = pred_d
                pred2 = pred_u
                output_masks = 0.7 * pred1 + 0.3 * pred2
                # output_masks = pred1
                out = torch.argmax(torch.softmax(output_masks, dim=1), dim=1).squeeze(0)
                out = out.cpu().detach().numpy()
                out_h, out_w = out.shape
                if x != out_h or y != out_w:
                    pred = zoom(out, (x / out_h, y / out_w), order=0)
                else:
                    pred = out
                prediction[ind] = pred
    else:
        x, y = image.shape[-2:]
        if x != patch_size[0] or y != patch_size[1]:
            image = zoom(image, (patch_size[0] / x, patch_size[1] / y), order=3)
        inputs = torch.from_numpy(image).unsqueeze(
            0).unsqueeze(0).float().cuda()
        inputs = repeat(inputs, 'b c h w -> b (repeat c) h w', repeat=3)
        net_d.eval()
        net_u.eval()
        with torch.no_grad():
            feature_d, pred_d = net_d(inputs)
            feature_u, pred_u = net_u(inputs)
            pred1 = pred_d
            pred2 = pred_u
            output_masks = 0.7 * pred1 + 0.3 * pred2
            out = torch.argmax(torch.softmax(output_masks, dim=1), dim=1).squeeze(0)
            prediction = out.cpu().detach().numpy()
            if x != patch_size[0] or y != patch_size[1]:
                prediction = zoom(prediction, (x / patch_size[0], y / patch_size[1]), order=0)
    metric_list = []
    for i in range(1, classes):
        metric_list.append(calculate_metric_percase(prediction == i, label == i))
    return metric_list

def draw_pic_pred(save_path, image, label, net_d, net_u, classes, patch_size=[512, 512], input_size=[224, 224]):
    image, label = image.squeeze(0).cpu().detach().numpy(), label.squeeze(0).cpu().detach().numpy()
    net_d.cuda()
    net_u.cuda()
    for ind in range(image.shape[0]):
        slice = image[ind, :, :]
        ground_turth = label[ind, :, :]
        x, y = slice.shape[0], slice.shape[1]
        if x != input_size[0] or y != input_size[1]:
            slice = zoom(slice, (input_size[0] / x, input_size[1] / y), order=3)  # previous using 0
        new_x, new_y = slice.shape[0], slice.shape[1]  # [input_size[0], input_size[1]]
        if new_x != patch_size[0] or new_y != patch_size[1]:
            slice = zoom(slice, (patch_size[0] / new_x, patch_size[1] / new_y),
                         order=3)  # previous using 0, patch_size[0], patch_size[1]
        inputs = torch.from_numpy(slice).unsqueeze(0).unsqueeze(0).float().cuda()
        original_img = inputs
        inputs = repeat(inputs, 'b c h w -> b (repeat c) h w', repeat=3)
        net_d.eval()
        net_u.eval()
        with torch.no_grad():
            feature_d, pred_d = net_d(inputs)
            feature_u, pred_u = net_u(inputs)
            pred1 = pred_d
            pred2 = pred_u
            output_masks = 0.7 * pred1 + 0.3 * pred2
            # output_masks = pred1
            out = torch.argmax(torch.softmax(output_masks, dim=1), dim=1).squeeze(0)
            out = out.cpu().detach().numpy()
            out_h, out_w = out.shape
            if x != out_h or y != out_w:
                pred = zoom(out, (x / out_h, y / out_w), order=0)
            else:
                pred = out
        vis_save(original_img, pred, save_path)


    return 1

def vis_save(original_img, pred, save_path):
    blue = [30, 144, 255]  # aorta
    green = [0, 255, 0]  # gallbladder
    red = [255, 0, 0]  # left kidney
    cyan = [0, 255, 255]  # right kidney
    pink = [255, 0, 255]  # liver
    yellow = [255, 255, 0]  # pancreas
    purple = [128, 0, 255]  # spleen
    orange = [255, 128, 0]  # stomach
    original_img = original_img.squeeze(0).squeeze(0).cpu().detach().numpy()
    my_min = np.min(original_img)
    my_max = np.max(original_img)
    original_img = (original_img - my_min) / (my_max - my_min)
    original_img = original_img * 255.0
    original_img = original_img.astype(np.uint8)
    original_img = cv2.cvtColor(original_img, cv2.COLOR_GRAY2BGR)
    pred = pred.astype(np.uint8)
    pred = cv2.cvtColor(pred, cv2.COLOR_GRAY2BGR)
    original_img = np.where(pred == 1, np.full_like(original_img, blue), original_img)
    original_img = np.where(pred == 2, np.full_like(original_img, green), original_img)
    original_img = np.where(pred == 3, np.full_like(original_img, red), original_img)
    original_img = np.where(pred == 4, np.full_like(original_img, cyan), original_img)
    original_img = np.where(pred == 5, np.full_like(original_img, pink), original_img)
    original_img = np.where(pred == 6, np.full_like(original_img, yellow), original_img)
    original_img = np.where(pred == 7, np.full_like(original_img, purple), original_img)
    original_img = np.where(pred == 8, np.full_like(original_img, orange), original_img)
    original_img = cv2.cvtColor(original_img, cv2.COLOR_BGR2RGB)
    name = generate_random_str(randomlength=16) + '.png'
    cv2.imwrite(os.path.join(save_path, name), original_img)

def generate_random_str(randomlength=16):
    """
    生成一个指定长度的随机字符串
    """
    random_str = ''
    base_str = 'ABCDEFGHIGKLMNOPQRSTUVWXYZabcdefghigklmnopqrstuvwxyz'
    length = len(base_str) - 1
    for i in range(randomlength):
        random_str += base_str[random.randint(0, length)]
    return random_str

def test_single_model_volume(local_rank, image, label, net, classes, patch_size=[320, 320], input_size=[224, 224]):
    image, label = image.squeeze(0).cpu().detach().numpy(), label.squeeze(0).cpu().detach().numpy()
    net.cuda()
    if len(image.shape) == 3:
        prediction = np.zeros_like(label)
        for ind in range(image.shape[0]):
            slice = image[ind, :, :]
            x, y = slice.shape[0], slice.shape[1]
            if x != input_size[0] or y != input_size[1]:
                slice = zoom(slice, (input_size[0] / x, input_size[1] / y), order=3)  # previous using 0
            new_x, new_y = slice.shape[0], slice.shape[1]  # [input_size[0], input_size[1]]
            if new_x != patch_size[0] or new_y != patch_size[1]:
                slice = zoom(slice, (patch_size[0] / new_x, patch_size[1] / new_y), order=3)  # previous using 0, patch_size[0], patch_size[1]
            inputs = torch.from_numpy(slice).unsqueeze(0).unsqueeze(0).float().cuda()
            inputs = repeat(inputs, 'b c h w -> b (repeat c) h w', repeat=3)
            net.eval()
            with torch.no_grad():
                _, pred = net(inputs)
                output_masks = pred
                # outputs, outputs_aux1, outputs_aux2, outputs_aux3 = net(inputs)
                # output_masks = (outputs + outputs_aux1 + outputs_aux2 + outputs_aux3) / 4
                # output_masks = outputs
                out = torch.argmax(torch.softmax(output_masks, dim=1), dim=1).squeeze(0)
                out = out.cpu().detach().numpy()
                out_h, out_w = out.shape
                if x != out_h or y != out_w:
                    pred = zoom(out, (x / out_h, y / out_w), order=0)
                else:
                    pred = out
                prediction[ind] = pred
    else:
        x, y = image.shape[-2:]
        if x != patch_size[0] or y != patch_size[1]:
            image = zoom(image, (patch_size[0] / x, patch_size[1] / y), order=3)
        inputs = torch.from_numpy(image).unsqueeze(
            0).unsqueeze(0).float().cuda()
        inputs = repeat(inputs, 'b c h w -> b (repeat c) h w', repeat=3)
        net.eval()
        with torch.no_grad():
            _, pred = net(inputs)
            output_masks = pred
            out = torch.argmax(torch.softmax(output_masks, dim=1), dim=1).squeeze(0)
            prediction = out.cpu().detach().numpy()
            if x != patch_size[0] or y != patch_size[1]:
                prediction = zoom(prediction, (x / patch_size[0], y / patch_size[1]), order=0)
    metric_list = []
    for i in range(1, classes + 1):
        metric_list.append(calculate_metric_percase(prediction == i, label == i))
    return metric_list

def test_acdc_single_model_volume(image, label, model, classes, patch_size=[256, 256]):
    image, label = image.squeeze(0).cpu().detach().numpy(), label.squeeze(0).cpu().detach().numpy()
    prediction = np.zeros_like(label)
    i = 0
    for ind in range(image.shape[0]):
        slice = image[ind, :, :]
        x, y = slice.shape[0], slice.shape[1]
        slice = zoom(slice, (patch_size[0] / x, patch_size[1] / y), order=0)
        input = torch.from_numpy(slice).unsqueeze(0).unsqueeze(0).float().cuda()
        input = repeat(input, 'b c h w -> b (repeat c) h w', repeat=3)
        model.eval()
        with torch.no_grad():
            _, output = model(input)
            if len(output) > 1:
                output = output[0]
            out = torch.argmax(torch.softmax(output, dim=1), dim=1).squeeze(0)
            out = out.cpu().detach().numpy()
            pred = zoom(out, (x / patch_size[0], y / patch_size[1]), order=0)
            prediction[ind] = pred
            i = i + 1
    metric_list = []
    for i in range(1, classes):
        metric_list.append(calculate_metric_percase(prediction == i, label == i))
    return metric_list


def test_acdc_tow_model_volume(image, label, model_d, model_u, classes, patch_size=[256, 256]):
    image, label = image.squeeze(0).cpu().detach().numpy(), label.squeeze(0).cpu().detach().numpy()
    prediction = np.zeros_like(label)
    for ind in range(image.shape[0]):
        slice = image[ind, :, :]
        x, y = slice.shape[0], slice.shape[1]
        slice = zoom(slice, (patch_size[0] / x, patch_size[1] / y), order=0)
        input = torch.from_numpy(slice).unsqueeze(0).unsqueeze(0).float().cuda()
        input = repeat(input, 'b c h w -> b (repeat c) h w', repeat=3)
        model_d.eval()
        model_u.eval()
        with torch.no_grad():
            _, output_d = model_d(input)
            _, output_u = model_u(input)
            output = (output_d + output_u) / 2
            if len(output) > 1:
                output = output[0]
            out = torch.argmax(torch.softmax(output, dim=1), dim=1).squeeze(0)
            out = out.cpu().detach().numpy()
            pred = zoom(out, (x / patch_size[0], y / patch_size[1]), order=0)
            prediction[ind] = pred
    metric_list = []
    for i in range(1, classes):
        metric_list.append(calculate_metric_percase(prediction == i, label == i))
    return metric_list

def sigmoid_rampup(current, rampup_length):
    """Exponential rampup from https://arxiv.org/abs/1610.02242"""
    if rampup_length == 0:
        return 1.0
    else:
        current = np.clip(current, 0.0, rampup_length)
        phase = 1.0 - current / rampup_length
        return float(np.exp(-5.0 * phase * phase))


def entropy_loss(p, C=2):
    y1 = -1 * torch.sum(p * torch.log(p + 1e-6), dim=1) / \
        torch.tensor(np.log(C)).cuda()
    ent = torch.mean(y1)

    return ent

def test_clinic_single_model_volume(image, label, model, classes):
    image, label = image.cuda(), label.squeeze(0).cpu().detach().numpy()
    model.cuda()
    model.eval()
    with torch.no_grad():
        _, output = model(image)
        out = torch.argmax(torch.softmax(output, dim=1), dim=1).squeeze(0)
        out = out.cpu().detach().numpy()
    metric_list = []
    for i in range(1, classes):
        metric_list.append(calculate_metric_percase(out == i, label == i))
    return metric_list

def test_clinic_tow_model_volume(image, label, model_d, model_u, classes):
    image, label = image.cuda(), label.squeeze(0).cpu().detach().numpy()
    model_d.cuda()
    model_u.cuda()
    model_d.eval()
    model_u.eval()
    with torch.no_grad():
        _, output_d = model_d(image)
        _, output_u = model_u(image)
        output = output_d
        out = torch.argmax(torch.softmax(output, dim=1), dim=1).squeeze(0)
        out = out.cpu().detach().numpy()
    metric_list = []
    for i in range(1, classes):
        metric_list.append(calculate_metric_percase(out == i, label == i))
    return metric_list