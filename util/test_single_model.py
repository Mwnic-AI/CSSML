import numpy as np
from util.my_utils import test_acdc_single_model_volume, test_acdc_tow_model_volume
from tqdm import tqdm
import torch

def inference(model, testloader, args):
    model.eval()
    with torch.no_grad():
        metric_list = 0.0
        for i_batch, sampled_batch in tqdm(enumerate(testloader)):
            image, label = sampled_batch['image'], sampled_batch['label']
            metric_i = test_acdc_single_model_volume(image, label, model, classes=args.num_classes, patch_size=[512, 512])
            metric_list += np.array(metric_i)
        metric_list = metric_list / len(testloader)
        performance = np.mean(metric_list, axis=0)[0]
        mean_hd95 = np.mean(metric_list, axis=0)[1]
        jc = np.mean(metric_list, axis=0)[2]
        precision = np.mean(metric_list, axis=0)[3]
        tpr = np.mean(metric_list, axis=0)[4]
        print('Testing performance : mean_dice : %f mean_hd95 : %f jc : %f precision : %f  tpr : %f' % (
        performance, mean_hd95, jc, precision, tpr))
        return performance, mean_hd95, jc, precision, tpr

def inference_tow_model(model_d, model_u, testloader, args):
    model_d.eval()
    model_u.eval()
    with torch.no_grad():
        metric_list = 0.0
        for i_batch, sampled_batch in tqdm(enumerate(testloader)):
            image, label = sampled_batch['image'], sampled_batch['label']
            metric_i = test_acdc_tow_model_volume(image, label, model_d, model_u, classes=args.num_classes, patch_size=[256, 256])
            metric_list += np.array(metric_i)
        metric_list = metric_list / len(testloader)
        performance = np.mean(metric_list, axis=0)[0]
        mean_hd95 = np.mean(metric_list, axis=0)[1]
        jc = np.mean(metric_list, axis=0)[2]
        precision = np.mean(metric_list, axis=0)[3]
        tpr = np.mean(metric_list, axis=0)[4]
        print('Testing performance : mean_dice : %f mean_hd95 : %f jc : %f precision : %f  tpr : %f' % (
        performance, mean_hd95, jc, precision, tpr))
        return performance, mean_hd95, jc, precision, tpr



def evaluate(model, loader, args):
    performance, mean_hd95, jc, precision, tpr = inference(model, loader, args)
    result = {}
    result['performance'] = performance
    result['mean_hd95'] = mean_hd95
    result['jc'] = jc
    result['precision'] = precision
    result['tpr'] = tpr
    return result

def evaluate_with_tow_model(model_d, model_u, loader, args):
    performance, mean_hd95, jc, precision, tpr = inference_tow_model(model_d, model_u, loader, args)
    result = {}
    result['performance'] = performance
    result['mean_hd95'] = mean_hd95
    result['jc'] = jc
    result['precision'] = precision
    result['tpr'] = tpr
    return result