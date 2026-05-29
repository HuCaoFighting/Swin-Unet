from os.path import split
import argparse
import logging
import os
import random
import sys

import cv2
import numpy as np
import torch
import torch.backends.cudnn as cudnn
from torch.nn.modules.loss import CrossEntropyLoss
from torch.utils.data import DataLoader
from tqdm import tqdm

from config import get_config
from datasets.dataset_fundus import FundusDataset  
from networks.vision_transformer import SwinUnet as ViT_seg
from utils import DiceLoss

parser = argparse.ArgumentParser()
parser.add_argument('--root_path', type=str,
                    default='./Fundus',
                    help='root dir for validation data')  
parser.add_argument('--dataset', type=str,
                    default='Fundus', help='experiment_name')
parser.add_argument('--num_classes', type=int,
                    default=2, help='output channel of network')
parser.add_argument('--list_dir', type=str,
                    default='./lists/lists_Fundus', help='list dir')
parser.add_argument('--output_dir', type=str, help='output dir')
parser.add_argument('--max_iterations', type=int, default=30000, help='maximum epoch number to train')
parser.add_argument('--max_epochs', type=int, default=150, help='maximum epoch number to train')
parser.add_argument('--batch_size', type=int, default=24,
                    help='batch_size per gpu')
parser.add_argument('--img_size', type=int, default=224, help='input patch size of network input')
parser.add_argument('--is_savenii', action="store_true", help='whether to save prediction images')
parser.add_argument('--test_save_dir', type=str, default='../predictions', help='saving prediction path')
parser.add_argument('--deterministic', type=int, default=1, help='whether use deterministic training')
parser.add_argument('--base_lr', type=float, default=0.01, help='segmentation network learning rate')
parser.add_argument('--seed', type=int, default=1234, help='random seed')
parser.add_argument('--cfg', type=str, required=True, metavar="FILE", help='path to config file', )
parser.add_argument(
    "--opts",
    help="Modify config options by adding 'KEY VALUE' pairs. ",
    default=None,
    nargs='+',
)
parser.add_argument('--zip', action='store_true', help='use zipped dataset instead of folder dataset')
parser.add_argument('--cache-mode', type=str, default='part', choices=['no', 'full', 'part'],
                    help='no: no cache, '
                         'full: cache all data, '
                         'part: sharding the dataset into nonoverlapping pieces and only cache one piece')
parser.add_argument('--resume', help='resume from checkpoint')
parser.add_argument('--accumulation-steps', type=int, help="gradient accumulation steps")
parser.add_argument('--use-checkpoint', action='store_true',
                    help="whether to use gradient checkpointing to save memory")
parser.add_argument('--amp-opt-level', type=str, default='O1', choices=['O0', 'O1', 'O2'],
                    help='mixed precision opt level, if O0, no amp is used')
parser.add_argument('--tag', help='tag of experiment')
parser.add_argument('--eval', action='store_true', help='Perform evaluation only')
parser.add_argument('--throughput', action='store_true', help='Test throughput only')

parser.add_argument("--n_class", default=2, type=int)
parser.add_argument("--split_name", default="test", help="Directory of the input list")
parser.add_argument('--overlap', type=float, default=0.5, help='sliding window overlap rate (0~1)')

args = parser.parse_args()
config = get_config(args)


def sliding_window_inference(image, model, num_classes, patch_size, overlap=0.5):
    if len(image.shape) == 4 and image.shape[-1] == 3:
        image = image.permute(0, 3, 1, 2) # [1, H, W, 3] -> [1, 3, H, W]

    b, c, h, w = image.size()
    patch_h, patch_w = patch_size
    full_prob = torch.zeros((b, num_classes, h, w), device=image.device)
    count_map = torch.zeros((b, 1, h, w), device=image.device)
    stride_h = int(patch_h * (1 - overlap))
    stride_w = int(patch_w * (1 - overlap))
    stride_h = max(1, stride_h)
    stride_w = max(1, stride_w)
    y_steps = list(range(0, h - patch_h + 1, stride_h))
    x_steps = list(range(0, w - patch_w + 1, stride_w))
    if y_steps[-1] + patch_h < h:
        y_steps.append(h - patch_h)
    if x_steps[-1] + patch_w < w:
        x_steps.append(w - patch_w)
    with torch.no_grad():
        for y in y_steps:
            for x in x_steps:
                patch = image[:, :, y:y+patch_h, x:x+patch_w]
                patch_out = model(patch)
                patch_prob = torch.softmax(patch_out, dim=1)
                full_prob[:, :, y:y+patch_h, x:x+patch_w] += patch_prob
                count_map[:, :, y:y+patch_h, x:x+patch_w] += 1.0
    full_prob /= count_map
    return full_prob


def inference(args, model, test_save_path=None):
    db_test = FundusDataset(base_dir=args.volume_path, split=args.split_name)
    testloader = DataLoader(db_test, batch_size=1, shuffle=False, num_workers=1)
    logging.info("{} test images inside dataset".format(len(testloader)))
    
    model.eval()
    ce_loss_func = CrossEntropyLoss()
    dice_loss_func = DiceLoss(args.num_classes)
    
    total_ce_loss = 0.0
    total_dice_loss = 0.0
    total_loss = 0.0
    
    for i_batch, sampled_batch in tqdm(enumerate(testloader), total=len(testloader)):
        image, label, case_name = sampled_batch["image"].cuda(), sampled_batch["label"].cuda(), sampled_batch['case_name'][0]
        if image.dtype == torch.uint8:
            image = image.float() / 255.0
        if image.shape[-1] == 3:
            image = image.permute(0, 3, 1, 2)
        full_prob = sliding_window_inference(
            image, model, 
            num_classes=args.num_classes, 
            patch_size=[args.img_size, args.img_size], 
            overlap=args.overlap
        )
        label_long = label.long()
        loss_ce = ce_loss_func(full_prob, label_long)
        loss_dice = dice_loss_func(full_prob, label, softmax=False) 
        loss = 0.4 * loss_ce + 0.6 * loss_dice
        
        total_ce_loss += loss_ce.item()
        total_dice_loss += loss_dice.item()
        total_loss += loss.item()
        prob_vessel = full_prob[0, 1, :, :].cpu().numpy()
        pred_map = (prob_vessel > 0.2).astype(np.uint8)
        # pred_map = torch.argmax(full_prob, dim=1).squeeze(0).cpu().numpy().astype(np.uint8)
        logging.info('idx %d case %s | Whole Image Loss: %.4f (CE: %.4f, Dice: %.4f)' % (
            i_batch, case_name, loss.item(), loss_ce.item(), loss_dice.item()))
        if test_save_path:
            save_img = pred_map * 255 if args.num_classes == 2 else pred_map * (255 // (args.num_classes - 1))
            save_name = os.path.join(test_save_path, case_name)
            cv2.imwrite(save_name, save_img)
    num_samples = len(testloader)
    logging.info('==================================================')
    logging.info('Average Test Loss on Whole Images: %.4f' % (total_loss / num_samples))
    logging.info('Average CE Loss: %.4f | Average Dice Loss: %.4f' % (total_ce_loss / num_samples, total_dice_loss / num_samples))
    return "Testing Finished!"


if __name__ == "__main__":
    if not args.deterministic:
        cudnn.benchmark = True
        cudnn.deterministic = False
    else:
        cudnn.benchmark = False
        cudnn.deterministic = True
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed(args.seed)

    dataset_name = args.dataset
    dataset_config = {
        'Fundus': {
            'root_path': args.root_path,
            'list_dir': args.list_dir,
            'num_classes': args.n_class,
        },
    }
    
    if dataset_name not in dataset_config:
        dataset_config[dataset_name] = {
            'root_path': args.root_path,
            'list_dir': args.list_dir,
            'num_classes': args.n_class,
        }

    args.num_classes = dataset_config[dataset_name]['num_classes']
    args.volume_path = dataset_config[dataset_name]['root_path']
    args.list_dir = dataset_config[dataset_name]['list_dir']

    net = ViT_seg(config, img_size=args.img_size, num_classes=args.num_classes).cuda()

    snapshot = os.path.join(args.output_dir, 'best_model.pth')
    if not os.path.exists(snapshot):
        snapshot = snapshot.replace('best_model', 'epoch_' + str(args.max_epochs - 1))
    msg = net.load_state_dict(torch.load(snapshot))
    print("Loaded Swin-Unet weights from:", snapshot, msg)
    snapshot_name = snapshot.split('/')[-1]

    log_folder = './test_log/test_log_' + args.dataset
    os.makedirs(log_folder, exist_ok=True)
    logging.basicConfig(filename=log_folder + '/' + snapshot_name + ".txt", level=logging.INFO,
                        format='[%(asctime)s.%(msecs)03d] %(message)s', datefmt='%H:%M:%S')
    logging.getLogger().addHandler(logging.StreamHandler(sys.stdout))
    logging.info(str(args))

    if args.is_savenii:
        args.test_save_dir = os.path.join(args.output_dir, "predictions")
        test_save_path = args.test_save_dir
        os.makedirs(test_save_path, exist_ok=True)
    else:
        test_save_path = None
    inference(args, net, test_save_path)