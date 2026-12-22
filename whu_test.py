import ttach as tta
import multiprocessing.pool as mpp
import multiprocessing as mp
import time
from train_supervision import *
import argparse
from pathlib import Path
import cv2
import numpy as np
import torch

from torch import nn
from torch.utils.data import DataLoader
from tqdm import tqdm


def seed_everything(seed):
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = True


def label2rgb(mask):
    h, w = mask.shape[0], mask.shape[1]
    mask_rgb = np.zeros(shape=(h, w, 3), dtype=np.uint8)
    mask_convert = mask[np.newaxis, :, :]
    mask_rgb[np.all(mask_convert == 0, axis=0)] = [0, 102, 204]
    mask_rgb[np.all(mask_convert == 1, axis=0)] = [0, 0, 255]
    mask_rgb[np.all(mask_convert == 2, axis=0)] = [0, 255, 255]
    mask_rgb[np.all(mask_convert == 3, axis=0)] = [255, 0, 0]
    mask_rgb[np.all(mask_convert == 4, axis=0)] = [0, 167, 85]
    mask_rgb[np.all(mask_convert == 5, axis=0)] = [255, 255, 93]
    mask_rgb[np.all(mask_convert == 6, axis=0)] = [153, 102, 152]
    mask_rgb[np.all(mask_convert == 7, axis=0)] = [0, 0, 0]

    return mask_rgb


def img_writer(inp):
    (mask,  mask_id, rgb) = inp
    if rgb:
        mask_name_tif = mask_id + '.png'
        mask_tif = label2rgb(mask)
        cv2.imwrite(mask_name_tif, mask_tif)
    else:
        mask_png = mask.astype(np.uint8)
        mask_name_png = mask_id + '.png'
        cv2.imwrite(mask_name_png, mask_png)


def get_args():
    parser = argparse.ArgumentParser()
    arg = parser.add_argument
    arg("-c", "--config_path", type=Path, default=r'config/whusar/efraformer.py', help="Path to config")
    arg("-o", "--output_path", type=Path, default=None, help="Path where to save resulting masks. Defaults to config.test_output_dir + _<tta>.")
    arg("-t", "--tta", help="Test time augmentation.", default="none", choices=["none", "lr", "d4"])
    arg("--rgb", help="whether output rgb images", type=bool, default=True)
    return parser.parse_args()


def main():
    args = get_args()
    seed_everything(42)

    config = apply_exp_config(py2cfg(args.config_path), args.config_path)
    tta_tag = args.tta if args.tta in ('d4', 'lr') else 'none'
    output_path = resolve_test_output_path(config, args.config_path, tta_tag, args.output_path)
    test_log_path = resolve_test_log_path(config, args.config_path, tta_tag)
    setup_file_logging(test_log_path, header=f"TEST {config.dataset_name}/{config.exp_name} tta={tta_tag}")
    ckpt_path = os.path.join(config.weights_path, config.test_weights_name + '.ckpt')
    warn_versioned_checkpoints(config.weights_path, config.test_weights_name, is_train=False)
    print(f"[Test] config={args.config_path} | ckpt={ckpt_path} | tta={tta_tag} | out={output_path} | log={test_log_path}")
    output_path.mkdir(exist_ok=True, parents=True)

    model = Supervision_Train.load_from_checkpoint(ckpt_path, config=config)
    model.cuda(config.gpus[0])
    evaluator = Evaluator(num_class=config.num_classes)
    evaluator.reset()
    model.eval()
    if args.tta == "lr":
        transforms = tta.Compose(
            [
                tta.HorizontalFlip(),
                tta.VerticalFlip()
            ]
        )
        # model = tta.SegmentationTTAWrapper(model, transforms)
    elif args.tta == "d4":
        transforms = tta.Compose(
            [
                tta.HorizontalFlip(),
                tta.VerticalFlip(),
                tta.Rotate90(angles=[90]),
                tta.Scale(scales=[0.75, 1.0, 1.25, 1.5], interpolation='bicubic', align_corners=False)
            ]
        )
        # model = tta.SegmentationTTAWrapper(model, transforms)

    test_dataset = config.test_dataset

    with torch.no_grad():
        test_loader = DataLoader(
            test_dataset,
            batch_size=1,
            num_workers=4,
            pin_memory=True,
            drop_last=False,
        )
        results = []
        for input in tqdm(test_loader):
            if args.tta in ['d4', 'lr']:
                pred = None
                for transformer in transforms:
                    vis = transformer.augment_image(input['img'].cuda(config.gpus[0]))
                    ir = transformer.augment_image(input['ir'].cuda(config.gpus[0]).float())
                    dsm = transformer.augment_image(input['dsm'].cuda(config.gpus[0]).float())

                    aug_pred = model(vis, ir, dsm)
                    deaug_pred = transformer.deaugment_mask(aug_pred)
                    if pred is None:
                        pred = deaug_pred
                    else:
                        pred += deaug_pred
                raw_predictions = pred / len(transforms)
            else:
                raw_predictions = model(
                    input['img'].cuda(config.gpus[0]),
                    input['ir'].cuda(config.gpus[0]).float(),
                    input['dsm'].cuda(config.gpus[0]).float(),
                )

            image_ids = input["img_id"]
            masks_true = input['gt_semantic_seg']

            raw_predictions = nn.Softmax(dim=1)(raw_predictions)
            predictions = raw_predictions.argmax(dim=1)

            for i in range(raw_predictions.shape[0]):
                mask = predictions[i].cpu().numpy()
                evaluator.add_batch(pre_image=mask, gt_image=masks_true[i].cpu().numpy())
                mask_name = image_ids[i]
                results.append((mask, str(output_path / mask_name), args.rgb))
    t0 = time.time()
    mpp.Pool(processes=mp.cpu_count()).map(img_writer, results)
    t1 = time.time()
    img_write_time = t1 - t0
    print('images writing spends: {} s'.format(img_write_time))
    iou_per_class = evaluator.Intersection_over_Union()
    f1_per_class = evaluator.F1()
    OA = evaluator.OA()
    precision = evaluator.Precision()
    recall = evaluator.Recall()
    class_names = getattr(config, 'classes', None) or config.CLASSES
    for class_name, class_iou, class_f1 in zip(class_names, iou_per_class, f1_per_class):
        print('F1_{}:{}, IOU_{}:{}'.format(class_name, class_f1, class_name, class_iou))
    print('[7-class Table3] F1:{}, mIOU:{}, OA:{}, P:{}, R:{}'.format(
        np.nanmean(f1_per_class), np.nanmean(iou_per_class), OA,
        np.nanmean(precision), np.nanmean(recall)))
    print('[6-class excl. others] F1:{}, mIOU:{}, OA:{}, P:{}, R:{}'.format(
        np.nanmean(f1_per_class[:-1]), np.nanmean(iou_per_class[:-1]), OA,
        np.nanmean(precision[:-1]), np.nanmean(recall[:-1])))


if __name__ == "__main__":
    main()
