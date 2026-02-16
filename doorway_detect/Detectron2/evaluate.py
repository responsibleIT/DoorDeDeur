# Imports
import numpy as np
import torch
import json
import random
import cv2
import yaml
import os
import tensorflow as tf

from roboflow import Roboflow

# Model imports
import detectron2

# Basic setup for detectron2
# Logger
from detectron2.utils.logger import setup_logger

# Import some common detectron2 utilities
from detectron2 import model_zoo
from detectron2.engine import DefaultPredictor
from detectron2.config import get_cfg
from detectron2.utils.visualizer import Visualizer, ColorMode
from detectron2.data import MetadataCatalog, DatasetCatalog
from detectron2.engine import DefaultTrainer
from detectron2.evaluation import COCOEvaluator
from detectron2.data.datasets import register_coco_instances

def main():
    # Print versions
    os.environ['TORCH_USE_CUDA_DSA'] = "1"
    os.environ['CUDA_LAUNCH_BLOCKING'] = "1"
    TORCH_VERSION = ".".join(torch.__version__.split(".")[:2])
    CUDA_VERSION = torch.__version__.split("+")[-1]
    device = torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu')

    # Get the door dataset
    rf = Roboflow(api_key="ncVpdCcZjhVATWSK8mkH")
    project = rf.workspace("tim-dantzig-33xil").project("door-uaqod")
    version = project.version(2)
    dataset = version.download("coco")

    # Applying custom dataset to detectron2
    register_coco_instances("door", {}, os.getcwd() + "\\Door-2\\train\\_annotations.coco.json", os.getcwd() + '\\Door-2\\train')

    setup_logger()

    # Load the configuration
    cfg = get_cfg()
    cfg.merge_from_file(model_zoo.get_config_file("COCO-Detection/faster_rcnn_R_50_FPN_3x.yaml"))
    cfg.DATASETS.TRAIN = ("door",)
    cfg.DATASETS.TEST = ()
    cfg.DATALOADER.NUM_WORKERS = 2
    # Let training initialize from model zoo
    cfg.MODEL.WEIGHTS = model_zoo.get_checkpoint_url("COCO-InstanceSegmentation/mask_rcnn_R_50_FPN_3x.yaml")
    # The real "batch size" in deep learning terms
    cfg.SOLVER.IMS_PER_BATCH = 2
    # Learning rate (maybe needs some toying)
    cfg.SOLVER.BASE_LR = 0.00025
    # More iterations takes longer but improves accuracy
    cfg.SOLVER.MAX_ITER = 600
    # Don't decay the learning rate
    cfg.SOLVER.STEPS = []
    # The number of images per batch is 512
    cfg.MODEL.ROI_HEADS.BATCH_SIZE_PER_IMAGE = 512
    # There is only one class: Door
    cfg.MODEL.ROI_HEADS.NUM_CLASSES = 2 

    # Inference should use the config with parameters that are used in training
    # cfg now already contains everything we've set previously. We changed it a little bit for inference:
    cfg.MODEL.WEIGHTS = os.path.join(cfg.OUTPUT_DIR, "model_final.pth")  # path to the model we just trained
    cfg.MODEL.ROI_HEADS.SCORE_THRESH_TEST = 0.7   # set a custom testing threshold
    predictor = DefaultPredictor(cfg)

    # Ensure the output directory exists
    output_dir = "../../test-set"
    os.makedirs(output_dir, exist_ok=True)

    # Evaluation folder with images
    eval_folder = "../../test-set"
    eval_images = [f for f in os.listdir(eval_folder) if f.endswith(('.png', '.jpg', '.jpeg'))]

    for i, image_name in enumerate(eval_images):
        im_path = os.path.join(eval_folder, image_name)
        im = cv2.imread(im_path)
        outputs = predictor(im)  # format is documented at https://detectron2.readthedocs.io/tutorials/models.html#model-output-format
        v = Visualizer(im[:, :, ::-1],
                    metadata=MetadataCatalog.get(cfg.DATASETS.TRAIN[0]), 
                    scale=0.5, 
                    instance_mode=ColorMode.IMAGE_BW   # remove the colors of unsegmented pixels. This option is only available for segmentation models
        )
        out = v.draw_instance_predictions(outputs["instances"].to("cpu"))
        output_path = os.path.join(output_dir, f"output_{i}.jpg")
        cv2.imwrite(output_path, out.get_image()[:, :, ::-1])
        print(f"Saved output image to {output_path}")

if __name__ == '__main__':
    main()
