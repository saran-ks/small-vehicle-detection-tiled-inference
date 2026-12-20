# Model weights

Trained weights (produced by the Kaggle training notebooks):

| File | Produced by | Description |
|---|---|---|
| `visdrone_ft_best.pt` | `notebooks/01_train_transfer_learning.ipynb` | Model B – YOLOv8s, COCO-pretrained, fine-tuned on VisDrone (used by the app) |
| `visdrone_scratch_best.pt` | `notebooks/02_train_from_scratch.ipynb` | Model A – YOLOv8s trained from random weights |

Each file is about 23 MB and is also available in the **Output** of the corresponding Kaggle notebook.
The web app falls back to the COCO-pretrained `yolov8s.pt` if `visdrone_ft_best.pt` is missing.
