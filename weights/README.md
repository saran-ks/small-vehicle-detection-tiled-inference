# Model weights

Trained weights (produced by the Kaggle training notebooks):

| File | Produced by | Description |
|---|---|---|
| `visdrone_ft_best.pt` | `notebooks/01_train_transfer_learning.ipynb` | Model B – YOLOv8s, COCO-pretrained, fine-tuned on VisDrone (used by the app) |
| `visdrone_scratch_best.pt` | `notebooks/02_train_from_scratch.ipynb` | Model A – YOLOv8s trained from random weights |

Each file is about 23 MB and is also available in the **Output** of the corresponding Kaggle notebook.
The web app stops with an error if `visdrone_ft_best.pt` is missing (it does not fall back to weights that were not trained
on VisDrone); set the environment variable `WEIGHTS` to use another file.

SHA-256 (checked by `notebooks/03_evaluation_and_analysis.ipynb` before evaluation):
- `visdrone_ft_best.pt`: `807424036d7ca562338fd5dab3a8a63672e5f56c5416488caa44f171992209fd`
- `visdrone_scratch_best.pt`: `d25f837163077c1fc3ffd61f14d59e5308500a7f4fece2fbb4e76a712c7d0ac9`
