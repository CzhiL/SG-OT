# Not All Tokens Matter: Semantic-Guided Token-Selective Optimal Transport for Brain-Image Alignment

This repository is the official implementation of SG-OT. 

Our codebase is developed based on [OT](https://github.com/NKUShaw/OT-Alignment4brain-to-image), which itself is built upon the [UMBRAE](https://github.com/weihaox/UMBRAE).


## Usage
For detailed data preparation and the core training procedures, please refer to [UMBRAE](https://github.com/weihaox/UMBRAE).

The captions used in our experiments are obtained from the [COCO](https://cocodataset.org/#home).

### Training

#### Single-Subject Training

```bash
accelerate launch --num_processes=1 --num_machines=1 --gpu_ids='0' train_brainx_ot.py \
    --data_path 'nsd_data' --fmri_encoder 'brainxs' --batch_size 56 --num_epochs 243 \ 
    --model_save_path 'train_logs/single_subject/sub01_dim1024' --subj 1 --coco_dir 'coco_data'
```

#### Cross-Subject Training

```bash
accelerate launch --num_processes=1 --num_machines=1 --gpu_ids='0' train_brainx_ot.py \
    --data_path 'nsd_data' --fmri_encoder 'brainx' --batch_size 56 --num_epochs 243 \ 
    --model_save_path 'train_logs/cross_subject' --subj 1 2 5 7 --coco_dir 'coco_data'
```    

### Inference

#### Single-Subject Inference

```bash
python3 inference.py --prompt 'Describe this image <image> as simply as possible.' --data_path 'nsd_data' \ 
    --subj 1 --brainx_path 'train_logs/single_subject/sub01_dim1024/last_epoch.pth' \ 
    --save_path 'results/brainxs/sub01' --fmri_encoder  'brainxs'
```  

#### Cross-Subject Inference

```bash
python3 inference.py --prompt 'Describe this image <image> as simply as possible.' --data_path 'nsd_data' \ 
    --subj 1 --brainx_path 'train_logs/cross_subject/last_epoch.pth' \ 
    --save_path 'results/brainx/sub01' --fmri_encoder  'brainx'
```  

### Evaluation
The benchmark, including groundtruth data, evaluation scripts, and baseline results, is in [brainhub](https://github.com/weihaox/BrainHub)

```bash
cd BrainHub
python3 eval_caption.py train_logs/cross_subject/sub01_dim1024/fmricap.json \
        data/processing/caption/test_images --references_json data/caption/fmri_cococap.json
```
