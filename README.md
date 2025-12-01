# GeoNet - TensorFlow 2 Modernized

This is a **modernized TensorFlow 2 implementation** of the original GeoNet paper, updated to work with modern Python and CUDA versions.

**Original Paper:** GeoNet: Unsupervised Learning of Dense Depth, Optical Flow and Camera Pose (CVPR 2018)  
**Authors:** Zhichao Yin and Jianping Shi  
**Original Repository:** [https://github.com/yzcjtr/GeoNet](https://github.com/yzcjtr/GeoNet)  
**Paper:** [https://arxiv.org/abs/1803.02276](https://arxiv.org/abs/1803.02276)

<img src="misc/overview.jpg" width="550">

## What's New in This Fork

This repository has been updated from the original implementation to support modern development environments:

- ✅ **TensorFlow 2.x** compatibility (TensorFlow 2.12+)
- ✅ **Python 3** support (tested with Python 3.8+)
- ✅ **Modern CUDA** versions support
- ✅ Updated dependencies and library compatibility
- ✅ Maintained backward compatibility with original functionality
- ✅ All three tasks (depth, pose, flow) working with updated stack

The original implementation required Python 2.7, TensorFlow 1.1, and CUDA 8.0. This version brings the codebase into 2025 while preserving the original research contributions.

## Requirements

### System Requirements
- Python 3.8 or higher
- CUDA 11.x or higher (for GPU support)
- TensorFlow 2.12 or higher

### Installation

Install the required packages:
```bash
pip install -r requirements.txt
```

The main dependencies include:
- `tensorflow>=2.12.0`
- `tf-slim>=1.1.0`
- `numpy`
- `scipy`
- `opencv-python`
- `pillow`
- `matplotlib`
- `absl-py`

**Note:** This code uses TensorFlow 2's compatibility mode to maintain the original architecture while leveraging modern infrastructure.

## Data Preparation

For replicating results in all three tasks (monocular depth, camera pose, and optical flow), you need to download the following datasets and preprocess them into the required formats:

### [KITTI](http://www.cvlibs.net/datasets/kitti/index.php)
For **depth** and **flow** tasks, the training data is [KITTI raw dataset](http://www.cvlibs.net/datasets/kitti/raw_data.php). You can download them using the [official script](http://www.cvlibs.net/download.php?file=raw_data_downloader.zip).

For **pose** task, the training data is [KITTI odometry dataset](http://www.cvlibs.net/download.php?file=data_odometry_color.zip). You should also download the calibration files and ground truth poses (for evaluation).

After downloading the data, run the following command for preprocessing:
```bash
python data_geo/prepare_train_data.py --dataset_dir=/path/to/kitti/dataset/ --dataset_name=kitti_split --dump_root=/path/to/formatted/data/ --seq_length=3 --img_height=128 --img_width=416 --num_threads=16 --remove_static
```

**Dataset-specific parameters:**
- **Depth task:** `--dataset_name=kitti_raw_eigen` and `--seq_length=3`
- **Flow task:** `--dataset_name=kitti_raw_stereo` and `--seq_length=3`
- **Pose task:** `--dataset_name=kitti_odom` and `--seq_length=5`

### [Cityscapes](https://www.cityscapes-dataset.com/)
You can optionally pretrain the model on the Cityscapes dataset for any of the three tasks. The required training data includes:
- Image sequence: `leftImg8bit_sequence_trainvaltest.zip`
- Calibration file: `camera_trainvaltest.zip`

After downloading, run:
```bash
python data_geo/prepare_train_data.py --dataset_dir=/path/to/cityscapes/dataset/ --dataset_name='cityscapes' --dump_root=/path/to/formatted/data/ --seq_length=3 --img_height=171 --img_width=416 --num_threads=16
```

## Training

The code supports two training modes, corresponding to the stage-wise training strategy:
- **`train_rigid`** mode: For learning depth and pose
- **`train_flow`** mode: For direct or residual flow learning

### Training for Depth and Pose (train_rigid mode)

Run the following command:
```bash
python geonet_main.py --mode=train_rigid --dataset_dir=/path/to/formatted/data/ --checkpoint_dir=/path/to/save/ckpts/ --learning_rate=0.0002 --seq_length=3 --batch_size=4 --max_steps=350000
```

**Options:**
- Switch the network encoder using `--dispnet_encoder` flag (vgg or resnet50)
- Enable depth scale normalization (see [this paper](https://arxiv.org/abs/1712.00175)) with `--scale_normalize=True`
- For depth results: use `--seq_length=3`
- For pose results: use `--seq_length=5`

### Training for Optical Flow (train_flow mode)

Run the following command:
```bash
python geonet_main.py --mode=train_flow --dataset_dir=/path/to/formatted/data/ --checkpoint_dir=/path/to/save/ckpts/ --learning_rate=0.0002 --seq_length=3 --flownet_type=direct --max_steps=400000
```

**Options:**
- Choose flow type: `--flownet_type=direct` or `--flownet_type=residual`
- **For residual flow:** Specify `--init_ckpt_file` pointing to a model pretrained with `train_rigid` mode on the same dataset
- For residual flow, training for more than 200 epochs is recommended

### Pretrained Models

Pretrained models from the original implementation and their predictions are available at:  
**[Google Drive](https://drive.google.com/open?id=1VSGpdMrQ3dFKdher_2RteDfz7F0g57ZH)**

**Note:** These models were trained on different splits of KITTI as described in the original paper.

#### Depth Scale Normalization Results

Using `--scale_normalize=True` improves DepthNet performance on Eigen's split of KITTI:

| Abs Rel | Sq Rel | RMSE  | RMSE(log) | Acc.1 | Acc.2 | Acc.3 |
|---------|--------|-------|-----------|-------|-------|-------|
| 0.149   | 1.060  | 5.567 | 0.226     | 0.796 | 0.935 | 0.975 |

This improvement is not included in the original paper but is available in the **model_sn** subfolder of **geonet_depthnet**.

## Testing and Evaluation

Testing and evaluation scripts are provided for all three tasks.

### 1. Monocular Depth

**Test the model:**
```bash
python geonet_main.py --mode=test_depth --dataset_dir=/path/to/kitti/raw/dataset/ --init_ckpt_file=/path/to/trained/model/ --batch_size=1 --depth_test_split=eigen --output_dir=/path/to/save/predictions/
```

**Evaluate predictions:**
```bash
python kitti_eval/eval_depth.py --split=eigen --kitti_dir=/path/to/kitti/raw/dataset/ --pred_file=/path/to/predictions/
```

### 2. Camera Pose

**Step 1: Test the model** (requires KITTI odometry dataset with ground truth poses):
```bash
python geonet_main.py --mode=test_pose --dataset_dir=/path/to/kitti/odom/dataset/ --init_ckpt_file=/path/to/trained/model/ --batch_size=1 --seq_length=5 --pose_test_seq=9 --output_dir=/path/to/save/predictions/
```

**Step 2: Generate ground truth pose snippets:**
```bash
python kitti_eval/generate_pose_snippets.py --dataset_dir=/path/to/kitti/odom/dataset/ --output_dir=/path/to/save/gtruth/pose/snippets/ --seq_id=09 --seq_length=5
```

**Step 3: Evaluate predictions:**
```bash
python kitti_eval/eval_pose.py --gtruth_dir=/path/to/gtruth/pose/snippets/ --pred_dir=/path/to/predicted/pose/snippets/
```

### 3. Optical Flow

**Download required datasets:**
- [KITTI flow 2015 dataset](http://www.cvlibs.net/download.php?file=data_scene_flow.zip)
- [Multi-view extension](http://www.cvlibs.net/download.php?file=data_scene_flow_multiview.zip)

**Step 1: Format testing data** (use `seq_length=3` for replicating paper results):
```bash
python kitti_eval/generate_multiview_extension.py --dataset_dir=/path/to/data_scene_flow_multiview/ --calib_dir=/path/to/data_scene_flow_calib/ --dump_root=/path/to/formatted/testdata/ --cam_id=02 --seq_length=3
```

**Step 2: Test the model:**
```bash
python geonet_main.py --mode=test_flow --dataset_dir=/path/to/formatted/testdata/ --init_ckpt_file=/path/to/trained/model/ --flownet_type=direct --batch_size=1 --output_dir=/path/to/save/predictions/
```

**Step 3: Evaluate predictions:**
```bash
python kitti_eval/eval_flow.py --dataset_dir=/path/to/kitti_stereo_2015/ --pred_dir=/path/to/predictions/
```

## Migration Notes

If you're migrating from the original TensorFlow 1.x implementation:

- **Python Version:** Update to Python 3.8 or higher
- **TensorFlow:** Install TensorFlow 2.12+ instead of TensorFlow 1.1
- **CUDA:** Modern CUDA versions (11.x+) are now supported
- **Code Compatibility:** The API remains the same; all command-line arguments work identically
- **Performance:** Results should match the original implementation

## Troubleshooting

**Common Issues:**

1. **ImportError with tf_slim:** Ensure `TF_USE_LEGACY_KERAS=1` is set (handled automatically in the code)
2. **CUDA compatibility:** Make sure your CUDA version matches your TensorFlow installation
3. **Memory issues:** Reduce `--batch_size` if you encounter OOM errors

## Acknowledgements

This modernized version builds upon the excellent work of:
- **Original Authors:** [Zhichao Yin](https://github.com/yzcjtr) and Jianping Shi
- [Tinghui Zhou's SfMLearner](https://github.com/tinghuiz/SfMLearner)
- [Clément Godard's monodepth](https://github.com/mrharicot/monodepth)

## Citation

If you use this code in your research, please cite the original paper:
```bibtex
@inproceedings{yin2018geonet,
  title     = {GeoNet: Unsupervised Learning of Dense Depth, Optical Flow and Camera Pose},
  author    = {Yin, Zhichao and Shi, Jianping},
  booktitle = {CVPR},
  year      = {2018}
}
```

## License

This project maintains the same license as the original repository. Please refer to the [LICENSE](LICENSE) file for details.

---

**Original Repository:** https://github.com/yzcjtr/GeoNet  
**Modernized for TensorFlow 2 and Python 3** - December 2025
