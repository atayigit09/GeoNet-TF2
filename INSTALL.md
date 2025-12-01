# GeoNet CUDA 12.1.1 Compatibility - Installation Instructions

## Quick Start

### 1. Install Dependencies

```bash
# Activate your conda environment
conda activate geonet

# Install all requirements
pip install -r requirements.txt
```

The `requirements.txt` now includes:
- `tensorflow>=2.12.0` - Compatible with CUDA 12.1.1
- `tf-slim>=1.1.0` - Replacement for deprecated tf.contrib.slim
- `numpy`, `scipy`, `opencv-python`, `Pillow`, `matplotlib` - Core dependencies
- `absl-py` - Modern flag handling

### 2. Verify GPU Support

```bash
python -c "import tensorflow as tf; print('TF Version:', tf.__version__); print('GPUs:', tf.config.list_physical_devices('GPU'))"
```

Expected output should show TensorFlow 2.12+ and your GPU(s).

### 3. Run Training

The code now works with CUDA 12.1.1! Training commands remain unchanged:

```bash
# Train depth and pose (rigid mode)
python geonet_main.py \
    --mode=train_rigid \
    --dataset_dir=/path/to/formatted/data/ \
    --checkpoint_dir=./checkpoints/ \
    --learning_rate=0.0002 \
    --seq_length=3 \
    --batch_size=4 \
    --max_steps=350000

# Train flow
python geonet_main.py \
    --mode=train_flow \
    --dataset_dir=/path/to/formatted/data/ \
    --checkpoint_dir=./checkpoints_flow/ \
    --learning_rate=0.0002 \
    --seq_length=3 \
    --flownet_type=direct \
    --max_steps=400000
```

## What Changed?

### Core Updates:
1. **TensorFlow 2.12+** - Full CUDA 12.1.1 support
2. **Compatibility mode** - Uses `tf.compat.v1` for graph-based execution
3. **Modern flag handling** - Switched from `tf.app.flags` to `absl.flags`
4. **tf-slim package** - Separate installation since it's removed from TensorFlow core

### Modified Files:
- `requirements.txt` - Updated package versions
- `geonet_main.py` - TF2 compatibility, modern session management
- `geonet_model.py` - Updated slim import, fixed deprecated parameters
- `geonet_nets.py` - Updated slim import
- `data_loader.py` - TF2 compatible data loading APIs
- `geonet_test_*.py` - TF2 compatible testing scripts

### Backward Compatibility:
- Training/testing command-line arguments unchanged
- Model architecture unchanged
- Checkpoint format compatible (with minor loading adjustments)

## Troubleshooting

### "No module named 'tensorflow.contrib'"
**Solution**: Already fixed! The code now uses `tf_slim` package instead.

### "Could not load dynamic library 'libcudart.so.12'"
**Solution**: Ensure CUDA 12.1.1 is installed and in your PATH:
```bash
export LD_LIBRARY_PATH=/usr/local/cuda-12.1/lib64:$LD_LIBRARY_PATH
```

### Out of Memory Errors
**Solution**: Reduce batch size. TF2 may have slightly different memory usage:
```bash
python geonet_main.py ... --batch_size=2  # Instead of 4
```

### Old Checkpoints Not Loading
**Solution**: The code handles this automatically by filtering optimizer variables during restoration.

## Performance Expectations

With CUDA 12.1.1 and TensorFlow 2.12+:
- ✅ **Same or better training speed** - Modern CUDA optimizations
- ✅ **Better GPU utilization** - Improved memory management  
- ✅ **Support for newer GPUs** - RTX 40-series, H100, etc.
- ✅ **More stable training** - Bug fixes in TF2

## Next Steps

1. **Prepare your data** following the original README instructions
2. **Install requirements**: `pip install -r requirements.txt`
3. **Start training** with the commands above
4. **Monitor GPU usage**: `nvidia-smi -l 1` in another terminal

For detailed migration information, see `TF2_MIGRATION_GUIDE.md`.
