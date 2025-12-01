from __future__ import division
import os
import time
import random
import pprint
import numpy as np

# Enable tf_keras for tf_slim compatibility - must be before importing tensorflow
os.environ['TF_USE_LEGACY_KERAS'] = '1'

import tensorflow as tf
from absl import flags, app

# TensorFlow 2 compatibility - must be before other imports
tf.compat.v1.disable_eager_execution()
import tensorflow.compat.v1 as tf1

from geonet_model import *
from geonet_test_depth import *
from geonet_test_pose import *
from geonet_test_flow import *
from data_loader import DataLoader

FLAGS = flags.FLAGS
flags.DEFINE_string("mode",                         "",    "(train_rigid, train_flow) or (test_depth, test_pose, test_flow)")
flags.DEFINE_string("dataset_dir",                  "",    "Dataset directory")
flags.DEFINE_string("init_ckpt_file",             None,    "Specific checkpoint file to initialize from")
flags.DEFINE_integer("batch_size",                   4,    "The size of of a sample batch")
flags.DEFINE_integer("num_threads",                  4,    "Number of threads for data loading")
flags.DEFINE_integer("img_height",                 128,    "Image height")
flags.DEFINE_integer("img_width",                  416,    "Image width")
flags.DEFINE_integer("seq_length",                   3,    "Sequence length for each example")

##### Training Configurations #####
flags.DEFINE_string("checkpoint_dir",               "",    "Directory name to save the checkpoints")
flags.DEFINE_float("learning_rate",             0.0002,    "Learning rate for adam")
flags.DEFINE_integer("max_to_keep",                 20,    "Maximum number of checkpoints to save")
flags.DEFINE_integer("max_steps",               300000,    "Maximum number of training iterations")
flags.DEFINE_integer("save_ckpt_freq",            5000,    "Save the checkpoint model every save_ckpt_freq iterations")
flags.DEFINE_float("alpha_recon_image",           0.85,    "Alpha weight between SSIM and L1 in reconstruction loss")

##### Configurations about DepthNet & PoseNet of GeoNet #####
flags.DEFINE_string("dispnet_encoder",      "resnet50",    "Type of encoder for dispnet, vgg or resnet50")
flags.DEFINE_boolean("scale_normalize",          False,    "Spatially normalize depth prediction")
flags.DEFINE_float("rigid_warp_weight",            1.0,    "Weight for warping by rigid flow")
flags.DEFINE_float("disp_smooth_weight",           0.5,    "Weight for disp smoothness")

##### Configurations about ResFlowNet of GeoNet (or DirFlowNetS) #####
flags.DEFINE_string("flownet_type",         "residual",    "type of flownet, residual or direct")
flags.DEFINE_float("flow_warp_weight",             1.0,    "Weight for warping by full flow")
flags.DEFINE_float("flow_smooth_weight",           0.2,    "Weight for flow smoothness")
flags.DEFINE_float("flow_consistency_weight",      0.2,    "Weight for bidirectional flow consistency")
flags.DEFINE_float("flow_consistency_alpha",       3.0,    "Alpha for flow consistency check")
flags.DEFINE_float("flow_consistency_beta",       0.05,    "Beta for flow consistency check")

##### Testing Configurations #####
flags.DEFINE_string("output_dir",                 None,    "Test result output directory")
flags.DEFINE_string("depth_test_split",        "eigen",    "KITTI depth split, eigen or stereo")
flags.DEFINE_integer("pose_test_seq",                9,    "KITTI Odometry Sequence ID to test")

class Config(object):
    """Wrapper to make FLAGS compatible with original code that sets attributes."""
    def __init__(self, flags_obj):
        self._flags = flags_obj
        
    def __getattr__(self, name):
        # First try to get from FLAGS
        if hasattr(self._flags, name):
            return getattr(self._flags, name)
        # Otherwise return from our custom attributes
        return object.__getattribute__(self, name)
    
    def __setattr__(self, name, value):
        if name == '_flags':
            object.__setattr__(self, name, value)
        else:
            # Store custom attributes normally
            object.__setattr__(self, name, value)

def train(opt):

    seed = 8964
    tf.compat.v1.set_random_seed(seed)
    np.random.seed(seed)
    random.seed(seed)

    pp = pprint.PrettyPrinter()
    pp.pprint(opt._flags.flag_values_dict())

    if not os.path.exists(opt.checkpoint_dir):
        os.makedirs(opt.checkpoint_dir)

    with tf.Graph().as_default():
        # Data Loader
        print("Initializing DataLoader...")
        loader = DataLoader(opt)
        tgt_image, src_image_stack, intrinsics = loader.load_train_batch()
        print("DataLoader initialized.")

        # Build Model
        print("Building GeoNetModel...")
        model = GeoNetModel(opt, tgt_image, src_image_stack, intrinsics)
        loss = model.total_loss
        print("GeoNetModel built.")

        # Train Op
        if opt.mode == 'train_flow' and opt.flownet_type == "residual":
            # we pretrain DepthNet & PoseNet, then finetune ResFlowNetS
            train_vars = tf.compat.v1.get_collection(tf.compat.v1.GraphKeys.TRAINABLE_VARIABLES, "flow_net")
            vars_to_restore = [v for v in tf.compat.v1.global_variables() 
                             if 'depth_net' in v.name or 'pose_net' in v.name]
        else:
            train_vars = [var for var in tf.compat.v1.trainable_variables()]
            # For resuming training, include all variables including optimizer state
            vars_to_restore = None if opt.init_ckpt_file is not None else [v for v in tf.compat.v1.global_variables() 
                             if not 'Adam' in v.name and not 'beta' in v.name]

        # Initialize from checkpoint - use all variables to properly resume training
        if opt.init_ckpt_file is not None and vars_to_restore is None:
            init_saver = tf.compat.v1.train.Saver()  # Restore everything
        elif opt.init_ckpt_file is not None:
            init_saver = tf.compat.v1.train.Saver(vars_to_restore)

        # Optimizer
        global_step = tf.Variable(0, name='global_step', trainable=False)
        optim = tf.compat.v1.train.AdamOptimizer(opt.learning_rate, 0.9)
        grads_and_vars = optim.compute_gradients(loss, var_list=train_vars)
        train_op = optim.apply_gradients(grads_and_vars, global_step=global_step)

        # Parameter Count
        parameter_count = tf.reduce_sum([tf.reduce_prod(tf.shape(v)) \
                                        for v in train_vars])

        # Saver
        saver = tf.compat.v1.train.Saver(tf.compat.v1.global_variables(),
                                         max_to_keep=opt.max_to_keep)

        # Session with GPU memory management
        config = tf.compat.v1.ConfigProto()
        config.gpu_options.allow_growth = True
        config.allow_soft_placement = True
        config.log_device_placement = False
        
        # Check available GPUs
        from tensorflow.python.client import device_lib
        local_devices = device_lib.list_local_devices()
        gpu_devices = [x for x in local_devices if x.device_type == 'GPU']
        print(f"\nAvailable devices: {len(local_devices)} total, {len(gpu_devices)} GPUs")
        for device in local_devices:
            print(f"  - {device.device_type}: {device.name}")
        
        if len(gpu_devices) == 0:
            print("\n⚠️  WARNING: No GPU detected by TensorFlow!")
            print("Training will run on CPU (very slow).")
        else:
            print(f"\n✓ Found {len(gpu_devices)} GPU(s). Training will use GPU.")
            for gpu in gpu_devices:
                print(f"  GPU: {gpu.physical_device_desc}")

        with tf.compat.v1.Session(config=config) as sess:
            print("Session started. Initializing variables...")
            sess.run(tf.compat.v1.global_variables_initializer())
            sess.run(tf.compat.v1.local_variables_initializer())
            print("Variables initialized.")
            
            # Restore from checkpoint if provided
            if opt.init_ckpt_file is not None:
                init_saver.restore(sess, opt.init_ckpt_file)
                print("Model restored from:", opt.init_ckpt_file)
                # Get the current step from the restored checkpoint
                current_step = sess.run(global_step)
                print(f"Resuming training from step: {current_step}")
            else:
                current_step = 0
            
            # Start queue runners
            print("Starting queue runners...")
            coord = tf.train.Coordinator()
            threads = tf.compat.v1.train.start_queue_runners(sess=sess, coord=coord)
            print("Queue runners started.")

            print('Trainable variables: ')
            for var in train_vars:
                print(var.name)
            print("parameter_count =", sess.run(parameter_count))

            print("\n" + "="*60)
            print("Starting training loop...")
            if current_step > 0:
                print(f"Resuming from step {current_step}")
            print("="*60)
            start_time = time.time()

            for step in range(current_step + 1, opt.max_steps):
                fetches = {
                    "train": train_op,
                    "global_step": global_step,
                    "loss": loss
                }
                
                if step == 1:
                    print(f"Attempting to run iteration {step}...")
                    print("Fetching first batch from data loader...")
                    
                try:
                    results = sess.run(fetches)
                    
                    if step == 1:
                        print(f"SUCCESS! First iteration completed. Loss: {results['loss']:.3f}")
                        print("Training is running normally. Will print updates every 100 iterations.")
                        
                except tf.errors.OutOfRangeError:
                    print("End of dataset")
                    break
                except Exception as e:
                    print(f"Error at step {step}: {type(e).__name__}: {e}")
                    raise
                    
                if step % 10 == 0:  # Print every 10 iterations instead of 100
                    time_per_iter = (time.time() - start_time) / 10
                    start_time = time.time()
                    print('Iteration: [%7d] | Time: %4.4fs/iter | Loss: %.3f' \
                          % (step, time_per_iter, results["loss"]))
                if step % opt.save_ckpt_freq == 0:
                    saver.save(sess, os.path.join(opt.checkpoint_dir, 'model'), global_step=step)
            
            coord.request_stop()
            coord.join(threads)

def main(argv):
    del argv  # Unused

    # Create a config wrapper that allows setting derived attributes
    opt = Config(FLAGS)
    
    opt.num_source = opt.seq_length - 1
    opt.num_scales = 4

    opt.add_flownet = opt.mode in ['train_flow', 'test_flow']
    opt.add_dispnet = opt.add_flownet and opt.flownet_type == 'residual' \
                      or opt.mode in ['train_rigid', 'test_depth']
    opt.add_posenet = opt.add_flownet and opt.flownet_type == 'residual' \
                      or opt.mode in ['train_rigid', 'test_pose']

    if opt.mode in ['train_rigid', 'train_flow']:
        train(opt)
    elif opt.mode == 'test_depth':
        test_depth(opt)
    elif opt.mode == 'test_pose':
        test_pose(opt)
    elif opt.mode == 'test_flow':
        test_flow(opt)

if __name__ == '__main__':
    app.run(main)
