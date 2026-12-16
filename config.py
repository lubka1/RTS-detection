import os
import warnings

# The backend must be configured before importing Keras, and the backend cannot be changed after the package has been imported. https://keras.io/getting_started/#configuring-your-backend
os.environ["SM_FRAMEWORK"] = "tf.keras"
os.environ['CUDA_VISIBLE_DEVICES'] = '0'
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0" # oneDNN can introduce floating-point variability, turn it off
os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '2')  # Disable most TensorFlow logs (train.py sets 3 before this)
warnings.filterwarnings("ignore")          # Disable Python warnings
os.environ["TF_XLA_FLAGS"] = "--tf_xla_enable_xla_devices=false"
 
import tensorflow as tf
import tensorflow.keras as keras
import segmentation_models as sm
import numpy as np
import random

SEED = 42  
np.random.seed(SEED)
random.seed(SEED)
tf.random.set_seed(SEED)

# Data: the REPAIRED patches (data/ still has the six 20 m Sentinel-2 bands as copies of B08).
# Region split, channels and normalisation are handled in data_utils.py; override with train.py --data.
DATA_DIR = os.path.join(os.path.dirname(__file__), 'data_fixed')

# Training Parameters
BACKBONE = 'resnet50' 
BATCH_SIZE = 16   #32        16         16
LR = 0.0002    #0.0005      0.0001        0.001     0.00001   (default; the experiments pass --lr, see run_experiments.sh)
EPOCHS = 100   # early stopping ends most runs earlier

patienceRLR = 8 # patience for ReduceLearningRate (below the early-stopping patience)
factor = 0.5
min_lr = 1e-6   # lowest learning rate ReduceLROnPlateau may reach
patienceES = 20 # patience for early stopping (validation IoU on 65 chips is noisy)

activation = 'sigmoid' 
optim = keras.optimizers.Adam(LR)

# add attention, fusion, and unet xnet options here?
TL = True  # True False
ATTENTION = True    # True False
STRATEGY = 'average'  # 'concat' 'average'

# the authors write "we found γ=2 to work best in our experiments."
alpha = 0.8   #0.9   Class 1 (thaw slump) gets higher weight
gamma = 3.0   # Focus more on hard-to-classify areas when higher, default 2, 
focal_loss = sm.losses.BinaryFocalLoss(alpha=alpha, gamma=gamma)
dice_loss = sm.losses.DiceLoss()
total_loss = focal_loss + dice_loss 

#total_loss= masked_total_loss