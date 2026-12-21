"""Experiment settings for the multispectral codec."""

# Change this value for each rate-distortion operating point.
LAMBDA_RD = 1e-4

# Data
BANDS = 12
TRAIN_SIZE = 128
VAL_SIZE = 512
TEST_SIZE = VAL_SIZE
NUM_WORKERS = 0

# Network
REFERENCE_INDICES = (0, 1, 2)
HIDDEN_CHANNELS = 64
D_STATE = 16
DIM_HEAD = 32
DEPTHS = (1, 1, 1)
EXPAND = 0.5
D_CONV = 3
DT_RANK = "auto"

# Per-band capacities in (N, I, F, R) order
CAPACITIES = {
    8: (192, 24, 64, 40),
    12: (320, 36, 96, 60),
}
SCALES_MIN = 0.11
SCALES_MAX = 256
SCALES_LEVELS = 64

# Training
BETA_RATIO = 0.05
BATCH_SIZE = 16
MAX_EPOCHS = 2000
LR = 1e-4
AUX_LR = 1e-3
LR_PATIENCE = 50
LR_FACTOR = 0.1
STOP_LR = 1e-7
CLIP_NORM = 1.0
SEED = 42


def model_kwargs(bands: int) -> dict:
    """Use the same constructor arguments for training and evaluation."""
    n, i, f, r = CAPACITIES[bands]
    return dict(
        num_channels=bands,
        reference_indices=REFERENCE_INDICES,
        hyper_channels=n,
        ref_latent_channels=i,
        feat_latent_channels=f,
        res_latent_channels=r,
        d_state=D_STATE,
        heads=HEADS,
    )
