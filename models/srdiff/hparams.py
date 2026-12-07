hparams = {
    "sr_scale": 4,

    # Diffusion
    "beta_schedule": "cosine",
    "beta_s": 0.008,
    "beta_end": 0.02,
    "timesteps": 100,
    "res": True,
    "res_rescale": 2.0,
    "clip_input": True,
    "pred_noise": True,

    # U-Net
    "hidden_size": 64,
    "unet_dim_mults": "1|2|3|4",
    "up_input": False,
    "use_wn": False,
    "gn_groups": 0,
    "denoise_fn": "unet",
    "use_attn": False,
    "weight_init": False,

    # RRDB
    "use_rrdb": True,
    "rrdb_num_block": 8,
    "rrdb_num_feat": 32,
    "fix_rrdb": True,
    "rrdb_ckpt": "",

    # Loss
    "loss_type": "l1",
    "aux_l1_loss": True,
    "aux_ssim_loss": False,
    "aux_percep_loss": False,

    # Training
    "lr": 0.0002,
    "clip_grad_norm": 10,
    "decay_steps": 200000,
}