"""PiPER inference config adapted from OpenPI training config (Apache-2.0)."""
from openpi import transforms as _transforms
from openpi.models import pi0_config
from openpi.training import config, weight_loaders, optimizer as _optimizer

PIPER = config.TrainConfig(
    name="pi05_piper_blue_lora",
    model=pi0_config.Pi0Config(
        pi05=True, paligemma_variant="gemma_2b_lora", action_expert_variant="gemma_300m_lora",
    ),
    data=config.LeRobotAlohaDataConfig(
        repo_id="blue_cube_handover_lerobot",
        adapt_to_pi=False,
        use_delta_joint_actions=True,
        base_config=config.DataConfig(prompt_from_task=False),
        default_prompt='Pick up the blue cube with the right arm, hand it over to the left arm, and place it on the plate with the left arm.',
        repack_transforms=_transforms.Group(inputs=[
            _transforms.RepackTransform({
                "images": {
                    "cam_high": "observation.images.cam_high",
                    "cam_left_wrist": "observation.images.cam_left_wrist",
                    "cam_right_wrist": "observation.images.cam_right_wrist",
                },
                "state": "observation.state",
                "actions": "action",
            }),
        ]),
    ),
    weight_loader=weight_loaders.CheckpointWeightLoader("gs://openpi-assets/checkpoints/pi05_base/params"),
    freeze_filter=pi0_config.Pi0Config(
        pi05=True, paligemma_variant="gemma_2b_lora", action_expert_variant="gemma_300m_lora",
    ).get_freeze_filter(),
    lr_schedule=_optimizer.CosineDecaySchedule(warmup_steps=500, decay_steps=10000),
    batch_size=32,
    num_train_steps=10000,
    ema_decay=None,
    num_workers=4,
    log_interval=10,
    save_interval=250,
    keep_period=None,
    wandb_enabled=False,
)
