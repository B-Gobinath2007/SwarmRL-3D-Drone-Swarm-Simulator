"""Neural network foundations for SwarmRL custom PyTorch MAPPO."""

from swarmrl.learning.actor import (
    ACTOR_FLATTENED_DIM,
    NUM_ACTIONS,
    NUM_CELL_CATEGORIES,
    DecentralizedActor,
)
from swarmrl.learning.batch_preparation import prepare_ppo_batch
from swarmrl.learning.benchmarking import (
    BaselineComparisonResult,
    LearningScalingResult,
    benchmark_learning_scaling,
    compare_actor_with_random_baseline,
)
from swarmrl.learning.checkpointing import (
    CHECKPOINT_FORMAT_NAME,
    CHECKPOINT_FORMAT_VERSION,
    load_checkpoint,
    save_checkpoint,
)
from swarmrl.learning.critic import (
    JOINT_STATE_DIM,
    SLOT_FEATURE_DIM,
    CentralizedCritic,
)
from swarmrl.learning.evaluation import (
    EpisodeEvaluation,
    EvaluationSummary,
    evaluate_actor,
)
from swarmrl.learning.experiment import (
    CheckpointExperimentConfig,
    EnvironmentExperimentConfig,
    ExperimentConfig,
    ExperimentRunResult,
    ModelExperimentConfig,
    TrainingExperimentConfig,
    load_experiment_config,
    run_experiment,
)
from swarmrl.learning.gae import GAEResult, compute_gae
from swarmrl.learning.joint_state import build_joint_state
from swarmrl.learning.minibatch import iter_minibatch_indices, normalize_advantages
from swarmrl.learning.ppo import (
    PPOLossBreakdown,
    compute_policy_entropy,
    compute_ppo_losses,
    compute_ppo_policy_loss,
    compute_value_loss,
)
from swarmrl.learning.ppo_update import PPOUpdateMetrics, ppo_update_step
from swarmrl.learning.reward_shaping import (
    VALID_SHAPING_STRATEGIES,
    RewardComparisonEntry,
    RewardShapedSwarmEnv,
    RewardShapingConfig,
    evaluate_with_reward_shaping,
)
from swarmrl.learning.rollout_buffer import RolloutBuffer, RolloutStep
from swarmrl.learning.rollout_collector import (
    RolloutCollectionSummary,
    collect_rollout,
)
from swarmrl.learning.trainer import (
    PPOEpochMetrics,
    PPOTrainingBatch,
    PPOTrainingResult,
    train_ppo_epochs,
)
from swarmrl.learning.training_pipeline import (
    PPOTrainingIterationResult,
    run_training_iteration,
)

__all__ = [
    "ACTOR_FLATTENED_DIM",
    "BaselineComparisonResult",
    "CHECKPOINT_FORMAT_NAME",
    "CHECKPOINT_FORMAT_VERSION",
    "CentralizedCritic",
    "CheckpointExperimentConfig",
    "DecentralizedActor",
    "EnvironmentExperimentConfig",
    "EpisodeEvaluation",
    "EvaluationSummary",
    "ExperimentConfig",
    "ExperimentRunResult",
    "GAEResult",
    "JOINT_STATE_DIM",
    "LearningScalingResult",
    "ModelExperimentConfig",
    "NUM_ACTIONS",
    "NUM_CELL_CATEGORIES",
    "PPOEpochMetrics",
    "PPOLossBreakdown",
    "PPOTrainingBatch",
    "PPOTrainingIterationResult",
    "PPOTrainingResult",
    "PPOUpdateMetrics",
    "RewardComparisonEntry",
    "RewardShapedSwarmEnv",
    "RewardShapingConfig",
    "RolloutBuffer",
    "RolloutCollectionSummary",
    "RolloutStep",
    "SLOT_FEATURE_DIM",
    "TrainingExperimentConfig",
    "VALID_SHAPING_STRATEGIES",
    "benchmark_learning_scaling",
    "build_joint_state",
    "collect_rollout",
    "compare_actor_with_random_baseline",
    "compute_gae",
    "compute_policy_entropy",
    "compute_ppo_losses",
    "compute_ppo_policy_loss",
    "compute_value_loss",
    "evaluate_actor",
    "evaluate_with_reward_shaping",
    "iter_minibatch_indices",
    "load_checkpoint",
    "load_experiment_config",
    "normalize_advantages",
    "ppo_update_step",
    "prepare_ppo_batch",
    "run_experiment",
    "run_training_iteration",
    "save_checkpoint",
    "train_ppo_epochs",
]
