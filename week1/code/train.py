"""
Main training script for single-agent PPO baseline.

Usage:
    python train.py --env CartPole-v1 --timesteps 100000
    python train.py --env custom_lob --config configs/ppo_config.yaml
"""

import argparse
import yaml
import numpy as np
import torch
import gymnasium as gym
from pathlib import Path
import wandb

# Import your implementations (to be created)
# from agents.ppo_agent import PPOAgent
# from environments.lob_env import LimitOrderBookEnv
# from utils.logger import Logger

def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description='Train PPO agent')

    # Environment
    parser.add_argument('--env', type=str, default='CartPole-v1',
                      help='Environment name')

    # Training
    parser.add_argument('--timesteps', type=int, default=100000,
                      help='Total timesteps to train')
    parser.add_argument('--seed', type=int, default=0,
                      help='Random seed')

    # PPO hyperparameters
    parser.add_argument('--lr', type=float, default=3e-4,
                      help='Learning rate')
    parser.add_argument('--gamma', type=float, default=0.99,
                      help='Discount factor')
    parser.add_argument('--gae-lambda', type=float, default=0.95,
                      help='GAE lambda parameter')
    parser.add_argument('--clip-epsilon', type=float, default=0.2,
                      help='PPO clip epsilon')
    parser.add_argument('--n-epochs', type=int, default=10,
                      help='Number of PPO epochs per update')
    parser.add_argument('--batch-size', type=int, default=64,
                      help='Batch size for training')
    parser.add_argument('--n-steps', type=int, default=2048,
                      help='Steps to collect before update')

    # Network
    parser.add_argument('--hidden-dim', type=int, default=64,
                      help='Hidden layer dimension')

    # Logging
    parser.add_argument('--log-interval', type=int, default=10,
                      help='Episodes between logging')
    parser.add_argument('--save-interval', type=int, default=10000,
                      help='Steps between saving checkpoints')
    parser.add_argument('--eval-interval', type=int, default=5000,
                      help='Steps between evaluation')
    parser.add_argument('--save-dir', type=str, default='checkpoints',
                      help='Directory to save models')
    parser.add_argument('--use-wandb', action='store_true',
                      help='Use Weights & Biases logging')
    parser.add_argument('--wandb-project', type=str, default='marl-project',
                      help='W&B project name')

    # Config file (optional, overrides command line args)
    parser.add_argument('--config', type=str, default=None,
                      help='Path to config YAML file')

    args = parser.parse_args()

    # Load config file if provided
    if args.config:
        with open(args.config, 'r') as f:
            config = yaml.safe_load(f)
            args.__dict__.update(config)

    return args


def set_seed(seed):
    """Set random seeds for reproducibility."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)


def make_env(env_name, seed):
    """Create and configure environment."""
    if env_name == 'custom_lob':
        # TODO: Import and create your custom LOB environment
        # env = LimitOrderBookEnv()
        raise NotImplementedError("Custom LOB environment not implemented yet")
    else:
        env = gym.make(env_name)

    env.reset(seed=seed)
    return env


def evaluate_policy(agent, env, n_episodes=10):
    """Evaluate agent performance over multiple episodes."""
    returns = []

    for episode in range(n_episodes):
        obs, _ = env.reset()
        episode_return = 0
        done = False

        while not done:
            # Get action without exploration
            action = agent.select_action(obs, deterministic=True)
            obs, reward, terminated, truncated, _ = env.step(action)
            episode_return += reward
            done = terminated or truncated

        returns.append(episode_return)

    return {
        'mean_return': np.mean(returns),
        'std_return': np.std(returns),
        'min_return': np.min(returns),
        'max_return': np.max(returns)
    }


def train(args):
    """Main training loop."""

    # Setup
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Create directories
    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    # Initialize W&B
    if args.use_wandb:
        wandb.init(
            project=args.wandb_project,
            config=vars(args),
            name=f"{args.env}_seed{args.seed}"
        )

    # Create environment
    env = make_env(args.env, args.seed)
    eval_env = make_env(args.env, args.seed + 1000)

    # Get environment info
    state_dim = env.observation_space.shape[0]
    if isinstance(env.action_space, gym.spaces.Discrete):
        action_dim = env.action_space.n
        continuous = False
    else:
        action_dim = env.action_space.shape[0]
        continuous = True

    print(f"State dim: {state_dim}, Action dim: {action_dim}, Continuous: {continuous}")

    # Create agent
    # TODO: Uncomment when PPOAgent is implemented
    # agent = PPOAgent(
    #     state_dim=state_dim,
    #     action_dim=action_dim,
    #     continuous=continuous,
    #     lr=args.lr,
    #     gamma=args.gamma,
    #     gae_lambda=args.gae_lambda,
    #     clip_epsilon=args.clip_epsilon,
    #     n_epochs=args.n_epochs,
    #     batch_size=args.batch_size,
    #     hidden_dim=args.hidden_dim
    # )

    print("Agent created. Starting training...")

    # Training loop
    obs, _ = env.reset()
    episode_return = 0
    episode_length = 0
    episode_num = 0

    for step in range(args.timesteps):

        # TODO: Implement training loop
        # 1. Collect experiences
        # 2. Store in buffer
        # 3. When buffer full, compute returns and advantages
        # 4. Update policy
        # 5. Log metrics

        # Placeholder training loop structure:
        """
        # Select action
        action, log_prob, value = agent.select_action(obs)

        # Environment step
        next_obs, reward, terminated, truncated, info = env.step(action)
        done = terminated or truncated

        # Store transition
        agent.buffer.add(obs, action, reward, done, log_prob, value)

        episode_return += reward
        episode_length += 1
        obs = next_obs

        # Episode ended
        if done:
            print(f"Episode {episode_num}: Return = {episode_return}, Length = {episode_length}")

            if args.use_wandb:
                wandb.log({
                    'episode_return': episode_return,
                    'episode_length': episode_length,
                    'episode': episode_num
                })

            obs, _ = env.reset()
            episode_return = 0
            episode_length = 0
            episode_num += 1

        # Update policy
        if (step + 1) % args.n_steps == 0:
            # Get last value for bootstrapping
            with torch.no_grad():
                _, _, last_value = agent.select_action(obs)

            # Compute returns and advantages
            agent.buffer.compute_returns_and_advantages(
                last_value,
                args.gamma,
                args.gae_lambda
            )

            # Update policy
            update_info = agent.update()

            if args.use_wandb:
                wandb.log(update_info)

        # Evaluation
        if (step + 1) % args.eval_interval == 0:
            eval_results = evaluate_policy(agent, eval_env)
            print(f"\nEvaluation at step {step+1}:")
            print(f"  Mean return: {eval_results['mean_return']:.2f} ± {eval_results['std_return']:.2f}")

            if args.use_wandb:
                wandb.log({
                    'eval/mean_return': eval_results['mean_return'],
                    'eval/std_return': eval_results['std_return']
                })

        # Save checkpoint
        if (step + 1) % args.save_interval == 0:
            checkpoint_path = save_dir / f"checkpoint_step_{step+1}.pt"
            agent.save(checkpoint_path)
            print(f"Saved checkpoint to {checkpoint_path}")
        """

        pass  # Remove when implementing

    # Final evaluation
    print("\nFinal evaluation...")
    eval_results = evaluate_policy(agent, eval_env, n_episodes=100)
    print(f"Final mean return: {eval_results['mean_return']:.2f} ± {eval_results['std_return']:.2f}")

    # Save final model
    final_path = save_dir / f"final_model_seed{args.seed}.pt"
    # agent.save(final_path)
    print(f"Saved final model to {final_path}")

    # Cleanup
    env.close()
    eval_env.close()

    if args.use_wandb:
        wandb.finish()


def main():
    args = parse_args()
    train(args)


if __name__ == '__main__':
    main()
