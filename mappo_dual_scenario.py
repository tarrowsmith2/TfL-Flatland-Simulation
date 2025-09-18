"""
MAPPO Trainer for Both Peak and Off-Peak Scenarios
Enhanced with improved reward scaling, better convergence tracking, and statistical analysis
"""

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.distributions import Categorical
import time
import os
import gc
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import timedelta
from collections import deque
import sys
from io import StringIO
import pickle
import pandas as pd
from scipy import stats

from mappo_training import AttentionPolicyNetwork, MARLJubileeLine

class DualScenarioMAPPOTrainer:
    """MAPPO trainer for both peak and off-peak scenarios with enhanced features"""
    
    def __init__(self, scenario: str = 'peak', episodes: int = 30, batch_rollouts: int = 2):
        """
        Args:
            scenario: 'peak' (7:30-9:30am) or 'off_peak' (1-3pm)
            episodes: Number of training episodes
            batch_rollouts: Number of rollouts per batch
        """
        self.scenario = scenario
        self.episodes = episodes
        self.batch_rollouts = batch_rollouts
        
        # Scenario-specific settings
        if scenario == 'peak':
            self.start_hour = 7.5  # 7:30am
            self.end_hour = 9.5    # 9:30am
            self.scenario_name = "Morning Peak"
            self.ejt_target = 4.5
            self.wait_target = 4.0
        else:  # off_peak
            self.start_hour = 13   # 1:00pm
            self.end_hour = 15     # 3:00pm
            self.scenario_name = "Off-Peak"
            self.ejt_target = 3.0  # Stricter targets for off-peak
            self.wait_target = 2.5
        
        self.duration_hours = self.end_hour - self.start_hour
        self.episode_length = int(self.duration_hours * 720)
        self.start_step = int((self.start_hour - 5) * 720)
        
        # Print configuration
        print("\n" + "="*70)
        print(" " * 15 + "MAPPO TRAINING - JUBILEE LINE")
        print(" " * 20 + f"{self.scenario_name}")
        print("="*70)
        print(f"Time Period:   {self.start_hour:.1f}:00-{self.end_hour:.1f}:00")
        print(f"Configuration: {episodes} episodes | Batch size: {batch_rollouts}")
        print(f"Targets:       EJT < {self.ejt_target} min | Wait < {self.wait_target} min")
        print("="*70 + "\n")
        
        # Create environment
        self.env = self._create_quiet_environment()
        
        # Create policy network with layer normalization
        self.policy_net = self._create_enhanced_network()
        self.optimizer = optim.Adam(self.policy_net.parameters(), lr=3e-4)
        
        # PPO parameters with adaptive clipping
        self.gamma = 0.99
        self.initial_eps_clip = 0.2
        self.final_eps_clip = 0.1
        self.eps_clip = self.initial_eps_clip
        self.k_epochs = 4
        self.minibatch_size = 512  # Increased for better stability
        
        # Enhanced tracking for dissertation
        self.episode_metrics = []
        self.best_ejt = float('inf')
        self.best_wait = float('inf')
        self.best_headway_var = float('inf')
        self.best_combined_score = float('inf')
        self.best_episode = -1
        
        # Reward statistics for normalization
        self.reward_stats = {
            'mean': 0,
            'std': 1,
            'count': 0,
            'history': deque(maxlen=1000)
        }
        
        # Saved checkpoint
        self.saved_start_state = None
        self.current_episode = 0
        
        # Convergence tracking
        self.convergence_window = 10
        self.convergence_threshold = 0.1
        self.has_converged = False
    
    def _create_enhanced_network(self):
        """Create policy network with layer normalization"""
        class EnhancedAttentionNetwork(nn.Module):
            def __init__(self, state_dim=11, action_dim=3):
                super().__init__()
                # Feature extraction with layer norm
                self.fc1 = nn.Linear(state_dim, 128)
                self.ln1 = nn.LayerNorm(128)
                
                self.fc2 = nn.Linear(128, 128)
                self.ln2 = nn.LayerNorm(128)
                
                # Attention mechanism
                self.attention = nn.MultiheadAttention(128, num_heads=4, batch_first=True)
                
                # Policy and value heads
                self.policy_head = nn.Sequential(
                    nn.Linear(128, 64),
                    nn.LayerNorm(64),
                    nn.ReLU(),
                    nn.Linear(64, action_dim)
                )
                
                self.value_head = nn.Sequential(
                    nn.Linear(128, 64),
                    nn.LayerNorm(64),
                    nn.ReLU(),
                    nn.Linear(64, 1)
                )
                
            def forward(self, x):
                # Feature extraction
                h = torch.relu(self.ln1(self.fc1(x)))
                h = torch.relu(self.ln2(self.fc2(h)))
                
                # Self-attention
                if h.dim() == 2:
                    h = h.unsqueeze(0)
                h_attended, _ = self.attention(h, h, h)
                if h_attended.dim() == 3:
                    h_attended = h_attended.squeeze(0)
                
                # Output heads
                logits = self.policy_head(h_attended)
                values = self.value_head(h_attended)
                
                return logits, values
        
        return EnhancedAttentionNetwork(state_dim=11, action_dim=3)
    
    def _create_quiet_environment(self):
        """Create environment with improved reward function"""
        old_stdout = sys.stdout
        sys.stdout = StringIO()
        
        env = MARLJubileeLine(
            n_agents=30,
            enable_passengers=True,
            passenger_model_type='numbat',
            seconds_per_step=5,
            debug_mode=False
        )
        
        sys.stdout = old_stdout
        
        # Override with improved reward function
        original_get_reward = env.get_reward
        
        def new_get_reward(agent_id):
            """Enhanced reward function with smooth scaling"""
            
            # Base reward - start positive to encourage action
            reward = 1.0
            
            # ==== PASSENGER-CENTRIC METRICS ====
            if env.current_metrics:
                m = env.current_metrics
                
                # 1. EJT Component - Progressive bonuses
                ejt_ratio = m.excess_journey_time / self.ejt_target
                if ejt_ratio <= 0.8:  # Within 80% of target (excellent)
                    reward += 5.0
                elif ejt_ratio <= 1.0:  # Meeting target (good)
                    reward += 3.0 * (1.0 - ejt_ratio) + 2.0
                elif ejt_ratio <= 1.5:  # Within 150% of target (okay)
                    excess = m.excess_journey_time - self.ejt_target
                    penalty = excess / self.ejt_target
                    reward -= 1.0 * penalty
                else:  # Far from target
                    penalty = min((ejt_ratio - 1.0), 3.0)
                    reward -= 2.0 * penalty
                
                # 2. Wait Time Component - Progressive bonuses
                wait_ratio = m.platform_wait_time / self.wait_target
                if wait_ratio <= 0.8:  # Excellent
                    reward += 5.0
                elif wait_ratio <= 1.0:  # Good
                    reward += 3.0 * (1.0 - wait_ratio) + 2.0
                elif wait_ratio <= 1.5:  # Okay
                    excess = m.platform_wait_time - self.wait_target
                    penalty = excess / self.wait_target
                    reward -= 1.0 * penalty
                else:  # Poor
                    penalty = min((wait_ratio - 1.0), 3.0)
                    reward -= 2.0 * penalty
                
                # 3. Headway Variance - Simple linear
                if m.headway_variance < 10:
                    reward += 2.0
                elif m.headway_variance < 20:
                    reward += 1.0
                elif m.headway_variance < 30:
                    reward += 0
                else:
                    reward -= min((m.headway_variance - 30) / 10, 3.0)
                
                # 4. Service Reliability Bonus (smaller)
                if m.headway_variance < 15:
                    reward += 1.0
            
            # ==== LOCAL COORDINATION ====
            if env.agent_at_station[agent_id]:
                actual_headway = env.calculate_headway_to_next_train(agent_id)
                target = env.target_headway
                
                if target > 0:
                    deviation_ratio = abs(actual_headway - target) / target
                    if deviation_ratio < 0.3:  # Within 30% of target
                        reward += 1.5
                    elif deviation_ratio < 0.5:  # Within 50%
                        reward += 0.5
                    else:
                        reward -= min(deviation_ratio, 2.0)
            
            # ==== OPERATIONAL CONSTRAINTS (gentler) ====
            
            # Stuck train penalty (reduced)
            stuck_trains = set()
            if hasattr(env, 'collision_prevention'):
                stuck_trains = env.collision_prevention.get_stuck_trains()
            if agent_id in stuck_trains:
                reward -= 5.0  # Reduced from 10.0
            
            # Congestion management (gentler)
            if env.enable_passengers and hasattr(env, 'passenger_model'):
                train_load = env.passenger_model.train_loads.get(agent_id)
                if train_load:
                    occupancy = train_load.occupancy
                    
                    if self.scenario == 'peak':
                        if occupancy > 0.95:
                            # Only penalize extreme overcrowding
                            reward -= 2.0 * (occupancy - 0.95) * 20
                        elif occupancy < 0.2:
                            # Mild penalty for severe underutilization
                            reward -= 0.3
                            
                    else:  # off_peak
                        if occupancy > 0.95:
                            reward -= 1.5 * (occupancy - 0.95) * 20
            
            # Progress incentive (small positive reinforcement)
            loops = env.agent_loop_count.get(agent_id, 0)
            if hasattr(env.env, '_elapsed_steps'):
                expected_loops = env.env._elapsed_steps / (27 * 60)
            else:
                expected_loops = 1
            
            if loops > 0 and expected_loops > 0:
                loop_efficiency = min(loops / expected_loops, 2.0)
                reward += 0.3 * loop_efficiency  # Small consistent bonus
            
            # Clip reward to reasonable range (less aggressive clipping)
            reward = np.clip(reward, -15.0, 15.0)
            
            # Optional: Add exploration noise early in training
            if self.current_episode < 5:
                reward += np.random.normal(0, 0.05)
            
            # Update reward statistics
            self.update_reward_stats(reward)
            
            return reward
        
        env.get_reward = new_get_reward
        
        # Suppress step output
        original_step = env.step
        def quiet_step(*args, **kwargs):
            old_stdout = sys.stdout
            sys.stdout = StringIO()
            result = original_step(*args, **kwargs)
            sys.stdout = old_stdout
            return result
        env.step = quiet_step
        
        return env
    
    def update_reward_stats(self, reward):
        """Update running statistics for reward normalization"""
        self.reward_stats['history'].append(reward)
        if len(self.reward_stats['history']) > 10:
            self.reward_stats['mean'] = np.mean(self.reward_stats['history'])
            self.reward_stats['std'] = np.std(self.reward_stats['history']) + 1e-8
        self.reward_stats['count'] += 1
    
    def get_adaptive_eps_clip(self):
        """Decay epsilon clipping over episodes"""
        progress = min(self.current_episode / self.episodes, 1.0)
        return self.initial_eps_clip - progress * (self.initial_eps_clip - self.final_eps_clip)
    
    def save_start_state(self):
        """Save the state at scenario start time"""
        print(f"📍 Creating {self.start_hour:.1f}:00 checkpoint...", end=' ', flush=True)
        
        old_stdout = sys.stdout
        sys.stdout = StringIO()
        obs, info = self.env.reset()
        
        for _ in range(self.start_step):
            self.env.step()
        
        sys.stdout = old_stdout
        
        self.saved_start_state = {
            'agent_positions': [a.position for a in self.env.env.agents],
            'agent_directions': [a.direction for a in self.env.env.agents],
            'agent_states': [a.state for a in self.env.env.agents],
            'elapsed_steps': self.env.env._elapsed_steps,
            'loop_counts': dict(self.env.agent_loop_count),
            'total_loops': self.env.total_loops_completed,
        }
        print("✓ Ready\n")
    
    def restore_start_state(self):
        """Restore to scenario start state"""
        old_stdout = sys.stdout
        sys.stdout = StringIO()
        obs, info = self.env.reset()
        sys.stdout = old_stdout
        
        if self.saved_start_state:
            for i, agent in enumerate(self.env.env.agents):
                agent.position = self.saved_start_state['agent_positions'][i]
                agent.direction = self.saved_start_state['agent_directions'][i]
                agent.state = self.saved_start_state['agent_states'][i]
            
            self.env.env._elapsed_steps = self.saved_start_state['elapsed_steps']
            self.env.agent_loop_count = dict(self.saved_start_state['loop_counts'])
            self.env.total_loops_completed = self.saved_start_state['total_loops']
        
        # Clear passenger data
        if hasattr(self.env, 'passenger_model'):
            self.env.passenger_model.completed_journeys = []
            self.env.passenger_model.stats = {
                'total_generated': 0,
                'total_boarded': 0,
                'total_alighted': 0,
                'peak_platform_size': 0
            }
            for platform in self.env.passenger_model.platforms.values():
                platform.passenger_wait_times = []
    
    def collect_trajectory(self, show_progress=False):
        """Collect single trajectory with improved tracking"""
        self.restore_start_state()
        
        episode_rewards = {i: 0 for i in range(30)}
        states_batch = []
        actions_batch = []
        rewards_batch = []
        log_probs_batch = []
        values_batch = []
        dones_batch = []
        
        last_hour = int(self.start_hour)
        step_metrics = []
        
        for step in range(self.episode_length):
            states = []
            for agent_id in range(30):
                state = self.env.get_state_vector(agent_id)
                states.append(state)
            
            states_tensor = torch.FloatTensor(states)
            
            with torch.no_grad():
                logits, values = self.policy_net(states_tensor)
                probs = torch.softmax(logits, dim=-1)
                dist = Categorical(probs)
                actions = dist.sample()
                log_probs = dist.log_prob(actions)
            
            action_dict = {i: actions[i].item() for i in range(30)}
            obs, rewards, dones, info = self.env.step_batch(action_dict)
            
            # Store data
            states_batch.append(states)
            actions_batch.append(actions.numpy())
            rewards_batch.append([rewards[i] for i in range(30)])
            log_probs_batch.append(log_probs.numpy())
            values_batch.append(values.squeeze().numpy())
            dones_batch.append([dones.get(i, False) for i in range(30)])
            
            for i in range(30):
                episode_rewards[i] += rewards[i]
            
            # Collect step-level metrics
            if step % 50 == 0 and self.env.current_metrics:
                step_metrics.append({
                    'step': step,
                    'ejt': self.env.current_metrics.excess_journey_time,
                    'wait': self.env.current_metrics.platform_wait_time,
                    'headway_var': self.env.current_metrics.headway_variance
                })
            
            # Hourly progress
            if show_progress and hasattr(self.env.passenger_model, 'get_current_time'):
                hour, minute, _ = self.env.passenger_model.get_current_time()
                if hour > last_hour:
                    if self.env.current_metrics:
                        m = self.env.current_metrics
                        journeys = len(self.env.passenger_model.completed_journeys) if hasattr(self.env.passenger_model, 'completed_journeys') else 0
                        print(f"  [{hour:02d}:00] Loops: {self.env.total_loops_completed:3d} | "
                              f"EJT: {m.excess_journey_time:5.2f}m | "
                              f"Wait: {m.platform_wait_time:5.2f}m | "
                              f"Headway σ²: {m.headway_variance:5.1f} | "
                              f"Occ: {m.avg_train_occupancy:4.1%}/{m.peak_train_occupancy:4.1%} | "
                              f"Journeys: {journeys:,}")
                    last_hour = hour
        
        del states_tensor
        gc.collect()
        
        return {
            'states': np.array(states_batch),
            'actions': np.array(actions_batch),
            'rewards': np.array(rewards_batch),
            'log_probs': np.array(log_probs_batch),
            'values': np.array(values_batch),
            'dones': np.array(dones_batch),
            'episode_rewards': episode_rewards,
            'loops': self.env.total_loops_completed,
            'metrics': self.env.current_metrics,
            'step_metrics': step_metrics
        }
    
    def update_policy(self, trajectories):
        """PPO update with adaptive clipping"""
        states = trajectories['states'].reshape(-1, 11)
        actions = trajectories['actions'].reshape(-1)
        old_log_probs = trajectories['log_probs'].reshape(-1)
        
        # Update epsilon clipping
        self.eps_clip = self.get_adaptive_eps_clip()
        
        # Compute advantages and returns
        advantages_list = []
        returns_list = []
        
        for agent_id in range(30):
            agent_rewards = trajectories['rewards'][:, agent_id]
            agent_values = trajectories['values'][:, agent_id]
            agent_dones = trajectories['dones'][:, agent_id]
            
            # GAE
            advantages = []
            gae = 0
            for t in reversed(range(len(agent_rewards))):
                if t == len(agent_rewards) - 1:
                    next_value = 0
                else:
                    next_value = agent_values[t + 1]
                
                delta = agent_rewards[t] + self.gamma * next_value * (1 - agent_dones[t]) - agent_values[t]
                gae = delta + self.gamma * 0.95 * (1 - agent_dones[t]) * gae
                advantages.insert(0, gae)
            
            advantages = np.array(advantages)
            returns = advantages + agent_values
            
            advantages_list.append(advantages)
            returns_list.append(returns)
        
        advantages = np.array(advantages_list).T.reshape(-1)
        returns = np.array(returns_list).T.reshape(-1)
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
        
        # Convert to tensors
        states_tensor = torch.FloatTensor(states)
        actions_tensor = torch.LongTensor(actions)
        old_log_probs_tensor = torch.FloatTensor(old_log_probs)
        returns_tensor = torch.FloatTensor(returns)
        advantages_tensor = torch.FloatTensor(advantages)
        
        # Track update metrics
        update_metrics = {
            'policy_loss': [],
            'value_loss': [],
            'total_loss': []
        }
        
        # PPO epochs
        dataset_size = len(states_tensor)
        for _ in range(self.k_epochs):
            indices = np.random.permutation(dataset_size)
            
            for start in range(0, dataset_size, self.minibatch_size):
                end = min(start + self.minibatch_size, dataset_size)
                batch_indices = indices[start:end]
                
                batch_states = states_tensor[batch_indices]
                batch_actions = actions_tensor[batch_indices]
                batch_old_log_probs = old_log_probs_tensor[batch_indices]
                batch_returns = returns_tensor[batch_indices]
                batch_advantages = advantages_tensor[batch_indices]
                
                logits, values = self.policy_net(batch_states)
                dist = Categorical(torch.softmax(logits, dim=-1))
                new_log_probs = dist.log_prob(batch_actions)
                
                ratio = torch.exp(new_log_probs - batch_old_log_probs)
                surr1 = ratio * batch_advantages
                surr2 = torch.clamp(ratio, 1 - self.eps_clip, 1 + self.eps_clip) * batch_advantages
                
                policy_loss = -torch.min(surr1, surr2).mean()
                value_loss = 0.5 * (batch_returns - values.squeeze()).pow(2).mean()
                
                loss = policy_loss + value_loss
                
                self.optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.policy_net.parameters(), 0.5)
                self.optimizer.step()
                
                update_metrics['policy_loss'].append(policy_loss.item())
                update_metrics['value_loss'].append(value_loss.item())
                update_metrics['total_loss'].append(loss.item())
        
        del states_tensor, actions_tensor, old_log_probs_tensor, returns_tensor, advantages_tensor
        gc.collect()
        
        return update_metrics
    
    def check_convergence(self):
        """Check if training has converged"""
        if len(self.episode_metrics) < self.convergence_window:
            return False
        
        recent_metrics = self.episode_metrics[-self.convergence_window:]
        recent_scores = [m['ejt'] + m['wait'] for m in recent_metrics if m.get('ejt')]
        
        if len(recent_scores) < self.convergence_window:
            return False
        
        # Check if variance is low
        score_std = np.std(recent_scores)
        score_mean = np.mean(recent_scores)
        
        # Check if improvement has plateaued
        first_half = recent_scores[:len(recent_scores)//2]
        second_half = recent_scores[len(recent_scores)//2:]
        improvement = np.mean(first_half) - np.mean(second_half)
        
        converged = score_std < self.convergence_threshold * score_mean and abs(improvement) < 0.05
        
        if converged and not self.has_converged:
            print(f"\n🎯 Convergence detected at episode {self.current_episode}!")
            self.has_converged = True
        
        return converged
    
    def test_statistical_significance(self):
        """Test if improvements are statistically significant"""
        if len(self.episode_metrics) < 10:
            return None
        
        # Compare first 5 episodes vs last 5 episodes
        early_metrics = self.episode_metrics[:5]
        late_metrics = self.episode_metrics[-5:]
        
        early_ejt = [m['ejt'] for m in early_metrics if m.get('ejt')]
        late_ejt = [m['ejt'] for m in late_metrics if m.get('ejt')]
        
        early_wait = [m['wait'] for m in early_metrics if m.get('wait')]
        late_wait = [m['wait'] for m in late_metrics if m.get('wait')]
        
        results = {}
        
        if len(early_ejt) >= 3 and len(late_ejt) >= 3:
            t_stat, p_value = stats.ttest_ind(early_ejt, late_ejt)
            results['ejt'] = {
                'improvement': np.mean(early_ejt) - np.mean(late_ejt),
                'p_value': p_value,
                'significant': p_value < 0.05
            }
        
        if len(early_wait) >= 3 and len(late_wait) >= 3:
            t_stat, p_value = stats.ttest_ind(early_wait, late_wait)
            results['wait'] = {
                'improvement': np.mean(early_wait) - np.mean(late_wait),
                'p_value': p_value,
                'significant': p_value < 0.05
            }
        
        return results
    
    def load_pretrained(self, checkpoint_path=None):
        """Load pretrained model for warm start"""
        if checkpoint_path and os.path.exists(checkpoint_path):
            checkpoint = torch.load(checkpoint_path)
            self.policy_net.load_state_dict(checkpoint['model_state'])
            if 'optimizer_state' in checkpoint:
                self.optimizer.load_state_dict(checkpoint['optimizer_state'])
            print(f"✓ Loaded pretrained model from {checkpoint_path}")
            return True
        return False
    
    def train(self):
        """Main training loop with enhanced tracking and early stopping"""
        print(f"🚂 Starting {self.scenario_name.lower()} training...\n")
        
        # Optional: Load pretrained model
        if self.scenario == 'peak':
            # Try to load off-peak model as starting point
            self.load_pretrained('checkpoints/best_off_peak_model.pt')
        
        if self.saved_start_state is None:
            self.save_start_state()
        
        for episode in range(self.episodes):
            self.current_episode = episode + 1
            start_time = time.time()
            
            # Check for early convergence
            if self.check_convergence() and episode > 20:
                print("\n✅ Training converged early! Stopping to save time.")
                break
            
            # Collect batch
            print(f"  Collecting {self.batch_rollouts} rollouts for Episode {episode+1}/{self.episodes}...")
            
            all_trajectories = []
            total_rewards = {i: 0 for i in range(30)}
            
            for rollout in range(self.batch_rollouts):
                print(f"    Rollout {rollout+1}/{self.batch_rollouts}:", end=' ')
                traj = self.collect_trajectory(show_progress=(rollout == 0))
                all_trajectories.append(traj)
                
                for i in range(30):
                    total_rewards[i] += traj['episode_rewards'][i]
                
                if traj['metrics']:
                    m = traj['metrics']
                    print(f"EJT={m.excess_journey_time:.2f}m, "
                          f"Wait={m.platform_wait_time:.2f}m, "
                          f"Headway σ²={m.headway_variance:.1f}")
            
            # Combine trajectories
            combined = {
                'states': np.concatenate([t['states'] for t in all_trajectories]),
                'actions': np.concatenate([t['actions'] for t in all_trajectories]),
                'rewards': np.concatenate([t['rewards'] for t in all_trajectories]),
                'log_probs': np.concatenate([t['log_probs'] for t in all_trajectories]),
                'values': np.concatenate([t['values'] for t in all_trajectories]),
                'dones': np.concatenate([t['dones'] for t in all_trajectories]),
                'episode_rewards': {i: total_rewards[i] / self.batch_rollouts for i in range(30)},
                'metrics': all_trajectories[-1]['metrics'],
                'step_metrics': all_trajectories[-1]['step_metrics']
            }
            
            # Update policy
            update_metrics = self.update_policy(combined)
            
            # Track metrics
            avg_reward = np.mean(list(combined['episode_rewards'].values()))
            elapsed = time.time() - start_time
            
            # Enhanced metrics tracking
            if combined['metrics']:
                m = combined['metrics']
                
                # Get passenger stats
                total_journeys = 0
                total_boarded = 0
                total_waiting = 0
                if hasattr(self.env, 'passenger_model'):
                    pm = self.env.passenger_model
                    total_journeys = len(pm.completed_journeys) if hasattr(pm, 'completed_journeys') else 0
                    total_boarded = pm.stats.get('total_boarded', 0) if hasattr(pm, 'stats') else 0
                    total_waiting = sum(len(p.waiting_passengers) for p in pm.platforms.values()) if hasattr(pm, 'platforms') else 0
                
                self.episode_metrics.append({
                    'episode': episode,
                    'avg_reward': avg_reward,
                    'time': elapsed,
                    'metrics': m,
                    'ejt': m.excess_journey_time,
                    'wait': m.platform_wait_time,
                    'headway_var': m.headway_variance,
                    'avg_occ': m.avg_train_occupancy,
                    'peak_occ': m.peak_train_occupancy,
                    'total_journeys': total_journeys,
                    'total_boarded': total_boarded,
                    'total_waiting': total_waiting,
                    'policy_loss': np.mean(update_metrics['policy_loss']),
                    'value_loss': np.mean(update_metrics['value_loss']),
                    'step_metrics': combined['step_metrics']
                })
                
                # Check if best overall (lower combined score is better)
                combined_score = m.excess_journey_time + m.platform_wait_time + (m.headway_variance / 10)
                is_best = False
                
                print(f"  Combined Score: {combined_score:.2f} (EJT:{m.excess_journey_time:.2f} + "
                      f"Wait:{m.platform_wait_time:.2f} + Headway/10:{m.headway_variance/10:.2f})")
                
                if combined_score < self.best_combined_score:
                    is_best = True
                    improvement = self.best_combined_score - combined_score if self.best_combined_score != float('inf') else 0
                    self.best_combined_score = combined_score
                    self.best_ejt = m.excess_journey_time
                    self.best_wait = m.platform_wait_time
                    self.best_headway_var = m.headway_variance
                    self.best_episode = episode + 1
                    
                    # Save best model
                    os.makedirs('checkpoints', exist_ok=True)
                    best_checkpoint = {
                        'episode': episode + 1,
                        'model_state': self.policy_net.state_dict(),
                        'optimizer_state': self.optimizer.state_dict(),
                        'metrics': m,
                        'scenario': self.scenario,
                        'score': combined_score
                    }
                    torch.save(best_checkpoint, f'checkpoints/best_{self.scenario}_model.pt')
                    if improvement > 0:
                        print(f"  🏆 New best model saved! Score: {combined_score:.2f} (improved by {improvement:.2f})")
                    else:
                        print(f"  🏆 First model saved! Score: {combined_score:.2f}")
            else:
                self.episode_metrics.append({
                    'episode': episode,
                    'avg_reward': avg_reward,
                    'time': elapsed,
                    'metrics': None
                })
                is_best = False
            
            # Print summary
            print(f"\n{'='*60}")
            print(f"Episode {episode+1}/{self.episodes} {'⭐ BEST' if is_best else ''}")
            print(f"{'='*60}")
            print(f"  Avg Reward: {avg_reward:.1f}")
            print(f"  Time: {elapsed:.1f}s")
            print(f"  Eps Clip: {self.eps_clip:.3f}")
            
            if combined['metrics']:
                m = combined['metrics']
                ejt_ok = "✓" if m.excess_journey_time <= self.ejt_target else "✗"
                wait_ok = "✓" if m.platform_wait_time <= self.wait_target else "✗"
                headway_ok = "✓" if m.headway_variance < 20 else "✗"
                
                print(f"\n  Metrics:")
                print(f"    EJT:         {m.excess_journey_time:.2f}m {ejt_ok} (target < {self.ejt_target})")
                print(f"    Wait:        {m.platform_wait_time:.2f}m {wait_ok} (target < {self.wait_target})")
                print(f"    Headway σ²:  {m.headway_variance:.1f} {headway_ok} (target < 20)")
                print(f"    Avg Occ:     {m.avg_train_occupancy:.1%}")
                print(f"    Peak Occ:    {m.peak_train_occupancy:.1%}")
                
                # Add passenger journey stats
                if hasattr(self.env, 'passenger_model'):
                    pm = self.env.passenger_model
                    total_journeys = len(pm.completed_journeys) if hasattr(pm, 'completed_journeys') else 0
                    total_boarded = pm.stats.get('total_boarded', 0) if hasattr(pm, 'stats') else 0
                    total_waiting = sum(len(p.waiting_passengers) for p in pm.platforms.values()) if hasattr(pm, 'platforms') else 0
                    
                    print(f"    Journeys:    {total_journeys:,} completed")
                    print(f"    Boarded:     {total_boarded:,} total")
                    print(f"    Waiting:     {total_waiting:,} currently")
            
            # Test statistical significance periodically
            if (episode + 1) % 10 == 0:
                significance = self.test_statistical_significance()
                if significance:
                    print("\n  📊 Statistical Significance Test:")
                    for metric, results in significance.items():
                        if results['significant']:
                            print(f"    {metric.upper()}: ✓ Significant improvement "
                                  f"({results['improvement']:.2f}, p={results['p_value']:.4f})")
                        else:
                            print(f"    {metric.upper()}: ✗ Not significant "
                                  f"(p={results['p_value']:.4f})")
            
            # Save checkpoint periodically
            if (episode + 1) % 10 == 0:
                os.makedirs('checkpoints', exist_ok=True)
                checkpoint = {
                    'episode': episode + 1,
                    'model_state': self.policy_net.state_dict(),
                    'optimizer_state': self.optimizer.state_dict(),
                    'metrics': self.episode_metrics,
                    'scenario': self.scenario
                }
                filename = f'checkpoints/{self.scenario}_{episode+1}.pt'
                torch.save(checkpoint, filename)
                print(f"  💾 Saved: {filename}")
        
        # Save all metrics for analysis
        with open(f'{self.scenario}_metrics.pkl', 'wb') as f:
            pickle.dump(self.episode_metrics, f)
        
        # Final statistical test
        final_significance = self.test_statistical_significance()
        
        print(f"\n{'='*60}")
        print(f"Training Complete for {self.scenario_name}")
        print(f"{'='*60}")
        print(f"Best Results (Episode {self.best_episode}):")
        print(f"  EJT:  {self.best_ejt:.2f} min")
        print(f"  Wait: {self.best_wait:.2f} min")
        print(f"  Headway Variance: {self.best_headway_var:.1f}")
        print(f"  Combined Score: {self.best_combined_score:.2f}")
        
        if final_significance:
            print("\nStatistical Significance:")
            for metric, results in final_significance.items():
                print(f"  {metric.upper()}: {'✓ Significant' if results['significant'] else '✗ Not significant'} "
                      f"(p={results['p_value']:.4f})")
        
        # Create all visualizations
        self.create_enhanced_plots()
        self.create_convergence_analysis()
        self.create_results_table()
    
    def create_enhanced_plots(self):
        """Create enhanced dissertation plots with convergence indicators"""
        sns.set_style("whitegrid")
        
        # Extract data
        episodes = [m['episode'] + 1 for m in self.episode_metrics]
        rewards = [m['avg_reward'] for m in self.episode_metrics]
        ejts = [m.get('ejt', None) for m in self.episode_metrics]
        waits = [m.get('wait', None) for m in self.episode_metrics]
        headway_vars = [m.get('headway_var', None) for m in self.episode_metrics]
        avg_occs = [m.get('avg_occ', 0)*100 if m.get('avg_occ') else None for m in self.episode_metrics]
        peak_occs = [m.get('peak_occ', 0)*100 if m.get('peak_occ') else None for m in self.episode_metrics]
        journeys = [m.get('total_journeys', 0) for m in self.episode_metrics]
        
        # Create comprehensive figure
        fig = plt.figure(figsize=(16, 12))
        
        # 1. EJT Convergence with EMA
        ax1 = plt.subplot(3, 3, 1)
        ax1.plot(episodes, ejts, 'b-', linewidth=1, alpha=0.3, label='Raw')
        if len(ejts) > 3:
            ema = pd.Series(ejts).ewm(span=3, adjust=False).mean()
            ax1.plot(episodes, ema, 'b-', linewidth=2, label='EMA')
        ax1.axhline(y=self.ejt_target, color='r', linestyle='--', alpha=0.5, label=f'Target ({self.ejt_target}m)')
        ax1.fill_between(episodes, 0, self.ejt_target, alpha=0.1, color='green')
        ax1.set_xlabel('Episode', fontsize=11)
        ax1.set_ylabel('Minutes', fontsize=11)
        ax1.set_title('Excess Journey Time', fontsize=12, fontweight='bold')
        ax1.legend(fontsize=9)
        ax1.grid(True, alpha=0.3)
        
        # 2. Wait Time Convergence with EMA
        ax2 = plt.subplot(3, 3, 2)
        ax2.plot(episodes, waits, 'orange', linewidth=1, alpha=0.3, label='Raw')
        if len(waits) > 3:
            ema = pd.Series(waits).ewm(span=3, adjust=False).mean()
            ax2.plot(episodes, ema, 'orange', linewidth=2, label='EMA')
        ax2.axhline(y=self.wait_target, color='r', linestyle='--', alpha=0.5, label=f'Target ({self.wait_target}m)')
        ax2.fill_between(episodes, 0, self.wait_target, alpha=0.1, color='green')
        ax2.set_xlabel('Episode', fontsize=11)
        ax2.set_ylabel('Minutes', fontsize=11)
        ax2.set_title('Platform Wait Time', fontsize=12, fontweight='bold')
        ax2.legend(fontsize=9)
        ax2.grid(True, alpha=0.3)
        
        # 3. Headway Variance
        ax3 = plt.subplot(3, 3, 3)
        ax3.plot(episodes, headway_vars, 'purple', linewidth=2, alpha=0.7)
        ax3.axhline(y=20, color='r', linestyle='--', alpha=0.5, label='Target (< 20)')
        ax3.fill_between(episodes, 0, 20, alpha=0.1, color='green')
        ax3.set_xlabel('Episode', fontsize=11)
        ax3.set_ylabel('Variance', fontsize=11)
        ax3.set_title('Headway Regularity', fontsize=12, fontweight='bold')
        ax3.legend(fontsize=9)
        ax3.grid(True, alpha=0.3)
        
        # 4. Learning Curve with Confidence Band
        ax4 = plt.subplot(3, 3, 4)
        ax4.plot(episodes, rewards, 'g-', alpha=0.2, linewidth=1)
        if len(rewards) > 5:
            window = 5
            rolling_avg = pd.Series(rewards).rolling(window).mean()
            rolling_std = pd.Series(rewards).rolling(window).std()
            ax4.plot(episodes, rolling_avg, 'r-', linewidth=2, label='5-Episode Avg')
            ax4.fill_between(episodes, 
                            rolling_avg - rolling_std, 
                            rolling_avg + rolling_std,
                            alpha=0.2, color='red', label='±1 std')
        ax4.set_xlabel('Episode', fontsize=11)
        ax4.set_ylabel('Average Reward', fontsize=11)
        ax4.set_title('Learning Progress', fontsize=12, fontweight='bold')
        ax4.legend(fontsize=9)
        ax4.grid(True, alpha=0.3)
        
        # 5. Occupancy Rates
        ax5 = plt.subplot(3, 3, 5)
        ax5.plot(episodes, avg_occs, 'teal', linewidth=2, alpha=0.7, label='Average')
        ax5.plot(episodes, peak_occs, 'red', linewidth=2, alpha=0.7, label='Peak')
        ax5.axhline(y=90, color='r', linestyle='--', alpha=0.3, label='Capacity Limit')
        ax5.set_xlabel('Episode', fontsize=11)
        ax5.set_ylabel('Occupancy (%)', fontsize=11)
        ax5.set_title('Train Occupancy', fontsize=12, fontweight='bold')
        ax5.legend(fontsize=9)
        ax5.grid(True, alpha=0.3)
        
        # 6. Passenger Throughput
        ax6 = plt.subplot(3, 3, 6)
        ax6.plot(episodes, journeys, 'darkgreen', linewidth=2, alpha=0.7)
        ax6.set_xlabel('Episode', fontsize=11)
        ax6.set_ylabel('Completed Journeys', fontsize=11)
        ax6.set_title('Passenger Throughput', fontsize=12, fontweight='bold')
        ax6.grid(True, alpha=0.3)
        
        # 7. Combined Score
        ax7 = plt.subplot(3, 3, 7)
        combined_scores = []
        for m in self.episode_metrics:
            if m.get('ejt') and m.get('wait') and m.get('headway_var'):
                score = m['ejt'] + m['wait'] + (m['headway_var'] / 10)
                combined_scores.append(score)
            else:
                combined_scores.append(None)
        ax7.plot(episodes, combined_scores, 'darkred', linewidth=2, alpha=0.7)
        if self.has_converged:
            ax7.axvline(x=self.current_episode, color='g', linestyle=':', 
                       alpha=0.5, label=f'Converged: Ep {self.current_episode}')
        ax7.set_xlabel('Episode', fontsize=11)
        ax7.set_ylabel('Combined Score', fontsize=11)
        ax7.set_title('Overall Performance (lower is better)', fontsize=12, fontweight='bold')
        ax7.legend(fontsize=9)
        ax7.grid(True, alpha=0.3)
        
        # 8. Target Achievement Rate
        ax8 = plt.subplot(3, 3, 8)
        ejt_met = [1 if e and e <= self.ejt_target else 0 for e in ejts]
        wait_met = [1 if w and w <= self.wait_target else 0 for w in waits]
        headway_met = [1 if h and h < 20 else 0 for h in headway_vars]
        
        if len(episodes) > 0:
            cum_ejt = np.cumsum(ejt_met) / np.arange(1, len(ejt_met) + 1) * 100
            cum_wait = np.cumsum(wait_met) / np.arange(1, len(wait_met) + 1) * 100
            cum_headway = np.cumsum(headway_met) / np.arange(1, len(headway_met) + 1) * 100
            
            ax8.plot(episodes, cum_ejt, 'b-', linewidth=2, alpha=0.7, label='EJT')
            ax8.plot(episodes, cum_wait, 'orange', linewidth=2, alpha=0.7, label='Wait')
            ax8.plot(episodes, cum_headway, 'purple', linewidth=2, alpha=0.7, label='Headway')
        
        ax8.set_xlabel('Episode', fontsize=11)
        ax8.set_ylabel('Target Achievement (%)', fontsize=11)
        ax8.set_title('Cumulative Success Rate', fontsize=12, fontweight='bold')
        ax8.legend(fontsize=9)
        ax8.grid(True, alpha=0.3)
        
        # 9. Summary Statistics Box
        ax9 = plt.subplot(3, 3, 9)
        ax9.axis('off')
        
        # Calculate statistics
        final_ejt = ejts[-1] if ejts[-1] else 0
        final_wait = waits[-1] if waits[-1] else 0
        final_headway = headway_vars[-1] if headway_vars[-1] else 0
        
        # Get significance test results
        significance = self.test_statistical_significance()
        sig_text = ""
        if significance:
            for metric, results in significance.items():
                sig_text += f"\n  • {metric.upper()}: {'✓ Significant' if results['significant'] else '✗ Not significant'}"
        
        summary_text = f"""
        {self.scenario_name} Training Summary
        
        Best Performance (Episode {self.best_episode}):
          • EJT: {self.best_ejt:.2f} min (target < {self.ejt_target})
          • Wait: {self.best_wait:.2f} min (target < {self.wait_target})
          • Headway σ²: {self.best_headway_var:.1f} (target < 20)
        
        Final Performance:
          • EJT: {final_ejt:.2f} min
          • Wait: {final_wait:.2f} min
          • Headway σ²: {final_headway:.1f}
        
        Improvement:
          • EJT: {((ejts[0] - self.best_ejt) / ejts[0] * 100) if ejts[0] else 0:.1f}%
          • Wait: {((waits[0] - self.best_wait) / waits[0] * 100) if waits[0] else 0:.1f}%
        
        Statistical Significance:{sig_text if sig_text else ' N/A'}
        """
        
        ax9.text(0.1, 0.5, summary_text, transform=ax9.transAxes,
                fontsize=10, verticalalignment='center',
                bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
        
        plt.suptitle(f'MAPPO Training Analysis - {self.scenario_name}', fontsize=14, fontweight='bold', y=1.02)
        plt.tight_layout()
        
        # Save in multiple formats
        plt.savefig(f'{self.scenario}_dissertation_analysis.png', dpi=300, bbox_inches='tight')
        plt.savefig(f'{self.scenario}_dissertation_analysis.pdf', format='pdf', bbox_inches='tight')
        print(f"📊 Saved dissertation plots: {self.scenario}_dissertation_analysis.png/pdf")
        plt.close()
    
    def create_convergence_analysis(self):
        """Create dedicated convergence analysis plots"""
        fig, axes = plt.subplots(2, 2, figsize=(12, 10))
        
        episodes = [m['episode'] + 1 for m in self.episode_metrics]
        ejts = [m.get('ejt', None) for m in self.episode_metrics]
        waits = [m.get('wait', None) for m in self.episode_metrics]
        rewards = [m['avg_reward'] for m in self.episode_metrics]
        
        # 1. EJT with convergence indicators
        ax1 = axes[0, 0]
        ax1.plot(episodes, ejts, 'b-', alpha=0.3, linewidth=1)
        if len(ejts) > 5:
            ema = pd.Series(ejts).ewm(span=5, adjust=False).mean()
            ax1.plot(episodes, ema, 'b-', linewidth=2, label='EMA (α=0.33)')
        
        ax1.axhline(y=self.ejt_target, color='g', linestyle='--', label=f'Target')
        ax1.fill_between(episodes, self.ejt_target*0.9, self.ejt_target*1.1, 
                         alpha=0.1, color='green', label='±10% band')
        
        # Mark first success
        first_success = next((i for i, v in enumerate(ejts) if v and v <= self.ejt_target), None)
        if first_success:
            ax1.axvline(x=first_success+1, color='r', linestyle=':', alpha=0.5, 
                       label=f'First success: Ep {first_success+1}')
        
        ax1.set_xlabel('Episode')
        ax1.set_ylabel('EJT (minutes)')
        ax1.set_title('EJT Convergence Analysis')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # 2. Reward variance (stability)
        ax2 = axes[0, 1]
        if len(rewards) > 10:
            variance_window = 10
            reward_variance = [np.var(rewards[max(0,i-variance_window):i+1]) 
                              for i in range(len(rewards))]
            ax2.plot(episodes, reward_variance, 'purple', linewidth=2)
            ax2.set_ylabel('Reward Variance (10-ep window)')
            ax2.set_xlabel('Episode')
            ax2.set_title('Learning Stability')
            ax2.grid(True, alpha=0.3)
        
        # 3. Convergence rate comparison
        ax3 = axes[1, 0]
        metrics_to_compare = {
            'EJT': ejts,
            'Wait': waits,
        }
        
        for name, values in metrics_to_compare.items():
            if values[0]:
                normalized = [(values[0] - v) / values[0] * 100 for v in values]
                ax3.plot(episodes, normalized, label=f'{name} improvement (%)')
        
        ax3.axhline(y=0, color='k', linestyle='-', alpha=0.3)
        ax3.set_xlabel('Episode')
        ax3.set_ylabel('Improvement from Start (%)')
        ax3.set_title('Relative Performance Gains')
        ax3.legend()
        ax3.grid(True, alpha=0.3)
        
        # 4. Loss curves if available
        ax4 = axes[1, 1]
        if 'policy_loss' in self.episode_metrics[0]:
            policy_losses = [m.get('policy_loss', 0) for m in self.episode_metrics]
            value_losses = [m.get('value_loss', 0) for m in self.episode_metrics]
            
            ax4.plot(episodes, policy_losses, 'r-', label='Policy Loss', alpha=0.7)
            ax4.plot(episodes, value_losses, 'b-', label='Value Loss', alpha=0.7)
            ax4.set_xlabel('Episode')
            ax4.set_ylabel('Loss')
            ax4.set_title('Training Loss Curves')
            ax4.legend()
            ax4.grid(True, alpha=0.3)
        
        plt.suptitle(f'Convergence Analysis - {self.scenario_name}', fontsize=14, fontweight='bold')
        plt.tight_layout()
        
        plt.savefig(f'{self.scenario}_convergence_analysis.png', dpi=300, bbox_inches='tight')
        print(f"📈 Saved convergence analysis: {self.scenario}_convergence_analysis.png")
        plt.close()
    
    def create_results_table(self):
        """Create LaTeX table of results for dissertation"""
        
        # Get final metrics and significance
        final_metrics = self.episode_metrics[-1] if self.episode_metrics else {}
        significance = self.test_statistical_significance()
        
        # Determine compliance
        ejt_compliant = "Yes" if self.best_ejt <= self.ejt_target else "No"
        wait_compliant = "Yes" if self.best_wait <= self.wait_target else "No"
        headway_compliant = "Yes" if self.best_headway_var < 20 else "No"
        
        # Get p-values if available
        ejt_p = significance['ejt']['p_value'] if significance and 'ejt' in significance else 'N/A'
        wait_p = significance['wait']['p_value'] if significance and 'wait' in significance else 'N/A'
        
        latex_table = f"""
        % MAPPO Performance Table - {self.scenario_name}
        \\begin{{table}}[h]
        \\centering
        \\caption{{MAPPO Performance Results - {self.scenario_name} Scenario}}
        \\label{{tab:mappo_{self.scenario}}}
        \\begin{{tabular}}{{lcccc}}
        \\toprule
        \\textbf{{Metric}} & \\textbf{{Best Achieved}} & \\textbf{{Target}} & \\textbf{{Compliant}} & \\textbf{{p-value}} \\\\
        \\midrule
        Excess Journey Time (min) & {self.best_ejt:.2f} & $<$ {self.ejt_target} & {ejt_compliant} & {f'{ejt_p:.4f}' if isinstance(ejt_p, float) else ejt_p} \\\\
        Platform Wait Time (min) & {self.best_wait:.2f} & $<$ {self.wait_target} & {wait_compliant} & {f'{wait_p:.4f}' if isinstance(wait_p, float) else wait_p} \\\\
        Headway Variance & {self.best_headway_var:.1f} & $<$ 20 & {headway_compliant} & -- \\\\
        \\midrule
        Average Occupancy (\\%) & {final_metrics.get('avg_occ', 0)*100:.1f} & -- & -- & -- \\\\
        Peak Occupancy (\\%) & {final_metrics.get('peak_occ', 0)*100:.1f} & $<$ 90 & {"Yes" if final_metrics.get('peak_occ', 0) < 0.9 else "No"} & -- \\\\
        Completed Journeys & {final_metrics.get('total_journeys', 0):,} & -- & -- & -- \\\\
        Convergence Episode & {self.current_episode if self.has_converged else 'N/A'} & -- & -- & -- \\\\
        \\bottomrule
        \\end{{tabular}}
        \\end{{table}}
        """
        
        # Save to file
        with open(f'{self.scenario}_results_table.tex', 'w') as f:
            f.write(latex_table)
        
        print(f"📄 Saved LaTeX table: {self.scenario}_results_table.tex")


def main():
    import argparse
    
    parser = argparse.ArgumentParser(description='Enhanced MAPPO Training for Peak/Off-Peak')
    parser.add_argument('--scenario', type=str, choices=['peak', 'off_peak'], 
                       default='peak', help='Training scenario')
    parser.add_argument('--episodes', type=int, default=30, 
                       help='Number of episodes')
    parser.add_argument('--batch-rollouts', type=int, default=2,
                       help='Rollouts per batch')
    parser.add_argument('--pretrained', type=str, default=None,
                       help='Path to pretrained model checkpoint')
    
    args = parser.parse_args()
    
    trainer = DualScenarioMAPPOTrainer(
        scenario=args.scenario,
        episodes=args.episodes,
        batch_rollouts=args.batch_rollouts
    )
    
    if args.pretrained:
        trainer.load_pretrained(args.pretrained)
    
    trainer.train()


if __name__ == "__main__":
    main()