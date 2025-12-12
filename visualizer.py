import pygame
import numpy as np

class DQNVisualizer:
    def __init__(self, env):
        pygame.init()
        
        # Get the screen size from the environment
        # We need to render once to get the shape if not available directly
        # But usually env.observation_space.shape is for state, not render output.
        # So we do a test render.
        # Note: env.reset() should be called before this if not already.
        # We assume env is passed in a state where it can be rendered or we reset it temporarily?
        # To be safe, let's just assume the user calls this after env creation.
        # But we need frame size. 
        # Let's rely on the first render call to set up the window if we want to be fully dynamic,
        # or just do a quick check here.
        
        # Actually, in agent.py we did:
        # env.reset()
        # sample_frame = env.render()
        # frame_height, frame_width, _ = sample_frame.shape
        
        # Let's do that here but be careful not to mess up env state if possible.
        # Since this is init, it's likely before training/eval loop.
        
        # However, to be cleaner, let's just initialize with None and setup on first render
        self.screen = None
        self.font = pygame.font.SysFont(None, 24)
        self.clock = pygame.time.Clock()
        self.panel_width = 600
        self.frame_width = 0
        self.frame_height = 0
        self.window_width = 0
        self.window_height = 0

    def _setup_window(self, frame):
        self.frame_height, self.frame_width, _ = frame.shape
        print(f"Visualizer Frame Shape: {frame.shape}") # Verify frame size
        
        # Dynamic scaling: Zoom in only if the frame is small
        if self.frame_width < 400:
            self.scale_factor = 2
        else:
            self.scale_factor = 1
        
        self.window_width = (self.frame_width * self.scale_factor) + self.panel_width
        self.window_height = self.frame_height * self.scale_factor
        
        self.screen = pygame.display.set_mode((self.window_width, self.window_height))
        pygame.display.set_caption("DQN Agent Evaluation")

    def render(self, env, episode_reward, episode_rewards_history, action, q_values, is_training, num_actions, action_meanings=None, terminated=False, truncated=False):
        # Handle PyGame events
        manual_action = None
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                pygame.quit()
                return False, None # Signal to stop

            if event.type == pygame.KEYDOWN:
                if event.key == pygame.K_SPACE:
                    manual_action = 1 # FIRE
                elif event.key == pygame.K_RIGHT:
                    manual_action = 2 # RIGHT
                elif event.key == pygame.K_LEFT:
                    manual_action = 3 # LEFT
                # Assuming 0 is NOOP

        # Render environment
        frame = env.render()
        
        if self.screen is None:
            self._setup_window(frame)

        # Convert frame (H, W, C) to (W, H) surface for PyGame
        # PyGame expects (W, H) and RGB
        frame_surface = pygame.surfarray.make_surface(frame.swapaxes(0, 1))
        
        # Scale up for display
        if self.scale_factor != 1:
            frame_surface = pygame.transform.scale(frame_surface, (self.frame_width * self.scale_factor, self.frame_height * self.scale_factor))
        
        self.screen.fill((0, 0, 0))
        self.screen.blit(frame_surface, (0, 0))
        
        self._draw_info_panel(episode_reward, episode_rewards_history, action, q_values, is_training, num_actions, env, action_meanings)

        if terminated or truncated:
            self._draw_termination_overlay(terminated, truncated)

        pygame.display.flip()
        self.clock.tick(60) # Limit FPS
        return True, manual_action

    def _draw_info_panel(self, episode_reward, episode_rewards_history, action, q_values, is_training, num_actions, env, action_meanings):
        # Background for panel
        pygame.draw.rect(self.screen, (30, 30, 30), (self.frame_width * self.scale_factor, 0, self.panel_width, self.window_height))
        
        # Text color
        text_color = (255, 255, 255)
        
        # Display Episode Reward
        reward_text = self.font.render(f"Current Reward: {episode_reward:.2f}", True, text_color)
        self.screen.blit(reward_text, (self.frame_width * self.scale_factor + 10, 20))
        
        # --- Reward Timeline Graph ---
        graph_x = self.frame_width * self.scale_factor + 10
        graph_y = 50
        graph_w = self.panel_width - 20
        graph_h = 100
        
        self._draw_reward_timeline(episode_rewards_history, graph_x, graph_y, graph_w, graph_h)

        # --- Action Q-values Bar Graph ---
        y_offset = graph_y + graph_h + 20
        header_text = self.font.render("Actions & Q-values:", True, text_color)
        self.screen.blit(header_text, (self.frame_width * self.scale_factor + 10, y_offset))
        y_offset += 30
        
        if not is_training and q_values is not None:
             self._draw_action_bars(q_values, action, num_actions, env, y_offset, action_meanings)

    def _draw_reward_timeline(self, episode_rewards_history, x, y, w, h):
        pygame.draw.rect(self.screen, (50, 50, 50), (x, y, w, h))
        
        if len(episode_rewards_history) > 1:
            # Normalize points to fit in graph
            min_r = min(episode_rewards_history)
            max_r = max(episode_rewards_history)
            range_r = max_r - min_r if max_r != min_r else 1.0
            
            points = []
            for i, r in enumerate(episode_rewards_history):
                px = x + (i / len(episode_rewards_history)) * w
                # Invert y because screen coordinates go down
                py = y + h - ((r - min_r) / range_r) * h
                points.append((px, py))
            
            if len(points) > 1:
                pygame.draw.lines(self.screen, (0, 255, 255), False, points, 2)

    def _draw_action_bars(self, q_values, action, num_actions, env, y_offset, action_meanings=None):
        # q_values is a tensor, convert to list
        q_vals = q_values.tolist()
        if isinstance(q_vals, float): # Single action output? unlikely with argmax logic but safe check
                q_vals = [q_vals]
        
        # Get action names if possible, else indices
        if action_meanings is None:
            try:
                action_meanings = env.unwrapped.get_action_meanings()
            except AttributeError:
                action_meanings = [f"Action {i}" for i in range(num_actions)]
        
        # Find min/max for normalization
        min_q = min(q_vals)
        max_q = max(q_vals)
        range_q = max_q - min_q if max_q != min_q else 1.0
        
        bar_max_width = self.panel_width - 310 # Leave space for text
        bar_start_x = self.frame_width * self.scale_factor + 300
        
        for i, q in enumerate(q_vals):
            action_name = action_meanings[i] if i < len(action_meanings) else f"Action {i}"
            
            # Highlight chosen action
            is_selected = (i == action.item())
            color = (0, 255, 0) if is_selected else (200, 200, 200)
            
            # Draw Text
            text = self.font.render(f"{action_name}: {q:.2f}", True, color)
            self.screen.blit(text, (self.frame_width * self.scale_factor + 10, y_offset))
            
            # Draw Bar
            # Normalize q to 0-1 range for bar length relative to min/max of this step
            normalized_val = (q - min_q) / range_q
            bar_width = int(normalized_val * bar_max_width)
            
            # Ensure at least a small line if it's the min value but selected
            if bar_width < 2: bar_width = 2
            
            bar_rect = pygame.Rect(bar_start_x, y_offset + 5, bar_width, 15)
            pygame.draw.rect(self.screen, color, bar_rect)
            
            y_offset += 25

    def close(self):
        pygame.quit()

    def _draw_termination_overlay(self, terminated, truncated):
        overlay = pygame.Surface((self.window_width, self.window_height), pygame.SRCALPHA)
        overlay.fill((0, 0, 0, 150)) # Semi-transparent black
        self.screen.blit(overlay, (0, 0))
        
        text = ""
        color = (255, 255, 255)
        if terminated:
            text = "TERMINATED"
            color = (255, 50, 50)
        elif truncated:
            text = "TRUNCATED"
            color = (255, 200, 50)
            
        font_large = pygame.font.SysFont(None, 72)
        text_surf = font_large.render(text, True, color)
        text_rect = text_surf.get_rect(center=(self.window_width // 2, self.window_height // 2))
        self.screen.blit(text_surf, text_rect)
