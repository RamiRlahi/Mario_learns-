import gymnasium as gym
import gym_super_mario_bros
from nes_py.wrappers import JoypadSpace
from gym_super_mario_bros.actions import SIMPLE_MOVEMENT


def main():
    # Create Mario environment
    env = gym.make(
        "SuperMarioBros-v0",
        render_mode="human"
    )

    # Reduce available actions (7 actions instead of 256)
    env = JoypadSpace(env, SIMPLE_MOVEMENT)

    # Start the game
    observation, info = env.reset()

    print("Environment initialized!")
    print("Observation shape:", observation.shape)
    print("Available actions:", env.action_space.n)

    try:
        for step in range(1000):
            # Choose a random action
            action = env.action_space.sample()

            # Execute action
            observation, reward, terminated, truncated, info = env.step(action)

            # Render frame to the window
            env.render()

            # Restart if episode ends
            if terminated or truncated:
                observation, info = env.reset()

    except KeyboardInterrupt:
        print("\nInterrupted by user.")
    finally:
        env.close()
        print("Environment closed cleanly.")


if __name__ == "__main__":
    main()

