import gymnasium as gym
import gym_super_mario_bros
from nes_py.wrappers import JoypadSpace
from gym_super_mario_bros.actions import SIMPLE_MOVEMENT
import cv2


def main():
    # Create Mario environment
    env = gym.make(
        "SuperMarioBros-v0",
        render_mode="rgb_array"
    )

    # Reduce available actions (7 actions instead of 256)
    env = JoypadSpace(env, SIMPLE_MOVEMENT)

    # Start the game
    observation, info = env.reset()

    print("Environment initialized!")
    print("Observation shape:", observation.shape)
    print("Available actions:", env.action_space.n)

    try:
        while True:
            # Choose a random action
            action = env.action_space.sample()

            # Execute action
            observation, reward, terminated, truncated, info = env.step(action)

            # Display the RGB frame with OpenCV. The pyglet human renderer
            # bundled with nes-py is incompatible with some modern Python versions.
            frame = env.render()
            cv2.imshow("Super Mario Bros", cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
            if cv2.getWindowProperty("Super Mario Bros", cv2.WND_PROP_VISIBLE) < 1:
                break
            # Restart if episode ends
            if terminated or truncated:
                observation, info = env.reset()

    except KeyboardInterrupt:
        print("\nInterrupted by user.")
    finally:
        env.close()
        cv2.destroyAllWindows()
        print("Environment closed cleanly.")


if __name__ == "__main__":
    main()

