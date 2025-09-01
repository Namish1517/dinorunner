import time
import streamlit as st

import gym
import gym_chrome_dino
from stable_baselines3 import PPO

st.set_page_config(page_title="Dino Runner", page_icon="🦖")
st.title("Chrome Dino PPO Player 🦖")

# Controls
render = st.checkbox("Render window (slower; requires display)", value=False)
max_steps = st.number_input("Max steps per run", min_value=100, max_value=20000, value=2000, step=100)
start = st.button("Start")

status = st.empty()
log = st.empty()

if start:
    status.info("Loading environment and model...")
    # Build the same env used for training
    env = gym.make("ChromeDino-v0", accelerate=False, autoscale=True)

    # Load the trained agent
    model = PPO.load("ppo_dino", env=env)  

    status.success("Loaded. Running agent...")

    # Reset obs (gym vs gymnasium compatibility)
    obs = env.reset()
    if isinstance(obs, tuple):
        obs = obs

    total_reward = 0.0
    done = False
    steps = 0

    while not done and steps < max_steps:
        action, _ = model.predict(obs, deterministic=True)
        obs, reward, done, info = env.step(action)
        total_reward += float(reward)
        steps += 1

        if render:
            env.render()
            # slow slightly so the render can be seen
            time.sleep(0.01)

        if steps % 50 == 0:
            log.write(f"Steps: {steps} | Total reward: {total_reward:.3f}")

    status.warning(f"Finished. Steps={steps}, Total reward={total_reward:.3f}")
