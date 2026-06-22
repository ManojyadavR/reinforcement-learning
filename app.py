import streamlit as st
import gymnasium as gym
from stable_baselines3 import PPO

import os
import glob
import shutil
from gymnasium.wrappers import RecordVideo

st.set_page_config(page_title="RL CartPole Game", page_icon="🎮")

st.title("🎮 Reinforcement Learning Game")
st.write("AI agent playing CartPole using PPO algorithm.")

try:
    model = PPO.load("cartpole_rl_model.zip")
    st.success("Model loaded successfully ✅")
except Exception as e:
    st.error("Model loading failed ❌")
    st.write(e)
    st.stop()

if st.button("Run AI Agent"):

    video_folder = "videos"

    # Delete old video folder
    if os.path.exists(video_folder):
        shutil.rmtree(video_folder)

    env = gym.make("CartPole-v1", render_mode="rgb_array")
    env = RecordVideo(
        env,
        video_folder=video_folder,
        episode_trigger=lambda episode_id: True
    )

    obs, info = env.reset()
    total_reward = 0
    step = 0

    while True:
        action, _ = model.predict(obs)
        obs, reward, terminated, truncated, info = env.step(action)
        total_reward += reward
        step += 1

        if terminated or truncated:
            break

    env.close()

    st.success("Game completed ✅")
    st.write("Total Reward:", total_reward)
    st.write("Steps survived:", step)

    videos = glob.glob("videos/*.mp4")

    if videos:
        st.video(videos[0])
    else:
        st.warning("Video not found. Try running again.")