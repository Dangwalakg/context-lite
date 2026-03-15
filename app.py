"""
ContextLayer Lite + DecisionOS
A Streamlit prototype demonstrating how structured personal context
improves AI responses compared to generic answers.
"""

import json
import os
from pathlib import Path

from openai import OpenAI
import streamlit as st

client = OpenAI(
    api_key=os.environ.get("API KEY"),
    base_url="https://api.groq.com/openai/v1"
)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
DATA_DIR = Path("data")
PROFILE_PATH = DATA_DIR / "profile.json"
LOGS_PATH = DATA_DIR / "logs.json"

# ---------------------------------------------------------------------------
# Helpers – file I/O
# ---------------------------------------------------------------------------

def _ensure_data_dir():
    DATA_DIR.mkdir(exist_ok=True)


def load_profile() -> dict | None:
    if PROFILE_PATH.exists():
        return json.loads(PROFILE_PATH.read_text())
    return None


def save_profile(profile: dict):
    _ensure_data_dir()
    PROFILE_PATH.write_text(json.dumps(profile, indent=2))


def load_logs() -> list[str]:
    if LOGS_PATH.exists():
        return json.loads(LOGS_PATH.read_text())
    return []


def save_logs(logs: list[str]):
    _ensure_data_dir()
    LOGS_PATH.write_text(json.dumps(logs, indent=2))


# ---------------------------------------------------------------------------
# Context Engine (rule-based keyword detection)
# ---------------------------------------------------------------------------

def build_context_summary(question: str, profile: dict, logs: list[str]) -> str:
    """Select relevant profile fields based on keywords in the question."""
    q = question.lower()
    parts: list[str] = []

    if "time" in q or "schedule" in q or "manage" in q:
        parts.append(f"- Sleep: {profile['sleep_hours']} hours/day")
        parts.append(f"- Commute: {profile['commute_hours']} hours/day")
        parts.append(f"- Work/College Hours: {profile['work_hours']} hours/day")

    if "energy" in q or "tired" in q or "fatigue" in q:
        parts.append(f"- Sleep: {profile['sleep_hours']} hours/day")
        parts.append(f"- Energy Level: {profile['energy_level']}/10")

    if "focus" in q or "concentrate" in q or "distract" in q:
        parts.append(f"- Energy Level: {profile['energy_level']}/10")
        if logs:
            recent = logs[-3:]  # last 3 log entries
            parts.append("- Recent Daily Logs:")
            for log in recent:
                parts.append(f"    • {log}")

    # Always include goals
    parts.append(f"- Main Goals: {profile['main_goals']}")
    if profile.get("notes"):
        parts.append(f"- Additional Notes: {profile['notes']}")

    # Deduplicate while preserving order
    seen: set[str] = set()
    unique: list[str] = []
    for p in parts:
        if p not in seen:
            seen.add(p)
            unique.append(p)

    return "User Context Summary:\n" + "\n".join(unique)


# ---------------------------------------------------------------------------
# DecisionOS – rule-based bottleneck detection
# ---------------------------------------------------------------------------

def detect_bottlenecks(profile: dict) -> list[str]:
    bottlenecks: list[str] = []
    if profile["commute_hours"] > 2:
        bottlenecks.append("Travel Time (commute > 2 hrs/day)")
    if profile["sleep_hours"] < 6:
        bottlenecks.append("Sleep Deficit (sleep < 6 hrs/day)")
    if profile["energy_level"] <= 4:
        bottlenecks.append("Low Energy (energy ≤ 4/10)")
    if profile["work_hours"] > 9:
        bottlenecks.append("Overcommitment (work > 9 hrs/day)")
    return bottlenecks


# ---------------------------------------------------------------------------
# Groq helpers (cloud LLM via Groq API)
# ---------------------------------------------------------------------------

def ask_groq(prompt: str) -> str:
    response = client.chat.completions.create(
        model="llama3-8b-8192",
        messages=[
            {"role": "user", "content": prompt}
        ]
    )
    return response.choices[0].message.content


def call_generic(question: str) -> str:
    prompt = (
        "You are a helpful assistant. Answer clearly and practically.\n\n"
        f"{question}"
    )
    return ask_groq(prompt)


def call_context_aware(
    question: str,
    context_summary: str,
    bottleneck_text: str,
) -> str:
    prompt = (
        "You are a helpful personal advisor. Use the provided context "
        "to give personalized, actionable advice.\n\n"
        "Answer the following question. Consider this structured user context "
        "and bottleneck analysis before giving advice.\n\n"
        f"{context_summary}\n\n"
        f"{bottleneck_text}\n\n"
        f"Question: {question}"
    )
    return ask_groq(prompt)


# ---------------------------------------------------------------------------
# Streamlit UI
# ---------------------------------------------------------------------------

def main():
    st.set_page_config(page_title="ContextLayer Lite + DecisionOS", layout="wide")
    st.title("🧠 ContextLayer Lite + DecisionOS")
    st.caption("See how structured personal context improves AI responses.")

    # ---- Sidebar: Profile Setup ----
    with st.sidebar:
        st.header("👤 Profile Setup")
        existing = load_profile() or {}

        name = st.text_input("Name", value=existing.get("name", ""))
        sleep_hours = st.slider("Sleep (hours/day)", 0.0, 14.0, existing.get("sleep_hours", 7.0), 0.5)
        commute_hours = st.slider("Commute (hours/day)", 0.0, 6.0, existing.get("commute_hours", 1.0), 0.5)
        energy_level = st.slider("Daily Energy Level", 1, 10, existing.get("energy_level", 5))
        work_hours = st.slider("Work/College (hours/day)", 0.0, 16.0, existing.get("work_hours", 8.0), 0.5)
        main_goals = st.text_area("Main Goals", value=existing.get("main_goals", ""))
        notes = st.text_area("Additional Notes", value=existing.get("notes", ""))

        if st.button("💾 Save Profile"):
            profile = {
                "name": name,
                "sleep_hours": sleep_hours,
                "commute_hours": commute_hours,
                "energy_level": energy_level,
                "work_hours": work_hours,
                "main_goals": main_goals,
                "notes": notes,
            }
            save_profile(profile)
            st.success("Profile saved!")

    # ---- Daily Log ----
    st.header("📓 Daily Log")
    logs = load_logs()
    new_log = st.text_area("Write today's log entry", key="daily_log")
    if st.button("➕ Add Log Entry") and new_log.strip():
        logs.append(new_log.strip())
        save_logs(logs)
        st.success("Log entry added!")
        st.rerun()

    if logs:
        with st.expander(f"View past logs ({len(logs)} entries)"):
            for i, log in enumerate(reversed(logs), 1):
                st.markdown(f"**{i}.** {log}")

    # ---- Question Input ----
    st.header("❓ Ask a Question")
    question = st.text_input("Enter your question for AI")

    if st.button("🚀 Get Answers") and question.strip():
        profile = load_profile()
        if not profile:
            st.warning("Please fill in your profile in the sidebar first.")
            st.stop()

        # Context engine
        context_summary = build_context_summary(question, profile, logs)

        # DecisionOS bottleneck detection
        bottlenecks = detect_bottlenecks(profile)
        if bottlenecks:
            bottleneck_text = "Primary Bottleneck Detected: " + bottlenecks[0]
            if len(bottlenecks) > 1:
                bottleneck_text += "\nAdditional Bottlenecks: " + ", ".join(bottlenecks[1:])
        else:
            bottleneck_text = "No major bottlenecks detected."

        # AI calls
        with st.spinner("Generating responses…"):
            generic_answer = call_generic(question)
            context_answer = call_context_aware(question, context_summary, bottleneck_text)

        # ---- Output: side-by-side ----
        col1, col2 = st.columns(2)

        with col1:
            st.subheader("💬 Generic AI Response")
            st.markdown(generic_answer)

        with col2:
            st.subheader("🎯 Context-Aware AI Response")
            st.markdown(context_answer)

        # Bottleneck display
        st.divider()
        st.subheader("⚠️ DecisionOS – Bottleneck Analysis")
        if bottlenecks:
            for b in bottlenecks:
                st.warning(b)
        else:
            st.info("No major bottlenecks detected based on your profile.")

        # Show context used
        with st.expander("🔍 Context sent to AI"):
            st.code(context_summary + "\n\n" + bottleneck_text)


if __name__ == "__main__":
    main()
