# ui.py
"""
Data Science Data Prep Studio
Streamlit frontend for the DataPrep Agent.

Run with:
  streamlit run ui.py
"""

import sys
from pathlib import Path
import streamlit as st

# ── Add project root to path ──────────────────────────────────────────────────
sys.path.insert(0, str(Path(__file__).parent))

from agent import run_agent

# ══════════════════════════════════════════════════════════════════════════════
#  PAGE CONFIG — must be the first Streamlit call
# ══════════════════════════════════════════════════════════════════════════════

st.set_page_config(
    page_title = "Data Science Data Prep Studio",
    page_icon  = "⚗️",
    layout     = "wide",
)

# ══════════════════════════════════════════════════════════════════════════════
#  CUSTOM CSS
# ══════════════════════════════════════════════════════════════════════════════

st.markdown("""
<style>
  /* Sidebar background */
  [data-testid="stSidebar"] {
    background: #f5f3ff;
  }

  /* Remove default top padding */
  .block-container {
    padding-top: 1.5rem;
  }

  /* Tool badge pill */
  .tool-badge {
    display:       inline-block;
    background:    #ede9fe;
    color:         #5b21b6;
    font-size:     11px;
    font-weight:   600;
    padding:       2px 10px;
    border-radius: 20px;
    margin:        2px 3px;
  }

  /* Welcome card */
  .welcome-card {
    background:    #f5f3ff;
    border:        1px solid #ddd6fe;
    border-radius: 12px;
    padding:       24px 28px;
    margin-bottom: 16px;
  }

  /* Suggestion chips */
  .chip-row {
    display:   flex;
    flex-wrap: wrap;
    gap:       8px;
    margin-top: 12px;
  }
</style>
""", unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
#  SESSION STATE
# ══════════════════════════════════════════════════════════════════════════════

def init_state():
    defaults = {
        "messages":  [],     # list of {role, content, images, tools}
        "history":   [],     # raw LLM history passed to run_agent
        "filename":  None,   # currently active filename
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v

init_state()


# ══════════════════════════════════════════════════════════════════════════════
#  SIDEBAR
# ══════════════════════════════════════════════════════════════════════════════

with st.sidebar:
    st.markdown("## ⚗️ Data Prep Studio")
    st.caption("AI-powered data preprocessing assistant")
    st.divider()

    # ── File upload ───────────────────────────────────────────────────────────
    st.markdown("### 📂 Upload your dataset")
    uploaded_file = st.file_uploader(
        label      = "Drop a CSV file here",
        type       = ["csv"],
        help       = "Your file will be available to the agent immediately",
        label_visibility = "collapsed",
    )

    if uploaded_file:
        # ── Save to data/ folder so agent tools can find it ───────────────────
        data_dir  = Path(__file__).parent / "data"
        data_dir.mkdir(exist_ok=True)
        save_path = data_dir / uploaded_file.name

        with open(save_path, "wb") as f:
            f.write(uploaded_file.getbuffer())

        # ── Only trigger welcome message when a NEW file is uploaded ──────────
        if st.session_state.filename != uploaded_file.name:
            st.session_state.filename = uploaded_file.name
            st.session_state.messages = []
            st.session_state.history  = []

            # Auto-profile the file — kick off the conversation
            with st.spinner("Analysing your file..."):
                welcome_prompt = (
                    f"The user just uploaded a file called '{uploaded_file.name}'. "
                    f"Please profile it using profile_dataframe and give me a clear "
                    f"summary of what you found. Then show a numbered menu of what "
                    f"we can do next."
                )
                reply, history, images = run_agent(welcome_prompt, [])

            st.session_state.history = history
            st.session_state.messages.append({
                "role":    "assistant",
                "content": reply,
                "images":  images,
                "tools":   ["profile_dataframe"],
            })
            st.rerun()

    st.divider()

    # ── Active file info ──────────────────────────────────────────────────────
    if st.session_state.filename:
        st.markdown("**Active file**")
        st.code(st.session_state.filename, language=None)

        total_charts = sum(
            len(m.get("images", []))
            for m in st.session_state.messages
        )
        col1, col2 = st.columns(2)
        col1.metric("Messages", len(st.session_state.messages))
        col2.metric("Charts",   total_charts)

        st.divider()

    # ── Suggested prompts ─────────────────────────────────────────────────────
    if st.session_state.filename:
        st.markdown("**Quick actions**")
        suggestions = [
            "Show missing values",
            "Show outlier overview",
            "Plot histogram",
            "Fix all missing values",
            "Show correlation heatmap",
            "Explain imputation options",
        ]
        for suggestion in suggestions:
            if st.button(suggestion, use_container_width=True, key=f"sug_{suggestion}"):
                # Inject as if the user typed it
                st.session_state["_inject"] = suggestion
                st.rerun()

    st.divider()

    # ── Reset ─────────────────────────────────────────────────────────────────
    if st.button("🔄 Start new session", use_container_width=True):
        st.session_state.messages = []
        st.session_state.history  = []
        st.session_state.filename = None
        st.rerun()

    # ── About ─────────────────────────────────────────────────────────────────
    st.caption(
        "Built with Streamlit · Groq · Llama 3.3 · Seaborn\n\n"
        "github.com/your-username/dataprep-studio"
    )


# ══════════════════════════════════════════════════════════════════════════════
#  MAIN CHAT AREA
# ══════════════════════════════════════════════════════════════════════════════

st.markdown("## ⚗️ Data Science Data Prep Studio")

# ── Empty state — no file uploaded yet ───────────────────────────────────────
if not st.session_state.filename:
    st.markdown("""
    <div class="welcome-card">
        <h3 style="margin:0 0 8px 0">Welcome 👋</h3>
        <p style="color:#6b7280; margin:0">
            Upload a CSV file from the sidebar to get started.<br>
            The agent will automatically profile your data and suggest
            preprocessing steps.
        </p>
    </div>
    """, unsafe_allow_html=True)

    col1, col2, col3 = st.columns(3)
    with col1:
        st.info("**📊 Visualise**\nHistograms, box plots, correlation heatmaps, KDE charts")
    with col2:
        st.info("**🩹 Clean**\nHandle missing values with smart imputation suggestions")
    with col3:
        st.info("**📦 Treat outliers**\nDetect and treat outliers using IQR methods")

    st.stop()

# ── Render all messages ───────────────────────────────────────────────────────
for msg in st.session_state.messages:
    role = msg["role"]

    with st.chat_message(role, avatar="⚗️" if role == "assistant" else "👤"):

        # ── Text ──────────────────────────────────────────────────────────────
        st.markdown(msg["content"])

        # ── Tool badges ───────────────────────────────────────────────────────
        if msg.get("tools"):
            badges = " ".join(
                f'<span class="tool-badge">⚙ {t}</span>'
                for t in msg["tools"]
            )
            st.markdown(badges, unsafe_allow_html=True)

        # ── Charts inline ─────────────────────────────────────────────────────
        if msg.get("images"):
            for img in msg["images"]:
                st.image(
                    img["bytes"],
                    caption          = img.get("title", "Chart"),
                    use_column_width = True,
                )


# ══════════════════════════════════════════════════════════════════════════════
#  CHAT INPUT + INJECTED PROMPTS (from sidebar quick actions)
# ══════════════════════════════════════════════════════════════════════════════

# Check if a sidebar button injected a prompt
injected = st.session_state.pop("_inject", None)
prompt   = injected or st.chat_input(
    placeholder = "Ask anything about your data...",
    disabled    = not st.session_state.filename,
)

if prompt:

    # ── Show user message ─────────────────────────────────────────────────────
    st.session_state.messages.append({
        "role":    "user",
        "content": prompt,
        "images":  [],
        "tools":   [],
    })

    with st.chat_message("user", avatar="👤"):
        st.markdown(prompt)

    # ── Run agent ─────────────────────────────────────────────────────────────
    with st.chat_message("assistant", avatar="⚗️"):
        with st.spinner("Thinking..."):
            reply, new_history, images = run_agent(
                prompt,
                st.session_state.history,
            )
        st.session_state.history = new_history

        # ── Render text ───────────────────────────────────────────────────────
        st.markdown(reply)

        # ── Render charts inline immediately ─────────────────────────────────
        if images:
            for img in images:
                st.image(
                    img["bytes"],
                    caption          = img.get("title", "Chart"),
                    use_column_width = True,
                )

    # ── Save to history for re-render ─────────────────────────────────────────
    st.session_state.messages.append({
        "role":    "assistant",
        "content": reply,
        "images":  images,
        "tools":   [],
    })

    st.rerun()