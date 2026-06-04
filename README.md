# Data Science Data Prep Studio

> An AI-powered data preprocessing assistant built with Python, 
> Streamlit, and Groq's Llama 3.3.

Upload any CSV dataset and have a conversation with your data —
the data prep agent profiles data, detects missing values, generates visualisations based on user questions
and applies preprocessing steps, and presents the data output to the users.

---

## Demo

![alt text](image.png)

**Live app:** http://localhost:8501/ (Will run on 8501)

---

## What it does

| Feature | Description |
|---|---|
|**Auto-profiling** | Upload a file and instantly get row count, dtypes, missing values, skew stats |
|**Missing value treatment** | Visual missing value map + smart imputation suggestions per column |
|**Outlier detection** | IQR-based outlier detection with before/after charts |
|**10 chart types** | Histogram, box plot, scatter, countplot, correlation heatmap and more |
|**Conversational** | User inputs texts — Advanced python packages are not needed |
|**Preprocessed Data Outputs** | User would be able to visually see the preprocessed charts and data insights |

---

## Tech stack

- **Streamlit** — chat UI and file upload
- **Groq + Llama 3.3** — free, fast LLM backbone
- **MCP (Model Context Protocol)** — tool registration layer
- **Seaborn / Matplotlib** — visualisations
- **pandas / scikit-learn** — data processing

---

## Run locally

**1. Clone the repo**
```bash
git clone https://github.com/YOUR_USERNAME/dataprep-studio.git
cd dataprep-studio
```

**2. Create a virtual environment**
```bash
python -m venv .venv

# Windows
.venv\Scripts\activate

# Mac/Linux
source .venv/bin/activate
```

**3. Install dependencies**
```bash
pip install -r requirements.txt
```

**4. Get a free Groq API key**

Go to console.groq.com → sign up → API Keys → Create key (free, no credit card)

**5. Add your key**
```bash
# Copy the example file
copy .env.example .env

# Open .env and paste your key
GROQ_API_KEY=gsk_your-key-here
```

**6. Run**
```bash
streamlit run ui.py
```

Opens at http://localhost:8501

---

## Project structure

dataprep-studio/
├── ui.py                  Streamlit frontend
├── agent.py               Agent loop + tool executor
├── server.py              MCP server
├── main.py                MCP entry point
├── tools/
│   ├── preprocessing_tools.py   missing values + outlier tools
│   └── visualization_tools.py   chart generation tools
├── utils/
│   ├── file_reader.py     data loading utilities
│   └── plot_helpers.py    seaborn chart helpers
├── data/                  upload your CSV here
├── requirements.txt
├── .env.example 
└── README.md

## Built by 

**Senthi Ravichandran** - Data Scientist in Healthcare and Finance Analytics

Connect with me on LinkedIn: https://www.linkedin.com/in/senthi-kumar-ravichandran-62407481/