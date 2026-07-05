# ThermalAI — UHI Decision Intelligence Platform

An AI-powered decision tool that helps building owners, architects, and urban planners mitigate Urban Heat Island effects in Indian cities — backed by peer-reviewed IIT Bombay research.

## Demo Video
[Add your demo video link here]

## What it does
- Takes your building's profile (city, highway distance, vegetation, floor area)
- Uses RAG over IIT Bombay's UHI research paper to retrieve relevant findings
- Claude AI synthesizes a personalised recommendation with INR costs and payback periods
- Shows a full reasoning trace citing specific research numbers

## Tech Stack
- **RAG Pipeline**: LangChain + FAISS + HuggingFace sentence-transformers
- **LLM**: Claude claude-sonnet-4-6 via Anthropic API
- **UI**: Streamlit
- **Data**: IIT Bombay / National Housing Bank (2025) — "Towards Sustainable Housing: Integrating UHI Mitigation for Heatwave-Resilient Urban Design"

## How to run locally

### 1. Clone and setup
```bash
git clone https://github.com/YOUR_USERNAME/uhi-advisor
cd uhi-advisor
pip install -r requirements.txt
```

### 2. Add your files
- Rename the IIT Bombay PDF to `UHI_paper.pdf` and place it in the project folder
- Edit `.env` and add your Anthropic API key:
```
ANTHROPIC_API_KEY=your_key_here
```

### 3. Run
```bash
streamlit run app.py
```

App opens at http://localhost:8501

## Cities covered
| City | Climate | Tier |
|------|---------|------|
| Mumbai | Warm-humid | 1 |
| Faridabad | Composite | 2 |
| Udaipur | Hot-dry | 3 |

## Key findings used
- Mumbai buildings in UHI zones face 7.6% higher cooling demand
- Cool roofs reduce cooling demand by 8–16% depending on city
- Udaipur compact buildings achieve payback in 9.9 years
- Data from Tables 4, 5, 6 of IIT Bombay research paper

## Data source
Gaur, A., Anand, A., & Annadurai, G. (2025). *Towards Sustainable Housing: Integrating UHI Mitigation for Heatwave-Resilient Urban Design.* Department of Energy Science & Engineering, IIT Bombay. Funded by National Housing Bank.
