# Team Contributions: Nothing But Net

**Course:** ARTE 4110U – Deep Learning Architecture and Algorithms (Fall 2026)  
**Team:** Adam Mekni (100863394), Elvis Sikapi (100868892), Madhav Patel (100820184)  
**Repo:** https://github.com/MekniAdam/NothingButNet.git  

---

## Member Ownership

### Elvis Sikapi (100868892)
- **Data Pipeline:** Authored `setup_data.py` (downloading 10 seasons via `nba_api`) and `build_teams.py` (cleaning, pace, and defensive metrics).
- **Data Exploration:** Authored `eda.py` and generated figures in `figures/`.
- **Report:** Authored Section 2 (Data & Pre-processing) for Milestones 1 and 2.

### Adam Mekni (100863394)
- **Odds & Market Matching:** Authored `log_lines.py` (The Odds API daily logger) and `match_lines.py` (name matching and fair consensus odds).
- **Demo & UI:** Authored `app.py` and the interactive browser frontend in `ui/`.
- **Report:** Authored Section 5 (Remaining work, risks, timeline) and managed Milestone submissions.

### Madhav Patel (100820184)
- **Deep Learning Model:** Authored `lstm.py` (PyTorch `PropLSTM` with Gaussian NLL loss and softplus spread head).
- **Baseline & Pipeline:** Authored `baseline.py` (OLS with fixed $\sigma$), `split.py` (chronological data splits), and `runlog.py` (experiment tracking).
- **Report:** Authored Section 1 (Problem & Scope), Section 3 (Methodology), and Section 4 (Results & Learning Curves).

---

## Generative AI Disclosure
Per Section 7.2 of the project guidelines, generative AI tools were used solely for code debugging and formatting assistance. All model architectures, data pipelines, loss implementations, and experimental results were developed and verified by the team members.
