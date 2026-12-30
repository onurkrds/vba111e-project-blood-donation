# Optimizing Youth Blood Donation in Türkiye (VBA 111E)

## Files
- `optimizing_youth_blood_donation_turkiye_final.ipynb`: main notebook
- `project_data.csv`: survey data
- `make_presentation_charts.py`: creates the slide charts
- `figures/`: 11 PNG charts (16:9, 300 DPI)

## Install
```bash
pip install pandas scikit-learn matplotlib
```

## Run the notebook
Keep `project_data.csv` in the same folder. Open the notebook in VS Code, Google Colab (upload the CSV too), or Jupyter (`pip install notebook`), then choose **Run All**.

## Cell 8 live demo
After running all cells, change the values in the last line of Cell 8 and run it again:
```python
recommend_poster(trust=3, fear=2, past_donation=0)
```
`trust` and `fear` are 1–5; `past_donation` is 0 (no) or 1 (yes).

## Make the charts
```bash
python make_presentation_charts.py
```

## Development history
- 06.11.2026/16.12.2026: Survey design and data collection
- 16.12.2026/24.12.2026: Data cleaning and Train/Validation/Test split
- 24.12.2026: Runs 1–3, model choice, and Test check
- 28.12.2026: Final notebook, charts, and README

## Team Contributions & AI Tool Usage

### Onur Kardeş
- Experimental design setup
- Proposal presentation slides
- Poster designs
- Project status report
- Survey distribution via student networks
- Missing-data checks
- Core notebook workflow setup
- Running experimental iterations
- One-page project summary
- README.md documentation

### Elif Naz Dallı
- Project topic selection and research question formulation
- Poster design
- Pilot survey
- Google Forms survey setup
- Survey distribution via student networks
- Merging dataset columns and standardizing column names
- Data split configuration
- One-page project summary
- Final presentation review
- Demo video setup and preparation

### AI Tools Used (Google Gemini and Anthropic Claude)
- Finalizing the Jupyter notebook structure and formatting
- Data visualization scripts
- Final presentation draft
- Academic editing and structuring of code and documentation
- Consultation on research steps
