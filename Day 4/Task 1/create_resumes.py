import pymupdf
from pathlib import Path

resume_folder = Path("resumes")
resume_folder.mkdir(exist_ok=True)

resumes = [
    ("resume_01", "Alex Morgan\nPython Developer\nSkills: Python, SQL, Pandas, Machine Learning.\nExperience: Developed data analysis projects.\nEducation: BSc Computer Science."),
    ("resume_02", "Jamie Wilson\nData Analyst\nSkills: Excel, SQL, Power BI.\nExperience: Analyzed business data and created dashboards.\nEducation: MSc Data Analytics."),
    ("resume_03", "Taylor Smith\nSoftware Engineer\nSkills: Java, Python, HTML, CSS, JavaScript.\nExperience: Built web applications.\nEducation: BSc Information Technology."),
    ("resume_04", "Jordan Lee\nMachine Learning Engineer\nSkills: Python, TensorFlow, Scikit-learn.\nExperience: Developed prediction models.\nEducation: MSc Artificial Intelligence."),
    ("resume_05", "Casey Brown\nWeb Developer\nSkills: HTML, CSS, JavaScript, React.\nExperience: Created responsive websites.\nEducation: BSc Computer Science."),
    ("resume_06", "Riley Davis\nBusiness Analyst\nSkills: Excel, SQL, Power BI.\nExperience: Prepared reports and analyzed business data.\nEducation: Business Administration."),
    ("resume_07", "Morgan Taylor\nBackend Developer\nSkills: Python, FastAPI, SQL.\nExperience: Created REST APIs.\nEducation: BSc Computer Science."),
    ("resume_08", "Avery Johnson\nAI Engineer\nSkills: Python, NLP, PyTorch.\nExperience: Worked on text classification.\nEducation: MSc Data Science.")
]

# Create 4 PDF files
for name, text in resumes[:4]:
    pdf = pymupdf.open()
    page = pdf.new_page()
    page.insert_text((50, 50), text, fontsize=12)
    pdf.save(resume_folder / f"{name}.pdf")
    pdf.close()

# Create 4 TXT files
for name, text in resumes[4:]:
    (resume_folder / f"{name}.txt").write_text(
        text, encoding="utf-8"
    )

# Create a blank PDF for scanned-file testing
pdf = pymupdf.open()
pdf.new_page()
pdf.save(resume_folder / "scanned.pdf")
pdf.close()