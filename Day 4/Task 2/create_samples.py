import fitz
from pathlib import Path

folder = Path("../Task 1/resumes")
folder.mkdir(exist_ok=True)

resumes = {
    "resume_05.pdf": """Chris Johnson
Python Developer

Skills: Python, Flask, Django, SQL, Git.
Experience: 2 years developing backend applications.
Education: BSc Computer Science.

Strengths: API development and database integration.""",

    "resume_06.pdf": """Morgan Lee
Data Analyst

Skills: Excel, Python, Power BI, SQL.
Experience: 3 years in data analytics.
Education: MSc Statistics.

Strengths: Data visualization, reporting and analytical problem solving.""",

    "resume_07.pdf": """Sam Wilson
Web Developer

Skills: HTML, CSS, JavaScript, React, Bootstrap.
Experience: 1 year developing responsive websites.
Education: BSc Information Technology.

Strengths: Frontend development and responsive web design."""
}

for filename, content in resumes.items():
    doc = fitz.open()
    page = doc.new_page()
    page.insert_text((72, 72), content, fontsize=12)
    doc.save(folder / filename)
    doc.close()
    print(f"Created: {filename}")
