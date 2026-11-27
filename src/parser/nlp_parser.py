import os
import re
import json

try:
    import pypdf
except ImportError:
    pypdf = None

try:
    import docx
except ImportError:
    docx = None

TAXONOMY_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "data", "skills_taxonomy.json")

def load_all_known_skills():
    skills = set()
    if os.path.exists(TAXONOMY_PATH):
        try:
            with open(TAXONOMY_PATH, "r", encoding="utf-8") as f:
                data = json.load(f)
                for cat, skill_list in data.get("categories", {}).items():
                    for s in skill_list:
                        skills.add(s.lower().strip())
                for rel in data.get("relationships", []):
                    skills.add(rel["source"].lower().strip())
                    skills.add(rel["target"].lower().strip())
        except Exception:
            pass
            
    common = [
        "python", "java", "c++", "c#", "c", "javascript", "typescript", "php", "ruby", "go", "rust",
        "html", "html5", "css", "css3", "react", "react.js", "angular", "vue", "vue.js", "next.js",
        "django", "fastapi", "flask", "spring boot", "node.js", "express", "express.js",
        "sql", "mysql", "postgresql", "mongodb", "redis", "oracle", "sqlite",
        "machine learning", "deep learning", "nlp", "natural language processing", "computer vision",
        "pytorch", "tensorflow", "keras", "scikit-learn", "pandas", "numpy", "matplotlib", "seaborn",
        "aws", "azure", "gcp", "docker", "kubernetes", "git", "github", "ci/cd", "linux", "rest api"
    ]
    for s in common:
        skills.add(s)
    return sorted(list(skills), key=lambda x: len(x), reverse=True)

KNOWN_SKILLS = load_all_known_skills()

def extract_text_from_file(file_obj, filename: str) -> str:
    """Extracts raw text from uploaded file buffer (.pdf, .docx, .txt)."""
    ext = os.path.splitext(filename)[1].lower()
    
    if ext == ".txt":
        try:
            return file_obj.read().decode("utf-8")
        except UnicodeDecodeError:
            file_obj.seek(0)
            return file_obj.read().decode("latin-1")
            
    elif ext == ".pdf":
        if pypdf is None:
            return "Error: pypdf library not installed."
        reader = pypdf.PdfReader(file_obj)
        pages_text = []
        for page in reader.pages:
            t = page.extract_text()
            if t:
                pages_text.append(t)
        return "\n".join(pages_text)
        
    elif ext == ".docx":
        if docx is None:
            return "Error: python-docx library not installed."
        doc = docx.Document(file_obj)
        paragraphs = [p.text for p in doc.paragraphs if p.text]
        return "\n".join(paragraphs)
        
    else:
        try:
            return file_obj.read().decode("utf-8", errors="ignore")
        except Exception:
            return ""

def extract_skills(text: str) -> list:
    """Extracts all matched skills using phrase and word boundary matching."""
    text_lower = text.lower()
    matched = set()
    
    for skill in KNOWN_SKILLS:
        pattern = r'(?<![a-zA-Z0-9_\-\.#])' + re.escape(skill) + r'(?![a-zA-Z0-9_\-\.#])'
        if re.search(pattern, text_lower):
            norm = skill
            if skill in ["react.js", "reactjs"]: norm = "react"
            elif skill in ["vue.js", "vuejs"]: norm = "vue.js"
            elif skill in ["node", "nodejs"]: norm = "node.js"
            elif skill in ["nextjs"]: norm = "next.js"
            matched.add(norm)
            
    return sorted(list(matched))

def extract_experience_years(text: str) -> float:
    """Extracts numerical years of experience from resume/job text."""
    patterns = [
        r'(\d+(?:\.\d+)?)\s*(?:\+)?\s*(?:years?|yrs?)\s*(?:of\s*)?(?:experience|exp)',
        r'experience\s*(?:of)?\s*(\d+(?:\.\d+)?)\s*(?:\+)?\s*(?:years?|yrs?)',
        r'(\d+(?:\.\d+)?)\s*\+\s*(?:years?|yrs?)'
    ]
    for pat in patterns:
        m = re.search(pat, text, re.IGNORECASE)
        if m:
            try:
                return float(m.group(1))
            except ValueError:
                pass
                
    date_ranges = re.findall(r'(20\d{2})\s*(?:-|to)\s*(20\d{2}|present|current)', text, re.IGNORECASE)
    if date_ranges:
        total_yrs = 0.0
        current_year = 2026
        for start, end in date_ranges:
            s_yr = int(start)
            e_yr = current_year if end.lower() in ['present', 'current'] else int(end)
            if e_yr >= s_yr:
                total_yrs = max(total_yrs, e_yr - s_yr)
        if total_yrs > 0:
            return float(total_yrs)
            
    return 0.0

def extract_education(text: str) -> dict:
    """Detects degree types, certifications, and educational qualifications."""
    degrees = []
    degree_patterns = {
        "Ph.D / Doctorate": r'\b(ph\.?d|doctorate|doctor of philosophy)\b',
        "Master's Degree (M.Tech/M.S/MCA)": r'\b(m\.?tech|m\.?s|master of technology|master of science|mca|m\.?e)\b',
        "Bachelor's Degree (B.Tech/B.E/B.S)": r'\b(b\.?tech|b\.?e|bachelor of technology|bachelor of engineering|b\.?s|bca|bachelor of science)\b',
        "Diploma / Associate": r'\b(diploma|associate degree)\b'
    }
    
    text_lower = text.lower()
    for deg_name, pat in degree_patterns.items():
        if re.search(pat, text_lower):
            degrees.append(deg_name)
            
    majors = []
    major_pats = ["computer science", "information technology", "data science", "artificial intelligence", 
                  "electronics", "electrical", "mechanical", "mathematics", "statistics"]
    for m in major_pats:
        if m in text_lower:
            majors.append(m.title())
            
    return {
        "degrees": degrees if degrees else ["Relevant Technical Background"],
        "specializations": majors
    }

def extract_candidate_info(text: str) -> dict:
    """Extracts contact details and candidate name."""
    email_match = re.search(r'[\w\.-]+@[\w\.-]+\.\w+', text)
    email = email_match.group(0) if email_match else "N/A"
    
    phone_match = re.search(r'(\+?\d{1,3}[-.\s]?)?(\(?\d{3}\)?[-.\s]?)?\d{3}[-.\s]?\d{4}', text)
    phone = phone_match.group(0) if phone_match else "N/A"
    
    lines = [l.strip() for l in text.split("\n") if l.strip()]
    candidate_name = "Candidate"
    for l in lines[:5]:
        if 2 <= len(l.split()) <= 4 and re.match(r'^[A-Za-z\s\.]+$', l) and "resume" not in l.lower() and "curriculum" not in l.lower():
            candidate_name = l.title()
            break
            
    return {
        "name": candidate_name,
        "email": email,
        "phone": phone
    }

def parse_document(text: str) -> dict:
    """Complete NLP parsing pipeline for Resumes."""
    skills = extract_skills(text)
    exp = extract_experience_years(text)
    edu = extract_education(text)
    info = extract_candidate_info(text)
    
    return {
        "raw_text": text,
        "contact_info": info,
        "skills": skills,
        "experience_years": exp,
        "education": edu,
        "word_count": len(text.split())
    }

def parse_user_job_description(jd_text: str) -> dict:
    """
    Dedicated NLP Parser for Arbitrary User-Provided Job Descriptions.
    Extracts Role Title, Required Skills, Preferred Skills, Experience, and Degree Requirements
    directly from whatever text the user pastes or uploads.
    """
    all_skills = extract_skills(jd_text)
    exp = extract_experience_years(jd_text)
    edu = extract_education(jd_text)

    # Heuristic for Job Title
    lines = [l.strip() for l in jd_text.split("\n") if l.strip()]
    title = "Target Position"
    title_keywords = ["engineer", "developer", "scientist", "architect", "analyst", "manager", "specialist", "consultant"]
    for l in lines[:6]:
        l_low = l.lower()
        if any(kw in l_low for kw in title_keywords) and len(l.split()) <= 8:
            title = re.sub(r'^(role|position|job title|hiring|we are looking for)\s*:\s*', '', l, flags=re.IGNORECASE).strip().title()
            break

    # Partition skills into Required vs Preferred
    # Look for sections like 'Preferred', 'Nice to have', 'Plus', 'Bonus'
    pref_split = re.split(r'(?:preferred|nice to have|good to have|plus|bonus|optional)\s*:', jd_text, flags=re.IGNORECASE)
    if len(pref_split) > 1:
        req_text = pref_split[0]
        pref_text = " ".join(pref_split[1:])
        required_skills = extract_skills(req_text)
        preferred_skills = [s for s in extract_skills(pref_text) if s not in required_skills]
    else:
        # If no explicit distinction, top 70% skills as required, rest as preferred
        if len(all_skills) > 4:
            cutoff = max(3, int(len(all_skills) * 0.7))
            required_skills = all_skills[:cutoff]
            preferred_skills = all_skills[cutoff:]
        else:
            required_skills = all_skills
            preferred_skills = []

    req_degree_str = ", ".join(edu.get("degrees", ["Bachelor's Degree in CS/IT or relevant technical field"]))

    return {
        "id": "USER-INPUT-JOB",
        "title": title,
        "company": "Specified Employer",
        "min_experience_years": exp,
        "required_skills": required_skills,
        "preferred_skills": preferred_skills,
        "required_degree": req_degree_str,
        "description": jd_text,
        "all_skills_found": all_skills
    }
